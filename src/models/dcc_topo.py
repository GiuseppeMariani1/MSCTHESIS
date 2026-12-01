import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from src.models.dcc_scan import topo as dcc_topo_recursion, topo_batched as dcc_topo_recursion_batched, EarlyStop, compute_Q_bar

CAP = 0.9998  # a_t + b_t < CAP keeps Q_t stationary



def _cap(a_raw, b_raw):
    total = a_raw + b_raw + 1e-6
    scale = torch.where(total > CAP, CAP / total, torch.ones_like(total))
    return a_raw * scale, b_raw * scale


class TopoDCC(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.w_a = nn.Parameter(torch.randn(n_features) * 0.01)
        self.w_b = nn.Parameter(torch.randn(n_features) * 0.01)
        self.bias_a = nn.Parameter(torch.tensor(-3.5))
        self.bias_b = nn.Parameter(torch.tensor(2.9))

    def forward(self, X_t):
        return _cap(torch.sigmoid(X_t @ self.w_a + self.bias_a), torch.sigmoid(X_t @ self.w_b + self.bias_b))


class TopoDCCBatched(nn.Module):
    """B independent TopoDCC models trained as one batched op."""
    def __init__(self, n_features, batch_size):
        super().__init__()
        self.batch_size = batch_size
        self.w_a = nn.Parameter(torch.randn(batch_size, n_features) * 0.01)
        self.w_b = nn.Parameter(torch.randn(batch_size, n_features) * 0.01)
        self.bias_a = nn.Parameter(torch.full((batch_size,), -3.5))
        self.bias_b = nn.Parameter(torch.full((batch_size,), 2.9))

    def forward(self, X_t):
        lin = lambda w, c: torch.sigmoid(torch.einsum('btf,bf->bt', X_t, w) + c[:, None])
        return _cap(lin(self.w_a, self.bias_a), lin(self.w_b, self.bias_b))


def fit_dcc_topo(garch_residuals_df, tda_features_df, n_iter=500, lr=0.01,
                 patience=30, min_delta=1e-4, seed=0, verbose=True):
    torch.manual_seed(seed)
    z_t = torch.tensor(garch_residuals_df.values, dtype=torch.float32)
    X = tda_features_df.values
    X_t = torch.tensor((X - X.mean(0)) / (X.std(0) + 1e-8), dtype=torch.float32)
    Q_bar = compute_Q_bar(z_t)
    model = TopoDCC(X_t.shape[1])
    opt, stop, ll_history = torch.optim.Adam(model.parameters(), lr=lr), EarlyStop(model.parameters(), patience, min_delta), []

    for i in range(n_iter):
        opt.zero_grad()
        a_seq, b_seq = model(X_t)
        _, ll = dcc_topo_recursion(z_t, a_seq, b_seq, Q_bar)
        (-ll).backward()
        ll_history.append(ll.item())
        if verbose and i % 50 == 0:
            print(f"  Iter {i:4d} | a_t {a_seq.mean():.4f}±{a_seq.std():.4f} | "
                  f"b_t {b_seq.mean():.4f}±{b_seq.std():.4f} | ll={ll.item():.2f}")
        if stop(-ll):
            break
        opt.step()

    stop.restore()
    with torch.no_grad():
        a_seq, b_seq = model(X_t)
        R_seq, ll = dcc_topo_recursion(z_t, a_seq, b_seq, Q_bar)
    ll_history.append(ll.item())
    if verbose:
        print(f"  Stopped after {i + 1} iters | ll={ll.item():.2f}")
    return model, a_seq, b_seq, R_seq, ll_history


def fit_dcc_topo_batched(z_t, X_t_batch, n_iter=500, lr=0.01, lambda_l2=None, device=None,
                         patience=30, min_delta=1e-4, seed=0, verbose=False, log_every=100):
    """Fit B independent TopoDCC models at once; each stops early on its own (best weights kept)."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    z_t, X_t_batch = z_t.to(device), X_t_batch.to(device)
    B, T, F = X_t_batch.shape
    Q_bar = compute_Q_bar(z_t)
    lam = None if lambda_l2 is None else torch.as_tensor(lambda_l2, dtype=z_t.dtype, device=device)
    torch.manual_seed(seed)
    model = TopoDCCBatched(F, B).to(device)
    opt, stop, ll_history = torch.optim.Adam(model.parameters(), lr=lr), EarlyStop(model.parameters(), patience, min_delta), []

    for i in range(n_iter):
        opt.zero_grad()
        _, ll = dcc_topo_recursion_batched(z_t, *model(X_t_batch), Q_bar)
        loss = -ll if lam is None else -ll + lam * (model.w_a.pow(2).sum(1) + model.w_b.pow(2).sum(1))
        loss.sum().backward()
        ll_history.append(ll.detach().cpu().numpy())
        if verbose and i % log_every == 0:
            print(f"  iter {i:4d} | ll mean={ll_history[-1].mean():.2f} | still training {int((stop.bad < patience).sum()) if stop.bad is not None else B}/{B}")
        if stop(loss):
            break
        opt.step()

    stop.restore()
    with torch.no_grad():
        _, ll = dcc_topo_recursion_batched(z_t, *model(X_t_batch), Q_bar)
    if verbose:
        print(f"  Stopped after {i + 1} iters")
    return model, ll.cpu().numpy(), ll_history


def compute_r2(a_seq, b_seq, X_t_np):
    """R^2 of an OLS of a_t and b_t on the standardised features."""
    from sklearn.linear_model import LinearRegression
    r2 = [LinearRegression().fit(X_t_np, y).score(X_t_np, y) for y in (a_seq.detach().numpy(), b_seq.detach().numpy())]
    for name, r in zip('ab', r2):
        print(f"  R2 (X_t -> {name}_t): {r:.4f} ({r * 100:.1f}%)")
    return tuple(r2)

if __name__ == "__main__":
    from src.data.loader import load_aligned_data, load_config, standardize_features

    config = load_config()
    model_cfg = config['models']['topo']

    garch_residuals, tda_features, paths = load_aligned_data(config)
    print(f"Feature columns: {list(tda_features.columns)}")

    model, a_seq, b_seq, R_seq, ll_history = fit_dcc_topo(
        garch_residuals,
        tda_features,
        n_iter=model_cfg['n_iter'],
        lr=model_cfg['lr'],
        verbose=True
    )

    print(f"\nFinal ll: {ll_history[-1]:.2f}")

    try:
        baseline_ll = np.load(paths['dcc_baseline'], allow_pickle=True).item()['ll_final']
        print(f"Improvement over baseline ({baseline_ll:.2f}): {ll_history[-1] - baseline_ll:.2f}")
    except (FileNotFoundError, KeyError):
        print("  (no dcc_baseline_results.npy found -- run dcc_baseline.py for a comparison)")

    X_t_np, _, _ = standardize_features(tda_features)
    print("\nR2 diagnostics:")
    r2_a, r2_b = compute_r2(a_seq, b_seq, X_t_np)

    out_path = paths.get('dcc_topo_lpnorm', 'data/processed/dcc_topo_lpnorm_results.npy')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, {
        'a_seq':      a_seq.detach().numpy(),
        'b_seq':      b_seq.detach().numpy(),
        'R_seq':      R_seq.detach().numpy(),
        'll_history': ll_history,
        'll_final':   ll_history[-1],
        'w_a':        model.w_a.detach().numpy(),
        'w_b':        model.w_b.detach().numpy(),
        'feature_columns': list(tda_features.columns),
    })
    print(f"Saved to {out_path}")