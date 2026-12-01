import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from src.models.dcc_scan import baseline as dcc_recursion_torch, EarlyStop, compute_Q_bar

MAX_SUM = 0.9998  # same cap as TopoDCC



def fit_dcc_baseline(garch_residuals_df, n_iter=500, lr=0.01, patience=30, min_delta=1e-4, verbose=True):
    z_t = torch.tensor(garch_residuals_df.values, dtype=torch.float32)
    Q_bar = compute_Q_bar(z_t)
    # a = s*p, b = s*(1-p) with s < MAX_SUM: stationarity holds by construction.
    total_raw = nn.Parameter(torch.tensor(4.0))   # s ≈ 0.980
    split_raw = nn.Parameter(torch.tensor(-3.5))  # p ≈ 0.029
    unpack = lambda: (torch.sigmoid(total_raw) * MAX_SUM * torch.sigmoid(split_raw),
                      torch.sigmoid(total_raw) * MAX_SUM * (1 - torch.sigmoid(split_raw)))
    opt, stop, ll_history = torch.optim.Adam([total_raw, split_raw], lr=lr), EarlyStop([total_raw, split_raw], patience, min_delta), []

    for i in range(n_iter):
        opt.zero_grad()
        a, b = unpack()
        _, ll = dcc_recursion_torch(z_t, a, b, Q_bar)
        (-ll).backward()
        ll_history.append(ll.item())
        if verbose and i % 50 == 0:
            print(f"  Iter {i:4d} | a={a.item():.6f} | b={b.item():.6f} | ll={ll.item():.2f}")
        if stop(-ll):
            break
        opt.step()

    stop.restore()
    with torch.no_grad():
        a, b = unpack()
        R_seq, ll = dcc_recursion_torch(z_t, a, b, Q_bar)
    ll_history.append(ll.item())
    if verbose:
        print(f"  Stopped after {i + 1} iters | a={a.item():.6f} b={b.item():.6f} ll={ll.item():.2f}")
    return a.item(), b.item(), R_seq, ll_history


if __name__ == "__main__":
    from src.data.loader import load_config
    config = load_config()
    cfg, paths = config['models']['baseline'], config['paths']
    a, b, R_seq, ll_history = fit_dcc_baseline(pd.read_parquet(paths['garch_residuals']),
                                               n_iter=cfg['n_iter'], lr=cfg['lr'])
    os.makedirs(os.path.dirname(paths['dcc_baseline']), exist_ok=True)
    np.save(paths['dcc_baseline'], {'a': a, 'b': b, 'll_final': ll_history[-1],
                                    'll_history': ll_history, 'R_seq': R_seq.numpy()})
    print(f"Saved to {paths['dcc_baseline']}")
