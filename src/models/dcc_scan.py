"""Chunked scan for Q_t = b_t Q_{t-1} + u_t (Q_0 = Q_bar): same maths as the loop, T/L sequential steps instead of T."""
import os
import torch

CHUNK = int(os.environ.get("DCC_SCAN_CHUNK", "32"))


def compute_Q_bar(z_t):
    return (z_t.T @ z_t) / z_t.shape[0]


def linear_scan(b, u, L=CHUNK):
    """h_t = b_t h_{t-1} + u_t, h_{-1} = 0.  b: (B,T), u: (B,T,D)."""
    B, T, D = u.shape
    C = -(-T // L)
    b = torch.cat([b, b.new_ones(B, C * L - T)], 1).reshape(B, C, L)
    u = torch.cat([u, u.new_zeros(B, C * L - T, D)], 1).reshape(B, C, L, D)
    cl = b.clamp_min(1e-30).log().cumsum(-1)
    mask = torch.ones(L, L, dtype=torch.bool, device=b.device).tril()
    h = (cl[..., :, None] - cl[..., None, :]).masked_fill(~mask, float('-inf')).exp() @ u
    if C > 1:  # carry each chunk's end state into the next, solved by the same scan
        S = linear_scan(cl[..., -1].exp(), h[..., -1, :], L)
        h = h + cl.exp()[..., None] * torch.cat([S.new_zeros(B, 1, D), S[:, :-1]], 1)[:, :, None]
    return h.reshape(B, C * L, D)[:, :T]


def _lag_outer(x):
    xx = torch.einsum('ti,tj->tij', x, x)
    return torch.cat([torch.zeros_like(xx[:1]), xx[:-1]])


def topo_batched(z, a, b, Q_bar, extra=0.0):
    """a, b: (B,T). Returns R (B,T,N,N), ll (B,)."""
    (T, N), B = z.shape, len(a)
    a4, b4 = a[..., None, None], b[..., None, None]
    u = (1 - a4 - b4) * Q_bar + a4 * _lag_outer(z) + extra
    u = torch.cat([Q_bar.expand(B, 1, N, N), u[:, 1:]], 1)
    Q = linear_scan(b, u.reshape(B, T, -1)).reshape(B, T, N, N)
    d = Q.diagonal(dim1=-2, dim2=-1).sqrt()
    R = Q / (d[..., :, None] * d[..., None, :])
    Lc = torch.linalg.cholesky_ex(R)[0]
    y = torch.linalg.solve_triangular(Lc, z.expand(B, T, N)[..., None], upper=False)
    ll = -0.5 * (2 * Lc.diagonal(dim1=-2, dim2=-1).log().sum((-1, -2)) + y.square().sum((-1, -2, -3)))
    return R, ll


def topo(z, a, b, Q_bar, extra=0.0):
    R, ll = topo_batched(z, a[None], b[None], Q_bar, extra)
    return R[0], ll[0]


def baseline(z, a, b, Q_bar):
    one = z.new_ones(len(z))
    return topo(z, a * one, b * one, Q_bar)


def adcc(z, a, b, g, Q_bar, N_bar):
    one = z.new_ones(len(z))  # aDCC = DCC + g (n n' - N_bar)
    return topo(z, a * one, b * one, Q_bar, g * (_lag_outer(z * (z < 0)) - N_bar))


class EarlyStop:
    """Stop once loss (scalar or one per batch item) hasn't improved by min_delta for `patience` steps.
    Call before optimizer.step(); restore() puts back the best params (per batch item)."""
    def __init__(self, params, patience=30, min_delta=1e-4):
        self.params, self.patience, self.min_delta = list(params), patience, min_delta
        self.best_p = [p.detach().clone() for p in self.params]
        self.best, self.bad = None, None

    def __call__(self, loss):
        loss = loss.detach().reshape(-1)
        if self.best is None:
            self.best, self.bad = torch.full_like(loss, float('inf')), torch.zeros_like(loss)
        imp = loss < self.best - self.min_delta
        self.best, self.bad = torch.where(imp, loss, self.best), torch.where(imp, 0, self.bad + 1)
        for p, bp in zip(self.params, self.best_p):
            m = imp.view(imp.shape + (1,) * (p.dim() - 1)) if p.dim() else imp[0]
            bp.copy_(torch.where(m, p.detach(), bp))
        return bool((self.bad >= self.patience).all())

    @torch.no_grad()
    def restore(self):
        for p, bp in zip(self.params, self.best_p):
            p.copy_(bp)
