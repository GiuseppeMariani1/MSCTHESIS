# -*- coding: utf-8 -*-
"""
Asymmetric DCC (aDCC) -- Cappiello, Engle & Sheppard (2006).

WHY THIS EXISTS
  Beating vanilla DCC is a low bar: vanilla DCC has two free parameters
  and no mechanism for the well-documented empirical fact that
  correlations rise more after joint negative shocks than after joint
  positive ones (the "correlation leverage" effect). If TopoDCC's edge
  over vanilla DCC is really just picking up asymmetry that a standard
  extension already captures, that is important to know BEFORE an
  examiner asks -- so aDCC is the benchmark the thesis actually needs.

THE MODEL
  Vanilla DCC:
      Q_t = (1 - a - b) Qbar + a z_{t-1} z_{t-1}' + b Q_{t-1}

  aDCC adds a third term, active only on joint negative returns:
      n_t   = z_t * 1[z_t < 0]              (elementwise indicator)
      Nbar  = E[n_t n_t']
      Q_t   = (Qbar - a Qbar - b Qbar - g Nbar)
              + a z_{t-1} z_{t-1}'
              + g n_{t-1} n_{t-1}'
              + b Q_{t-1}

  g > 0 means correlations get an extra kick when both assets fell.
  Setting g = 0 recovers vanilla DCC exactly, so aDCC nests the baseline
  and a likelihood-ratio test between them is valid (1 restriction).

STATIONARITY / POSITIVE DEFINITENESS
  The intercept (Qbar - a Qbar - b Qbar - g Nbar) must stay positive
  definite. The sufficient condition used here is the standard one:
      a + b + delta * g < 1
  where delta is the maximum eigenvalue of Qbar^{-1/2} Nbar Qbar^{-1/2}.
  Rather than clamping after the fact (which puts a kink in the gradient
  and can silently produce non-PSD Q_t), the parameters are reparameterized
  so the constraint holds by construction for every value the raw
  optimizer variables can take -- the same approach dcc_baseline.py uses
  for a + b < 1:

      s      = sigmoid(total_raw) * max_sum        (total persistence)
      p_a    = sigmoid(split_a_raw)                (share going to a)
      p_g    = sigmoid(split_g_raw)                (share of remainder to g)
      a      = s * p_a
      rest   = s * (1 - p_a)
      g      = rest * p_g / delta                  (scaled so delta*g fits)
      b      = rest * (1 - p_g)

  -> a + b + delta*g = s < max_sum, guaranteed, no clamping, no masking.

USAGE
  python -m src.models.dcc_adcc
"""

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from src.models.dcc_scan import adcc as adcc_recursion, EarlyStop, compute_Q_bar

MAX_SUM = 0.9998  # same cap as DCC / TopoDCC



def compute_N_bar(z_t):
    """
    Nbar = E[n_t n_t'] where n_t = z_t * 1[z_t < 0].
    This is the asymmetry analogue of Qbar.
    """
    n_t = z_t * (z_t < 0).to(z_t.dtype)
    T = n_t.shape[0]
    return (n_t.T @ n_t) / T


def compute_delta(Q_bar, N_bar):
    """
    delta = max eigenvalue of Qbar^{-1/2} Nbar Qbar^{-1/2}.

    Used to scale the asymmetry parameter g so that the sufficient
    condition a + b + delta*g < 1 can be imposed by construction.
    Computed once from data (not a learned parameter) and detached --
    it is a property of the sample, not something to optimize through.
    """
    with torch.no_grad():
        evals_q, evecs_q = torch.linalg.eigh(Q_bar)
        evals_q = torch.clamp(evals_q, min=1e-10)
        Q_inv_sqrt = evecs_q @ torch.diag(evals_q.pow(-0.5)) @ evecs_q.T
        M = Q_inv_sqrt @ N_bar @ Q_inv_sqrt
        delta = torch.linalg.eigvalsh(M).max()
        # Guard: if Nbar is degenerate delta could be ~0, which would make
        # g unbounded. Floor it so the reparameterization stays well-posed.
        delta = torch.clamp(delta, min=1e-6)
    return delta


def fit_dcc_adcc(garch_residuals_df, n_iter=500, lr=0.01, patience=30, min_delta=1e-4, verbose=True):
    """Returns (a, b, g, R_seq, ll_history, delta). a + b + delta*g < MAX_SUM by construction."""
    z_t = torch.tensor(garch_residuals_df.values, dtype=torch.float32)
    Q_bar, N_bar = compute_Q_bar(z_t), compute_N_bar(z_t)
    delta = compute_delta(Q_bar, N_bar)
    raw = [nn.Parameter(torch.tensor(v)) for v in (4.0, -3.5, -2.0)]  # total, split_a, split_g

    def unpack():
        s, p_a, p_g = torch.sigmoid(raw[0]) * MAX_SUM, torch.sigmoid(raw[1]), torch.sigmoid(raw[2])
        return s * p_a, s * (1 - p_a) * (1 - p_g), s * (1 - p_a) * p_g / delta  # a, b, g

    opt, stop, ll_history = torch.optim.Adam(raw, lr=lr), EarlyStop(raw, patience, min_delta), []
    for i in range(n_iter):
        opt.zero_grad()
        _, ll = adcc_recursion(z_t, *unpack(), Q_bar, N_bar)
        (-ll).backward()
        ll_history.append(ll.item())
        if stop(-ll):
            break
        opt.step()

    stop.restore()
    with torch.no_grad():
        a, b, g = unpack()
        R_seq, ll = adcc_recursion(z_t, a, b, g, Q_bar, N_bar)
    ll_history.append(ll.item())
    if verbose:
        print(f"  Stopped after {i + 1} iters | a={a.item():.6f} b={b.item():.6f} g={g.item():.6f} "
              f"| a+b+delta*g={(a + b + delta * g).item():.6f} | ll={ll.item():.2f}")
    return a.item(), b.item(), g.item(), R_seq.numpy(), ll_history, delta.item()


def lr_test_vs_baseline(ll_adcc, ll_baseline):
    """
    Likelihood-ratio test: aDCC (3 params) vs vanilla DCC (2 params).
    aDCC nests DCC at g=0, so LR ~ chi2(1) under the null that g=0.

    Returns (LR_statistic, p_value).
    """
    from scipy import stats
    LR = 2 * (ll_adcc - ll_baseline)
    p = stats.chi2.sf(LR, df=1)
    return LR, p


if __name__ == "__main__":
    from src.data.loader import load_config

    config = load_config()
    paths = config['paths']
    # aDCC is a baseline variant -- reuse the baseline model's iter/lr config
    model_cfg = config['models']['baseline']

    garch_residuals = pd.read_parquet(paths['garch_residuals'])

    print(f"Fitting aDCC on {garch_residuals.shape[0]} obs x {garch_residuals.shape[1]} assets...")
    a, b, g, R_seq, ll_history, delta = fit_dcc_adcc(
        garch_residuals,
        n_iter=model_cfg['n_iter'],
        lr=model_cfg['lr'],
        verbose=True
    )

    out_path = paths.get('dcc_adcc', 'data/processed/dcc_adcc_results.npy')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, {
        'a': a,
        'b': b,
        'g': g,
        'delta': delta,
        'll_final': ll_history[-1],
        'll_history': ll_history,
        'R_seq': R_seq,
    })
    print(f"\nSaved to {out_path}")

    # If the vanilla baseline has already been fit, report the LR test --
    # this is the number that says whether asymmetry alone was worth adding.
    baseline_path = paths['dcc_baseline']
    if os.path.exists(baseline_path):
        baseline = np.load(baseline_path, allow_pickle=True).item()
        LR, p = lr_test_vs_baseline(ll_history[-1], baseline['ll_final'])
        print(f"\nLR test (aDCC vs vanilla DCC):  LR = {LR:.2f}, p = {p:.4e}")
        print(f"  vanilla DCC ll = {baseline['ll_final']:.2f}")
        print(f"  aDCC        ll = {ll_history[-1]:.2f}")
