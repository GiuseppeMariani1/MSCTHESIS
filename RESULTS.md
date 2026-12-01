# TopoDCC: Chronological Results Record

This file records every result in the order it was obtained, including those later overturned, so that the path to the final conclusion can be audited. The current numbers are summarised first; everything below them is the historical record and is left as found at the time.

## Current results (v1, December 2026)

Produced by `python run_pipeline.py` on the tracked data: 4,757 dates (2006-02 to 2025-12), 3,805 train / 952 test, window 250, ridge λ = 4,000.

**In-sample and significance**

| Quantity | Value |
| --- | --- |
| Full-sample log-likelihood: baseline DCC / TopoDCC unregularised / TopoDCC regularised | -8,247.96 / -7,827.58 / -7,852.41 |
| Baseline DCC parameters | a = 0.0238, b = 0.9648 |
| Permutation test, unregularised (500 runs) | 31/500 shuffled runs beat real, p = 0.062 |
| Permutation test, regularised (500 runs) | 0/500, p = 0.000 |
| std(a_t) / std(b_t), regularised | 0.00062 / 0.00084 |
| aDCC vs DCC likelihood-ratio test | LR = -18.73, p = 1.0 |

**Out-of-sample Diebold-Mariano p-values** (HAC variance, HLN correction)

| Comparison | QLIKE | Frobenius | Portfolio | Better model |
| --- | --- | --- | --- | --- |
| TopoDCC unregularised vs baseline | 0.040 | 0.015 | 0.49 | baseline |
| TopoDCC regularised vs baseline | 0.21 | 0.0225 | 0.19 | TODO |
| TopoDCC regularised vs unregularised | 0.054 | 0.028 | 0.73 | TODO |

**Minimum-variance portfolio Sharpe ratios**

| Baseline DCC | aDCC | TopoDCC unreg | TopoDCC reg | Equal weight |
| --- | --- | --- | --- | --- |
| 0.3062 | 0.2861 | 0.3123 | 0.3072 | 0.7238 |

Robustness: the 24 out-of-sample runs (windows 100, 150, 200, 250, 300, 400 × `lpnorm`, `landscape`, `landscape` + PCA-10, `landscape` + PCA-5) are in `data/processed/oos_sweep/` and reproduced by `python -m scripts.robustness_sweep`.

**Conclusion:** TopoDCC's linear specification does not forecast correlation dynamics better than a two-parameter baseline DCC out-of-sample, under any configuration tested. The in-sample gain (+420.38 nats) is overfitting.

---

## May 2026: building the pipeline

**May 21:** Built a first geometric state variable, G_t (entropy of the return embedding). It fell *during* crises (COVID minimum 2.04 against a mean of about 3.9) rather than before them: a contemporaneous signal, not a leading one, and recorded as such. The response was to try shorter windows and the rate of change ΔG_t instead of levels, the idea that returned in August as the velocity features.

**May 22:** Fixed the architecture: GARCH(1,1) per asset, then the TDA pipeline (delay embedding, PCA reduction, Vietoris-Rips persistence via Ripser, persistence landscapes), then L² norm features, then TopoDCC (`a_t = σ(w_a·X_t)`, `b_t = σ(w_b·X_t)`), then permutation testing. Assets: SPY, EEM, GLD, TLT, DBC. Positioned against Gidea & Katz (2018), moving from a scalar crash-detection index to a vector state variable driving correlation forecasts.

## June and July 2026: first results

**About June 25:** first full TopoDCC fit.

- Baseline DCC (constant a, b): log-likelihood **-8,247.96**
- TopoDCC (topology-driven a_t, b_t): **-7,827.58**
- Improvement: **+420.38 nats**
- First permutation test (10 runs): real features beat the permuted mean by 11.21 nats and only 1 of 10 shuffled runs beat them. This looked clean, but with n = 10 the p-value could only be resolved to 0.1.
- ADF tests confirmed that the three landscape L² norm series are stationary.

**July 1:** regularisation sweep. Unregularised weights had ‖w‖₂ = 1.31; at λ = 1,000 this shrank to 0.042, about 30 times tighter. Held-out log-likelihood within a train/test split at λ = 1,000 (-1,822.30) beat the unregularised model (-1,829.54): direct evidence that the unregularised fit overfits. The full-data refit at λ = 1,000 gave -7,849.53, still 398.42 above baseline. Held-out likelihood was still improving at the top of the grid, which motivated a wider grid later.

**July 1:** an MLP encoder was considered and rejected. More parameters would worsen exactly the problem the permutation test targets (more capacity makes it easier to fit shuffled noise, as already seen when the raw 186-feature landscape model failed 8 of 10 permutations). The linear encoder with strong regularisation was kept for the MSc; a nonlinear encoder was set aside as a PhD-scope extension.

## August 2026: literature check and the main empirical work

**Aug 19:** novelty check against recent work. De Leon Miranda, Dolfin, Kapetanios & Leonida (2026, arXiv:2602.10174) use a network-topological measure (MST length sensitivity to scale) as a derived diagnostic, not as a state variable inside a model's recursion, so TopoDCC's core claim remains distinct.

**Aug 22 to 23:**

1. Built the portfolio module (`covariance.py`, `weights.py`, `backtest.py`): reconstructs `H_t = D_t R_t D_t`, computes minimum-variance weights, and backtests against equal weight. Found and fixed a gap in `garch.py`, which never saved σ_t.
2. Built the aDCC benchmark (Cappiello, Engle & Sheppard, 2006). **aDCC underperforms vanilla DCC** (LR = -18.73, p = 1.0): asymmetry does not help on this dataset.
3. Built the Diebold-Mariano module: HAC (Newey-West) variance, Harvey-Leybourne-Newbold correction, QLIKE, Frobenius and portfolio losses.
4. Built the out-of-sample runner (`oos_evaluation.py`): chronological 80/20 split, training-only fits, forward recursion into the held-out period.
5. **First out-of-sample run (window 250):** unregularised TopoDCC lost to baseline on QLIKE (DM p = 0.044) and Frobenius (p = 0.017). This settled whether the levels model was overfit: it was; the in-sample gain did not survive out-of-sample.
6. Scaled the permutation tests to 500 runs. At window 250 the unregularised model gave p ≈ 0.060 (borderline, with a warning about parameter count relative to topological content) and the regularised model p ≈ 0.000. The regularisation penalty is discussed in the December entry below.
7. Robustness sweep: four feature sets (`lpnorm`, `landscape`, `landscape` + PCA-10, `landscape` + PCA-5) × five windows (100, 150, 200, 300, 400), 20 out-of-sample evaluations. **Baseline DCC beat every TopoDCC variant in every combination.**
8. Following the May observation that geometry changes *before* crises as a rate rather than a level, built velocity features (`velocity_features.py`): Δφ_t = φ_t - φ_{t-5}, with the same dimension as the levels to avoid a parameter-count confound.
9. **First velocity result (window 60):** regularised TopoDCC beat baseline on QLIKE (DM p = 0.0445), the first out-of-sample win in the project. Levels and velocity combined (18 features) reverted to baseline winning, suggesting the signal sat in the rate and that adding levels reintroduced overfitting.
10. The permutation test at window 60 with velocity features was marginal: p ≈ 0.052.
11. Adjacent windows were run to check for a neighbourhood effect. Windows 60 and 75 both showed regularised TopoDCC beating baseline (p = 0.031 to 0.045). **This looked like replicated evidence across windows.**
12. **Bug found and fixed:** the `--window` override in `oos_evaluation.py` and `permutation_test.py` reran only `tda_pipeline.py`, which writes the raw landscape file. The 9-feature `lpnorm` file used by every velocity experiment is derived separately by `lp_norm_features.py`, which was never rerun, so every "different window" run had read the same stale features. The evidence was direct: windows 50, 60 and 75 produced bit-identical splits and bit-identical baseline fits, and two "different window" permutation tests agreed to two decimal places across 500 stochastic fits.
13. **Windows 50, 60 and 75 rerun with the fix.** The apparent replication did not survive:
    - window 50: QLIKE p = 0.264 (baseline nominally better)
    - window 60: QLIKE p = 0.0512 (TopoDCC nominally better, barely)
    - window 75: QLIKE p = 0.427 (TopoDCC nominally better, not significant)

    There is no consistent neighbourhood pattern; the earlier replication was an artefact of the stale feature file.

### Literature-motivated final checks (Aug 23, continued)

Souto (2023, *Topological Tail Dependence*, J. Finance and Data Science) is the closest published positive result: persistent homology in a volatility forecast, evaluated with DM tests. Its design differs from TopoDCC in four relevant ways:

- the feature is a single scalar (Wasserstein distance between consecutive persistence diagrams), already a rate of change by construction;
- the window is 21 trading days, shorter than anything tested here until then;
- the gains are concentrated in a held-out COVID subsample, with full-sample DM tests often null;
- the effect appears for flexible neural models (NBEATSx) but is weak or absent for linear ones, the class TopoDCC belongs to.

**21-day window** (`lpnorm`, `--window 21`, 80/20 split): unregularised TopoDCC vs baseline QLIKE p = 0.041, baseline better; regularised vs baseline p = 0.725. Matching Souto's window does not change the result.

**Crisis subperiods** (`--split-date 2019-12-31`, `--window 21`): with the default 80/20 split the test period is roughly 2022 to 2025, so COVID, the GFC and the euro debt crisis all fall in the training data. `--split-date` was added to `oos_evaluation.py` to move the test period earlier, placing COVID (104 test dates) and the 2022 rate-hike period (251 dates) in the held-out sample, verified before any result was used. **No crisis-concentrated advantage:** baseline DCC was nominally better than both TopoDCC variants in every crisis comparison (COVID: p = 0.107 unregularised, 0.168 regularised; 2022 rates: p = 0.070 and 0.587).

**Interpretation:** the crisis-concentration mechanism behind Souto's result does not replicate for TopoDCC. This is consistent with Souto's own finding that linear models do not reliably show the effect. The linear encoder chosen in July to limit overfitting may therefore be what excludes the effect a nonlinear encoder could capture. This tension is left open for the discussion and future work rather than resolved within the MSc.

### Position at thesis submission

Confirmed:

- Baseline DCC beats levels-based TopoDCC out-of-sample across windows 100 to 400 and four feature representations.
- aDCC underperforms vanilla DCC; asymmetry is not the missing ingredient.
- The June in-sample result (+420 nats) reflects overfitting, diagnosed directly out-of-sample.

Negative after correction:

- Velocity features: one borderline result (window 60, p = 0.051) between two nulls once the stale-feature bug was fixed. This is not evidence that velocity features improve out-of-sample forecasts.
- Souto-style checks (21-day window, crisis subperiods): no advantage.

---

## December 2026: sped-up pipeline (v1)

The code was rewritten for speed and the full pipeline rerun from scratch for the preprint. The code submitted with the thesis is kept on the `legacy` branch.

**Code.** The DCC recursion `Q_t = b_t Q_{t-1} + u_t` is now a chunked linear scan (`src/models/dcc_scan.py`, T/32 sequential steps instead of T) with a Cholesky likelihood, shared by the baseline, aDCC and both TopoDCC models. All fits use early stopping (patience 30, restoring the best weights) and a fixed seed. Persistence diagrams are cached and Wasserstein distances computed in parallel. Against a reference copy of the original loop, log-likelihoods were identical, correlation matrices agreed to 5.4e-7 and gradients to 3.2e-6 (float32).

**Timings** (Ryzen 9950X3D, RTX 5070 Ti)

| Step | Before | After |
| --- | --- | --- |
| Unregularised permutation test, 500 runs | 1,791 s | 43 s |
| Regularised permutation test, 500 runs | 30 to 45 min | 29 s |
| Out-of-sample evaluation, 4 fits | 361 s | 7 s |
| Robustness sweep | 39.5 min | 2.0 min |
| Full pipeline | 3 to 4 h | about 10 min |

**Results.** Every significance conclusion is unchanged; a few values moved in the second or third decimal place.

| Quantity | Thesis | v1 |
| --- | --- | --- |
| Unregularised permutation test | 30/500, p = 0.060 | 31/500, p = 0.062 |
| Regularised full-data log-likelihood | -7,852.42 | -7,852.41 |
| Sharpe ratio, baseline DCC | 0.3063 | 0.3062 |
| DM unregularised vs baseline (QLIKE / Frobenius / portfolio) | 0.044 / 0.017 / 0.50 | 0.040 / 0.015 / 0.49 |
| DM regularised vs baseline, Frobenius | 0.022 | 0.0225 |
| DM regularised vs unregularised (QLIKE / Frobenius / portfolio) | 0.060 / 0.031 / 0.75 | 0.054 / 0.028 / 0.73 |

The robustness sweep now includes window 250, giving 24 runs; the conclusion of the August sweep holds.

**Choice of λ.** Held-out log-likelihood rises monotonically with λ across the grid, so selection by held-out likelihood always picks the largest value offered (a grid reaching 6,000 selects 6,000). There is no interior optimum: larger λ shrinks the encoder weights towards zero and TopoDCC towards a constant-parameter DCC. The grid is capped at 4,000 to match the thesis. This strengthens rather than weakens the negative result: the data prefer the model with the least topological variation in a_t and b_t.

**Reproducibility notes**

- The unregularised permutation test caches the real-data log-likelihood in `dcc_topo_lpnorm_results.npy`; `run_pipeline.py` runs `dcc_topo` first and passes `--fresh` so a stale value cannot be reused.
- The robustness sweep overwrites the shared feature files at each window; it now restores the config window at the end, so a later run of the main pipeline does not silently use window 400 features (which gives 4,607 dates instead of 4,757).
- `lambda_grid` in `config/config.yaml` must stop at 4,000 to reproduce the thesis values.
