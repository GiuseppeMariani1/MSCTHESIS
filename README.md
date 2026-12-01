# Topological Dynamic Conditional Correlations: A Persistence Landscape Approach to Time-Varying Dependence in Financial Markets

**MSc Asset Pricing Thesis, King's College London**

---

## Overview

This repository implements and tests **TopoDCC**, an extension of the Dynamic Conditional Correlation (DCC) framework in which topological features derived from persistent homology drive the DCC shock-sensitivity and persistence parameters (`a_t`, `b_t`), rather than fixing them as constants.

The core idea, motivated by Gidea & Katz (2018), is that the geometric structure of the multivariate return point cloud carries information about market regime changes that is not explained by volatility, autocorrelation, or realised correlation alone. Unlike prior work that uses topology as an external, descriptive feature (a crash-detection index, an MST-based diagnostic), this project treats it as an **endogenous state variable** inside the model's own recursion.

**Headline finding:** across every configuration tested (linear encoder, rolling windows from 21 to 400 days, level and rate-of-change features, regularised and unregularised fits, standard and crisis-restricted out-of-sample splits), TopoDCC does not forecast correlation dynamics better than a two-parameter baseline DCC out-of-sample. The in-sample improvement (+420 log-likelihood nats) reflects overfitting, confirmed directly by a chronological train/test split. This is a rigorously evidenced negative result; `RESULTS.md` records every test performed.

---

## Quick start

```bash
pip install -r requirements.txt
pip install -e .
python run_pipeline.py            # full pipeline, about 10 minutes on a desktop GPU
```

`python run_pipeline.py --list` shows the stages; `python run_pipeline.py 8 11-12` reruns selected ones. Every script runs from the repository root as a module (`python -m src.models.dcc_topo`).

The price snapshot used in the thesis (`data/processed/prices.parquet`, 2006-02 to 2025-12) is tracked, so results do not depend on a fresh download. `python -m src.data.loader` re-downloads prices, which will change the sample.

---

## Methodology

### Pipeline

```
Raw prices
    └── Log returns  (src/data/loader.py)
        └── GARCH(1,1) residuals and volatility  (src/volatility/garch.py)
            └── TDA pipeline  (src/topology/tda_pipeline.py)
                │   - delay embedding (embed_dim=5)
                │   - PCA reduction (pca_dim=10)
                │   - Vietoris-Rips persistence via Ripser
                │   - persistence landscapes on a fixed global grid
                └── L² norm features  (src/topology/lp_norm_features.py)
                    │   - 9 features: betti_1, entropy_h0/h1, max/total
                    │     persistence, Wasserstein, 3 landscape-level norms
                    ├── Velocity features  (src/topology/velocity_features.py)
                    ├── Baseline DCC  (src/models/dcc_baseline.py)
                    ├── aDCC, asymmetric benchmark  (src/models/dcc_adcc.py)
                    ├── TopoDCC  (src/models/dcc_topo.py, dcc_topo_reg.py)
                    ├── Permutation tests  (src/models/permutation_test.py)
                    ├── Out-of-sample evaluation  (src/evaluation/oos_evaluation.py)
                    └── Portfolio application  (src/portfolio/)
```

### Key design choices

- **Assets:** SPY, EEM, GLD, TLT and DBC, chosen for cross-asset geometric diversity (equity, emerging markets, gold, rates, commodities). Sample: 2006-02 to 2025-12; DBC's February 2006 inception is the binding start date.
- **Homology degree:** H1 only (loop structure), following Gidea & Katz (2018).
- **TopoDCC parameterisation:** `a_t = σ(w_a·φ_t + bias_a)`, `b_t = σ(w_b·φ_t + bias_b)`, a single linear layer kept deliberately simple; an MLP encoder was considered and rejected (`RESULTS.md`, July 2026), since added capacity would worsen the overfitting risk under investigation.
- **Estimation:** the DCC recursion `Q_t = b_t Q_{t-1} + u_t` is evaluated as a chunked linear scan (`src/models/dcc_scan.py`) with a Cholesky likelihood, fitted with Adam and early stopping (patience 30). This reproduces the original sequential loop to float32 precision and is what makes 500-run permutation tests take seconds rather than hours.
- **Regularisation:** ridge (L2) penalty on `w_a` and `w_b`; λ chosen by held-out log-likelihood over a grid capped at 4,000.
- **aDCC benchmark:** the Cappiello, Engle & Sheppard (2006) asymmetric extension, supposedly the harder benchmark. It underperforms vanilla DCC on this dataset (LR = -18.73, p = 1.0).
- **Diebold-Mariano test:** HAC (Newey-West, Bartlett kernel) variance with the Harvey, Leybourne & Newbold small-sample correction. Three losses: QLIKE (primary), Frobenius (robustness) and portfolio squared return (economic).
- **Out-of-sample evaluation:** chronological 80/20 train/test split (or an explicit `--split-date`), features standardised on training statistics only, models fitted on the training set and forward-recursed into the held-out period.

### Windows and features tested

| Feature set | Windows tested |
|---|---|
| `lpnorm` (9 features, levels) | 21, 50, 60, 75, 100, 150, 200, 250, 300, 400 |
| `landscape` (levels) | 100, 150, 200, 250, 300, 400 |
| `landscape` + PCA-5 / PCA-10 | 100, 150, 200, 250, 300, 400 |
| `lpnorm_speed` (9 features, Δφ_t, k = 5) | 50, 60, 75, 250 |
| `lpnorm_levels_speed` (18 features) | 60, 250 |

The 24 runs at windows 100 to 400 for `lpnorm`, `landscape` and its PCA variants are reproduced by `python -m scripts.robustness_sweep` (stage 13); results are in `data/processed/oos_sweep/`. None beats baseline DCC out-of-sample on QLIKE with a robust, replicated result. `RESULTS.md` documents every number, including a mid-project bug (window overrides not propagating to the derived `lpnorm` feature file) that briefly produced a false confirmation at windows 60 and 75 before it was caught, fixed and rerun.

### Crisis-subperiod testing

Motivated by Souto (2023), who finds persistent-homology forecasting gains concentrated in a held-out COVID subsample for flexible neural models but weak or absent for linear ones. The design is replicated with `--split-date 2019-12-31` (placing COVID and the 2022 rate hikes in the test set) and `--window 21` (Souto's window). No crisis-concentrated advantage appears for TopoDCC's linear specification, consistent with Souto's own linear results.

---

## Repository structure

```
MSCTHESIS/
├── run_pipeline.py                    # runs every stage in order
├── config/config.yaml                 # all parameters in one place
├── src/
│   ├── data/loader.py                 # prices, log returns, config loading
│   ├── volatility/garch.py            # GARCH(1,1) -> residuals z_t and sigma_t
│   ├── topology/
│   │   ├── tda_pipeline.py            # persistence landscapes (cached diagrams), --window override
│   │   ├── lp_norm_features.py        # L² norm reduction -> 9 features
│   │   └── velocity_features.py       # Δφ_t rate-of-change features
│   ├── models/
│   │   ├── dcc_scan.py                # shared chunked scan, likelihood, early stopping
│   │   ├── dcc_baseline.py            # constant-parameter DCC
│   │   ├── dcc_adcc.py                # asymmetric DCC
│   │   ├── dcc_topo.py                # TopoDCC
│   │   ├── dcc_topo_reg.py            # TopoDCC with ridge penalty and λ search
│   │   └── permutation_test.py        # 500-run feature-shuffle test (--reg, --fresh)
│   ├── evaluation/
│   │   ├── diebold_mariano.py         # DM test, HAC variance, QLIKE/Frobenius
│   │   ├── oos_evaluation.py          # OOS pipeline and crisis-subperiod tests
│   │   └── stats_tests.py             # stationarity and crisis-window diagnostics
│   └── portfolio/                     # covariance reconstruction, min-variance weights, backtest
├── scripts/
│   ├── make_figures.py                # all thesis figures from saved results -> figures/
│   └── robustness_sweep.py            # 6 windows x 4 feature sets, out-of-sample
├── data/processed/                    # final results, sweep results and the price snapshot;
│                                      # intermediates are rebuilt by the pipeline (see .gitignore)
├── RESULTS.md                         # full chronological result log
└── README.md
```

---

## Other analyses

These are not part of the default pipeline and can be run individually:

```bash
python -m src.topology.velocity_features --source lpnorm --mode speed --k 5
python -m src.evaluation.oos_evaluation --features lpnorm_speed --window 60
python -m src.evaluation.oos_evaluation --features lpnorm --window 21 --split-date 2019-12-31
python -m src.portfolio.backtest --variant both
```

The original code submitted with the thesis is preserved on the `legacy` branch.

---

## Dependencies

Python 3.14; exact versions are pinned in `requirements.txt`. PyTorch with optional CUDA (permutation tests batch on the GPU when available), Ripser and Persim (TDA), arch (GARCH), statsmodels, scikit-learn, SciPy, pandas, NumPy, Matplotlib, joblib, yfinance and pyarrow.

---

## References

- Engle, R. (2002). Dynamic Conditional Correlation. *Journal of Business & Economic Statistics.*
- Cappiello, L., Engle, R., & Sheppard, K. (2006). Asymmetric Dynamics in the Correlations of Global Equity and Bond Returns. *Journal of Financial Econometrics.*
- Gidea, M. & Katz, Y. (2018). Topological Data Analysis of Financial Time Series: Landscapes of Crashes. *Physica A.*
- Bubenik, P. (2015). Statistical Topological Data Analysis using Persistence Landscapes. *JMLR.*
- Diebold, F.X. & Mariano, R.S. (1995). Comparing Predictive Accuracy. *Journal of Business & Economic Statistics.*
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the Equality of Prediction Mean Squared Errors. *International Journal of Forecasting.*
- Souto, H.G. (2023). Topological Tail Dependence: Evidence from Forecasting Realized Volatility. *Journal of Finance and Data Science.*
- De Leon Miranda, J., Dolfin, M., Kapetanios, G., & Leonida, L. (2026). Detecting Network Instability via Multiscale Detrended Cross-Correlations and MST Topology. arXiv:2602.10174.

---

*King's College London MSc Asset Pricing 2026*
