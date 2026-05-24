# Nedbank Customer Transaction Prediction

> **Predict the number of bank transactions a customer will make in the next 3 months**  
> ML competition solution — v15 (Bias Correction + Calibration + Segment Scaling)

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Objective](#objective)
3. [Dataset Overview](#dataset-overview)
4. [Solution Architecture](#solution-architecture)
5. [Feature Engineering](#feature-engineering)
6. [Modelling Pipeline](#modelling-pipeline)
7. [Post-Processing & Calibration](#post-processing--calibration)
8. [Evaluation Metric](#evaluation-metric)
9. [Project Structure](#project-structure)
10. [Setup & Usage](#setup--usage)
11. [Version History & Key Decisions](#version-history--key-decisions)
12. [Results Summary](#results-summary)

---

## Problem Statement

Retail banks need to anticipate how active their customers will be in the near future. A customer who is expected to make many transactions may need proactive engagement, product upsell, or fraud monitoring. A customer drifting toward dormancy is a churn risk. Getting this forecast wrong in either direction is costly:

- **Over-predicting** dormant customers wastes marketing spend and degrades model trust.
- **Under-predicting** highly active customers leads to missed revenue opportunities and poor capacity planning.

The challenge is that transaction behaviour is **highly skewed** — most customers transact infrequently, while a small segment transacts very heavily — and customers can shift segments unpredictably (seasonal surges, life events, dormancy onset). A naive average-based baseline captures the population centre but fails systematically at both tails.

By version 15 of this solution, the model had plateaued at RMSLE ≈ 0.386 on the leaderboard. Further gains no longer came from adding more features or switching algorithms — they came from **correcting directional bias per customer segment**.

---

## Objective

Predict `next_3m_txn_count`: the number of financial transactions a customer will make in the three months following the observation window, for each `UniqueID` in the test set.

The model must be:

- **Low-bias across segments** — accurate for dormant, low-frequency, high-frequency, and accelerating customers alike.
- **Log-error aware** — optimised for RMSLE, which penalises percentage errors symmetrically (an error of 2× costs the same as an error of 0.5×).
- **Leak-free** — all features must use only information available before the prediction date.

---

## Dataset Overview

The solution merges four data sources, all keyed on `UniqueID`:

| Source | File | Description |
|---|---|---|
| Labels | `Train.csv` / `Test.csv` | Target variable `next_3m_txn_count` for train; IDs for test |
| Transactions | `transactions_features.parquet` | Raw transaction-level data: date, amount, balance, type, debit/credit |
| Financials | `financials_features.parquet` | Monthly snapshots of Net Interest Income (NII) and Net Interest Revenue (NIR) per product |
| Demographics | `demographics_clean.parquet` | Customer attributes: age, gender, income category, occupation, city, banking type, etc. |

**Reference date** — the latest transaction date in the dataset — anchors all time-window calculations to prevent future leakage.

---

## Solution Architecture

The solution follows a **multi-stage stacking pipeline**:

```
Raw Data Sources
      │
      ▼
Feature Engineering (200+ features across 15 modules)
      │
      ▼
Base Models (4 algorithms × 5 seeds × 5 folds)
  ├── LightGBM (gbdt + early stopping, Optuna-tuned)
  ├── XGBoost
  ├── CatBoost
  └── ExtraTrees
      │
      ▼
Ensemble & Stacking
  ├── Nelder-Mead optimised blend
  └── LGB meta-learner (stacking on OOF predictions)
      │
      ▼
Post-Processing (V15 additions)
  ├── Ridge Calibration Model
  ├── Segment-Specific Multiplicative Scaling
  ├── Residual Correction (LGB on residuals)
  ├── Rank Averaging Blend (90/10)
  └── Smart Percentile Clipping
      │
      ▼
submission_v15.csv
```

All OOF (Out-of-Fold) predictions are used for every downstream step, so no information leaks from validation folds into the final output.

---

## Feature Engineering

Features are built from scratch across 15 dedicated modules, all computed relative to the reference date. No future data is used.

### RFM Features (`build_rfm`)
Classic Recency-Frequency-Monetary features computed over the customer's entire history:

- `recency_days` — days since last transaction (lower = more active)
- `frequency_total` — total transaction count
- `monetary_*` — sum, mean, std, median, max, min, IQR, coefficient of variation
- `first_txn_days` — customer age in days
- `active_span_days` — span between first and last transaction
- `freq_per_day` — normalised activity rate

### Window Features (`window_features`)
The same monetary and balance statistics are recomputed over rolling windows of 7, 14, 30, 60, 90, and 180 days. This gives the model a **multi-resolution view** of recent vs. historical behaviour — critical for detecting acceleration or deceleration.

### Monthly Velocity & Momentum (`build_monthly_velocity`)
Transaction counts per calendar month for the past 7 months. From these:

- `velocity_slope` — linear trend fitted to monthly counts (positive = accelerating)
- `recent_3m_avg` vs. `older_3m_avg`
- `momentum` — ratio of recent 3-month average to older 3-month average

### Year-Over-Year Lags (`build_yoy_lags`)
Month-level counts for the same calendar period in the prior year (Nov–Jan 2013/2014 vs. 2014/2015). Derived features:

- `seasonal_consistency` — did the customer transact in peak season both years?
- `yoy_growth_rate` — ratio of this year's peak count to last year's
- Per-month counts (`cnt_nov_2013` through `cnt_oct_2015`) for direct seasonal lookup

### Trend Features (`build_trend`)
Period-over-period transaction count ratios:

- `trend_30d` — last 30 days vs. 30–60 days ago
- `trend_90d` — last 90 days vs. 90–180 days ago
- `accel_30d` — last 30 days vs. 60–90 days ago

### Behavioural Features (`build_behavior`)
- `avg_gap_days` — mean gap between transactions
- `unique_active_days` — distinct days with a transaction
- `gap_std` — consistency of transaction timing
- `active_days_ratio` — active days as a fraction of customer lifespan

### Balance Features (`build_balance`)
- Mean, std, last, max, min, range, IQR of statement balance
- `bal_neg_count` / `bal_neg_ratio` — frequency of negative balance events

### Seasonality Features (`build_seasonality`)
- `peak_txn_count` / `non_peak_count` / `peak_ratio` — Nov–Jan peak season activity
- Per-month average transaction counts across all years (`month_avg_1` through `month_avg_12`)
- `preferred_month` — mode month of activity

### Debit/Credit Split (`build_dc_windows`)
Separate transaction counts and amounts for debit vs. credit transactions over 30-day and 90-day windows. `debit_credit_ratio` signals the nature of account usage.

### Transaction Type & Batch Pivots
One-hot-like count pivots for transaction type categories and batch descriptions. Captures channel and product usage patterns.

### Account Diversity (`build_account_features`)
- Number of distinct accounts used
- Max, min, std of per-account transaction counts
- `primary_acct_share` — fraction of transactions on the most-used account

### Financial Features (`build_fin_features`)
- Lifetime and windowed (3m, 6m) NII and NIR statistics
- Per-product NII aggregations (pivot of product × metric)
- Snapshot count (how many monthly financial records exist)

### Demographic Features (`build_demographics`)
Structured encoding of age, gender, income category (ordinal-encoded Low → High), occupation, industry, city, banking type, onboarding channel, marital status, and low-income flag. All categorical columns are label-encoded.

### Pseudo-Target Features
Monthly average transaction count per customer computed from all historical data:

- `hist_monthly_mean`, `hist_monthly_median`, `hist_monthly_std`
- `naive_3m_pred` — baseline prediction (historical monthly mean × 3)
- `recent_vs_hist_ratio` — is the customer currently above or below their own historical baseline?

### V15 Bias-Correction Features (`build_bias_correction_features`)
Eight features specifically designed to correct the systematic biases identified at the performance plateau:

| Feature | What it captures |
|---|---|
| `recent_vs_long_ratio` | Is recent 3m activity above or below all-time average? |
| `rec6_vs_long_ratio` | Same over 6 months |
| `vol_ratio_3_all` | Is short-term volatility shrinking (stabilising) or growing (erratic)? |
| `vol_ratio_6_all` | Same over 6 months |
| `cv_alltime` | All-time coefficient of variation |
| `cv_recent3` | Recent 3-month coefficient of variation |
| `cv_ratio` | Are they becoming more or less predictable than historically? |

### V15 Nonlinear Interaction Features (`build_nonlinear_interactions`)
Seven multiplicative interactions between existing features, targeting the specific failure modes of a log-error metric:

| Feature | Design Rationale |
|---|---|
| `recency_x_logfreq` | Recently active heavy users — the most under-predicted segment under RMSLE |
| `freq_x_trend90` | High-frequency + accelerating customers |
| `stability_score` | High regularity, low volatility → safe to trust a higher prediction |
| `yoy_x_trend_agree` | YoY and recent trend both point the same direction → reliable signal |
| `momentum_sq` | Quadratic term catches explosive accelerators missed by linear momentum |
| `calib_bias_pred` | Naive prediction scaled by recent-vs-historical ratio — the single best bias correction signal |
| `is_dormant_v15` / `dormant_weight` | Hard flag for customers who have nearly stopped transacting and have zero seasonal history |

### Group & Target Encoding
- Group statistics by `OccupationCategory` × `IndustryCategory` — how does each customer compare to peers in the same occupation and industry?
- Smoothed target encoding (k-fold, alpha=10) for `OccupationCategory`, `IndustryCategory`, `ResidentialCityName`, `CustomerBankingType`, `CustomerOnboardingChannel`

---

## Modelling Pipeline

### Base Models
All base models are trained with 5-fold cross-validation and 5 random seeds to reduce variance. OOF predictions are accumulated for downstream stacking.

**LightGBM** — primary model, hyperparameters tuned with Optuna (40 trials, TPE sampler). Key settings: gbdt boosting with early stopping, regularisation penalty on overfitting gap, 5-fold × 5-seed averaging.

**XGBoost** — tree-based ensemble with histogram splitting, 5-fold × 5-seed, early stopping at 150 rounds.

**CatBoost** — gradient boosting with symmetric trees, 5-fold × 3-seed, early stopping.

**ExtraTrees** — random subspace ensemble (800 trees, 60% features), no early stopping, single seed.

All predictions are in log1p space throughout (matching RMSLE optimisation).

### Optuna Hyperparameter Search
LightGBM parameters are searched with 40 trials on the following axes: learning rate (0.005–0.03), number of leaves (32–128), max depth (6–10), minimum child samples (40–150), feature and bagging fractions (0.6–0.85), L1/L2 regularisation, minimum split gain, and the `extra_trees` flag. The objective penalises overfitting explicitly by adding `0.1 × |valid_rmse − train_rmse|` to the validation RMSE.

### Stacking / Ensembling
OOF predictions from all base models (and the naive baseline) form a meta-feature matrix. Two ensemble methods are evaluated and the best is selected:

- **Nelder-Mead blend** — unconstrained optimisation of non-negative weights over the meta-matrix, minimising OOF RMSLE.
- **LGB meta-learner** — a heavily regularised LightGBM (max 7 leaves, L1=L2=3, 2000 rounds with early stopping) trained on the meta-matrix in OOF fashion.

---

## Post-Processing & Calibration

This is the core contribution of v15 and where the remaining gains after the plateau were found.

### Step 1 — Calibration Model (Ridge Regression)
A 5-fold Ridge regression (alpha=10) is trained to map `(prediction, log_recency, log_frequency, momentum, recent_vs_long_ratio, stability_score, is_dormant)` → corrected log1p prediction. Heavy regularisation ensures it only corrects **systematic** bias, not individual noise. Applied only if it improves OOF RMSLE.

### Step 2 — Segment-Specific Multiplicative Scaling
Four customer segments are identified with known directional biases. For each, a grid search finds the optimal multiplicative correction (expressed as `log(1 ± alpha)` addition in log space) that improves both segment-level and overall OOF RMSLE:

| Segment | Direction | Rationale |
|---|---|---|
| Dormant (`is_dormant_v15 == 1`) | Reduce | Model consistently over-predicts customers who have nearly stopped transacting |
| Low-activity (bottom 10% by frequency) | Reduce | Sparse history inflates naive predictions |
| High-frequency + accelerating (top 10% frequency, momentum > 1.2) | Increase | Model under-predicts the most active customers under log-error |
| Hot-recently (`recent_vs_long_ratio > 1.5`) | Increase | Customers recently running far above historical baseline |

### Step 3 — Residual Correction
A second LightGBM (8 leaves, very high regularisation, 400 rounds with early stopping) is trained on the residuals of the calibrated predictions. Applied only if it improves OOF RMSLE.

### Step 4 — Rank Averaging (90/10 Blend)
Predictions are rank-averaged against empirical quantiles of the training log-target distribution. The rank-averaged version is blended at 10% weight with the raw predictions. This dampens outlier inflation while preserving the signal for typical customers.

### Step 5 — Smart Clipping
Final predictions are clipped to the 0.5th–99.5th percentile range of training log-targets. This removes impossible extreme predictions without distorting the bulk of the distribution.

---

## Evaluation Metric

**Root Mean Squared Log Error (RMSLE)**:

```
RMSLE = sqrt( mean( (log(1 + y_pred) - log(1 + y_true))² ) )
```

Properties relevant to this problem:

- Penalises **percentage errors** rather than absolute errors — predicting 200 when true is 100 costs the same as predicting 50 when true is 100.
- Does not penalise under-prediction and over-prediction differently, but the log transformation means errors on small counts (near zero) matter more in relative terms.
- The log1p transformation (rather than log) handles zero counts gracefully.
- All model training uses `log1p(target)` as the label so gradient steps directly minimise RMSLE.

---

## Project Structure

```
nedbank/
├── data/
│   ├── Train.csv                              # Training labels
│   ├── Test.csv                               # Test IDs
│   ├── demographics_clean/
│   │   └── demographics_clean.parquet         # Customer demographics
│   ├── financials_features/
│   │   └── financials_features.parquet        # Monthly NII/NIR snapshots
│   └── transactions_features/
│       └── transactions_features.parquet      # Transaction history
├── outputs/
│   ├── submission_v15.csv                     # Final submission file
│   └── importance_v14.png                     # Top-30 feature importance chart
└── nedbank_v15.ipynb                          # Main solution notebook
```

---

## Setup & Usage

### Prerequisites

```bash
pip install lightgbm xgboost catboost optuna scikit-learn pandas numpy scipy matplotlib
```

### Running the Notebook

1. Place all data files in the directory structure shown above.
2. Update `DATA_DIR` and `OUTPUT_DIR` in the **Setup** cell to match your local paths.
3. Run all cells in order. The pipeline will:
   - Load and merge all data sources
   - Build all feature groups
   - Run Optuna hyperparameter search (40 trials — ~30–60 minutes on CPU)
   - Train all base models (5 seeds × 5 folds each — the most time-consuming step)
   - Run the full calibration and post-processing pipeline
   - Write `submission_v15.csv` to `OUTPUT_DIR`

### Key Configuration Parameters

| Parameter | Default | Description |
|---|---|---|
| `SEED` | 42 | Global random seed |
| `N_FOLDS` | 5 | Cross-validation folds |
| `BASE_SEEDS` | [42, 137, 271, 555, 999] | Seeds for multi-seed averaging |
| `RANK_BLEND` | 0.10 | Weight of rank-averaged predictions in the final blend |
| Optuna `n_trials` | 40 | Hyperparameter search budget |

---

## Version History & Key Decisions

### v13 — Performance Plateau
The model reached RMSLE ≈ 0.386 with a mature feature set and multi-seed ensembling. Adding more features, deeper trees, or additional models produced no further improvement.

**Diagnosis:** The remaining error was not from underfitting or overfitting — it was **directional bias per segment**. The model systematically over-predicted dormant customers and under-predicted highly active ones.

### v14 — Blending Bug Fix
Discovered a critical bug: the stacking layer was applying `StandardScaler` to OOF predictions that were already in log1p space, then calling `expm1` on the z-scores — producing garbage outputs. The fix was to operate the meta-learner and Nelder-Mead blend directly on raw log1p OOF predictions without any scaling.

### v15 — Bias Correction (Current)
Instead of adding more features indiscriminately, v15 adds exactly 15 targeted features:

- 8 bias-correction features (ratio proxies, volatility ratios, CV comparisons)
- 7 nonlinear interaction features (recency × log-frequency, momentum², dormant flags, etc.)

And introduces three new post-processing stages:

- Ridge calibration model using prediction + behavioural context
- Segment-specific multiplicative scaling (4 segments, OOF-validated)
- Rank-averaging blend (10%)

The guiding principle of v15: **at a plateau, gains come from correcting what the model gets wrong, not from giving it more of what it already has.**

---

## Results Summary

| Model / Stage | OOF RMSLE |
|---|---|
| Naive baseline (hist mean × 3) | ~0.50+ |
| LightGBM (multi-seed) | reported per run |
| XGBoost (multi-seed) | reported per run |
| CatBoost (multi-seed) | reported per run |
| ExtraTrees | reported per run |
| LGB meta-learner | reported per run |
| Nelder-Mead blend | reported per run |
| + Ridge calibration | reported per run |
| + Segment scaling | reported per run |
| + Rank averaging | reported per run |
| **Leaderboard baseline** | **0.3859** |

All OOF scores are computed on held-out folds; no score uses the full training set as its own validation.

---

## Design Principles

**No future leakage.** Every feature is computed from transactions occurring on or before the reference date. Year-over-year windows look at the same calendar period in the prior year — they do not peek into the prediction window.

**RMSLE-consistent training.** All models receive `log1p(target)` as the label. All OOF predictions remain in log1p space until the very last step (`expm1` → submission). Mixing log and linear spaces at intermediate steps was the root cause of the v13 blending bug.

**Validate every post-processing step.** The calibration model, segment corrections, residual correction, and rank blend are each applied only if they improve OOF RMSLE. The pipeline never blindly applies a heuristic.

**Separate concerns.** Feature engineering, base model training, stacking, and post-processing are cleanly separated. This makes it easy to ablate any individual stage and measure its contribution.
