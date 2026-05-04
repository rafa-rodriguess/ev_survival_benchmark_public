# EV Charging Network Survival Benchmark

A systematic survival analysis benchmark for electric vehicle (EV) charging user churn prediction, applied to a large-scale public longitudinal dataset. This repository contains the full reproducible pipeline — from raw data ingestion through model training, ensemble construction, feature ablation, interpretability analysis, and paper figure generation.

> **Dataset source:** Zhang et al. (2025). *EV charging transaction dataset, Jiaxing, China (2019–2021)*. Figshare DOI: [10.6084/m9.figshare.28182251.v3](https://doi.org/10.6084/m9.figshare.28182251.v3)

---

## Overview

The benchmark models user churn as a **survival (time-to-event) problem**, where the event of interest is the first inactivity gap exceeding 90 days. This framing allows:

- Handling right-censored users (still active at the end of observation)
- Generating calibrated survival curves and multi-horizon risk estimates
- Comparing dynamic (time-varying covariate) models against static enrollment-level baselines

The pipeline spans **seven stages (A–G)** and evaluates **24 model configurations** across four methodological families:

| Family | Description |
|--------|-------------|
| **A — Dynamic Weekly** | Discrete-time hazard models on a person-period panel with time-varying covariates (weekly update) |
| **B — Static Comparables** | Enrollment-level models using first-month aggregates; continuous-time formulation |
| **C — Neural (Static)** | Deep learning survival models (DeepSurv, PC-Hazard, DeepHit) on enrollment features |
| **Ensemble** | Ridge-Cox and ElasticNet-Cox meta-learners stacked over OOF predictions |

**Champion result:** E4 Ridge-Cox ensemble — Harrell C-index = **0.8926** on the held-out test set (16,830 users), validated by 6 programmatic integrity checks including a permutation test 101σ above the null distribution.

---

## Repository Structure

```
.
├── ev_bench_orchestrator.py            # Full pipeline runner (A → G)
├── ev_bench_A_foundation.py            # Stage A  — data ingestion
├── ev_bench_A5_eda.py                  # Stage A.5 — EDA gates
├── ev_bench_B_feature_engineering.py   # Stage B  — feature construction
├── ev_bench_C_split_and_audit.py       # Stage C  — train/val/test split
├── ev_bench_C2_chron_split.py          # Stage C2 — chronological split
├── ev_bench_D_01_contract_runtime.py   # Stage D01 — runtime contract
├── ev_bench_D_02A_linear_discrete_hazard.py
├── ev_bench_D_02B_weighted_sensibility.py
├── ev_bench_D_03A_neural_discrete_hazard.py
├── ev_bench_D_03B_neural_discrete_hazard_weighted.py
├── ev_bench_D_03c_pc_hazard.py
├── ev_bench_D_04_cox_early_window.py
├── ev_bench_D_04b_strat_cox.py
├── ev_bench_D_04c_ph_diag.py
├── ev_bench_D_04c_tv_cox.py
├── ev_bench_D_05_deepsurv.py
├── ev_bench_D_06A_poisson_piecewise.py
├── ev_bench_D_06B_weighted_sensibility.py
├── ev_bench_D_07A_gb_weekly_hazard.py
├── ev_bench_D_07B_gb_weighted_sensibility.py
├── ev_bench_D_08A_catboost_weekly_hazard.py
├── ev_bench_D_08B_catboost_weighted_sensibility.py
├── ev_bench_D_09_rsf.py
├── ev_bench_D_10_gb_cox.py
├── ev_bench_D_11_weibull_aft.py
├── ev_bench_D_12_royston_parmar.py
├── ev_bench_D_13_xgboost_aft.py
├── ev_bench_D_14_mtlr.py
├── ev_bench_D_15_deephit.py
├── ev_bench_D_17_cure_mixture.py
├── ev_bench_D_18_fine_gray.py
├── ev_bench_D_19_ensemble_contract.py  # Stage D19 — ensemble design matrix
├── ev_bench_D_19A_val_pool.py          # Stage D19A — validation pool metrics
├── ev_bench_D_19B_selection.py         # Stage D19B — model selection
├── ev_bench_D_19C_train_eval.py        # Stage D19C — meta-learner training
├── ev_bench_D_19D_leaderboard.py       # Stage D19D — ensemble leaderboard
├── ev_bench_D_19E_summary.py           # Stage D19E — E4 champion summary
├── ev_bench_D_20_consolidation.py      # Stage D20 — grand leaderboard
├── ev_bench_D_21_binary_baseline.py    # Stage D21 — binary XGBoost baseline
├── ev_bench_D_22_label_sensitivity_retrain.py  # Stage D22 — threshold sensitivity
├── ev_bench_E_posthoc_audits.py        # Stage E   — stratified audits
├── ev_bench_F_ablation_stability.py    # Stage F   — feature ablation
├── ev_bench_G_01_bootstrap_ci.py       # Stage G01 — bootstrap confidence intervals
├── ev_bench_G_02_fault_engagement_interaction.py  # Stage G02 — KM interaction
├── ev_bench_G_03_shap_treebased.py     # Stage G03 — TreeSHAP
├── ev_bench_G_04_paper_source.py       # Stage G04 — paper figures & tables
├── benchmark_shared_config_ev.toml     # Shared runtime configuration
├── benchmark_modeling_contract_ev.toml # Modeling contract (features, HPs)
├── util.py                             # DuckDB helpers
├── outputs_ev/                         # All pipeline outputs (generated)
│   ├── ev_benchmark.duckdb             # Central DuckDB store
│   ├── data/                           # Processed CSVs
│   ├── eda/                            # EDA plots and summaries
│   ├── models/                         # Serialised model files (.joblib, .cbm, .pt)
│   ├── tables/                         # Intermediate tables
│   ├── figures/                        # Figures (excluding paper-source)
│   ├── ensemble/                       # OOF predictions and meta-learner artefacts
│   ├── ablation/                       # Stage F ablation results
│   ├── shap/                           # TreeSHAP matrices and CSV summaries
│   ├── metadata/                       # JSON config and audit artefacts
│   └── paper_source/                   # Final paper figures, tables, and JSON
├── paper/                              # LaTeX manuscript
│   ├── paper.tex
│   ├── paper_humanized.tex             # Humanized version
│   ├── paper_humanized.pdf
│   └── refs.bib
└── util/                               # Developer utilities
```

---

## Pipeline Stages

### Stage A — Dataset Ingestion (`ev_bench_A_foundation.py`)

Downloads and validates the raw Zhang et al. (2025) dataset from Figshare (441,077 charging sessions from 92 posts across 3 districts in Jiaxing, China). Applies location grouping (13 raw values → 6 canonical groups), parses timestamps, and builds the **enrollment backbone** — one row per cohort user with churn event indicator (`δ`) and time-to-event in weeks. Writes `raw_transactions`, `raw_weather`, `raw_tou_price`, and `ev_enrollment_backbone` to DuckDB.

### Stage A.5 — Pre-Modeling EDA (`ev_bench_A5_eda.py`)

Seven gated analyses that inform design decisions before any model is trained:
1. Inter-session gap distribution → finalises 90-day churn threshold
2. Kaplan-Meier curves by `location_group` + log-rank test
3. Global KM cure-fraction detection (gates Stage D17)
4. COVID stationarity test (Chow breakpoint on weekly transaction volume)
5. Univariate C-index ranking of candidate features
6. Kendall correlation matrix of weekly-level features
7. Event rate and censoring breakdown by location and district

### Stage B — Feature Engineering (`ev_bench_B_feature_engineering.py`)

Constructs two artefacts:
- **`ev_panel_weekly`** — person-period panel: one row per (UserID, week), with 20+ time-varying covariates (session counts, energy, fault rates, engagement trajectory features, TOU fractions, weather). Used by all Family A models.
- **`ev_enrollment_static`** — one row per user with enrollment-level features (first-4-week aggregates) and competing-risk event indicator (`δ_cr`: 0=censored, 1=volitional, 2=structural). Used by Family B/C models.

### Stage C — Split & Audit (`ev_bench_C_split_and_audit.py`)

Stratified 3-way split (55% train / 15% val / 30% test) at the user level, stratified by `δ × location_group`. Produces locked split index tables in DuckDB and filtered CSV exports. Writes split audit metadata including event rates, distribution checks, and stratum balance.

### Stage C2 — Chronological Split (`ev_bench_C2_chron_split.py`)

Alternative temporal-robustness split: users are ordered by `first_session_date`, and the test set consists of the 30% of users who registered latest (cutoff = 70th percentile). Used to confirm that C1 results are not an artefact of randomisation.

### Stage D01 — Runtime Contract (`ev_bench_D_01_contract_runtime.py`)

Bootstraps the D-stage execution: validates the feature contract against the live DuckDB schema, materialises `ev_d01_runtime_contract` and `ev_d01_modeling_contract` tables consumed by all D02–D18 model stages. Acts as a circuit-breaker — any schema drift causes an immediate, informative failure.

### Stage D02–D18 — Model Training

Each file trains one model family configuration, runs a hyperparameter grid search on the validation set, evaluates the champion configuration on the test set, and writes results to DuckDB. All stages follow the same output contract.

| Stage | Model | Family |
|-------|-------|--------|
| D02A | Logistic Discrete-Time Hazard | A |
| D02B | Weighted Logistic DTH | A |
| D03A | Neural Discrete Hazard (DeepHit-style) | A |
| D03B | Weighted Neural DTH | A |
| D03c | **PC-Hazard** (piecewise-constant neural) | A |
| D04  | Cox PH — early-window static | B |
| D04b | Stratified Cox PH | B |
| D04c | **TV-Cox** (Andersen-Gill, time-varying) | A |
| D05  | **DeepSurv** | B/C |
| D06A | Poisson piecewise-constant | A |
| D06B | Weighted Poisson | A |
| D07A | **GBM-WH** (Gradient Boosting weekly hazard) | A |
| D07B | Weighted GBM | A |
| D08A | **CatBoost-WH** (CatBoost weekly hazard) | A |
| D08B | Weighted CatBoost | A |
| D09  | **RSF** (Random Survival Forest) | B |
| D10  | GB-Cox | B |
| D11  | Weibull AFT | B |
| D12  | Royston-Parmar spline | B |
| D13  | **XGBoost AFT** | B |
| D14  | MTLR (Multi-Task Logistic Regression) | B |
| D15  | **DeepHit** | B/C |
| D17  | Cure Mixture model | B |
| D18  | Fine-Gray competing risks | B |

Models in **bold** are included in the ensemble pool.

### Stage D19 — Ensemble Construction (`ev_bench_D_19*.py`)

Five sub-stages build and evaluate the ensemble meta-learner:

- **D19** — Declares the experiment matrix: 20-model pool × 12 selection strategies × 5 K-values × 6 ensemble methods ≈ 500+ configurations
- **D19A** — Computes validation-set metrics for the full model pool (OOF predictions)
- **D19B** — Applies all selection strategies (single-metric, Borda, TOPSIS, greedy Spearman diversity, LOO/LOI)
- **D19C** — Trains Ridge-Cox and ElasticNet-Cox meta-learners on OOF predictions
- **D19D** — Ranks all ensemble configurations on the test set
- **D19E** — Champion summary: **E4 Ridge-Cox** (S04 Borda, k=3: TV-Cox + GBM-WH + XGBoost AFT)

### Stage D20 — Grand Leaderboard (`ev_bench_D_20_consolidation.py`)

Merges all `*_primary_metrics` tables from DuckDB into a unified ranked leaderboard across all 24 model configurations. Computes relative C-index improvements and reports IBS, time-dependent AUC, and calibration summaries.

### Stage D21 — Binary Baseline (`ev_bench_D_21_binary_baseline.py`)

XGBoost binary classifier at a fixed 52-week horizon, used as a non-survival point of comparison. Highlights the limitations of ignoring right-censoring.

### Stage D22 — Label Sensitivity with Retraining (`ev_bench_D_22_label_sensitivity_retrain.py`)

Full model retraining (TV-Cox and Cox PH) under alternative churn thresholds: 60, 90, and 120 days. Confirms that the relative performance ranking is robust to the choice of inactivity threshold.

### Stage E — Post-Hoc Audits (`ev_bench_E_posthoc_audits.py`)

Stratified C-index breakdowns across six audit axes:
- E1: by `location_group` (Highway, Urban-commercial, Transit, Leisure, Institutional, Industrial)
- E2: by temperature quartile (cold / mild / warm / hot)
- E3: by COVID entry cohort (Q1-2020 vs rest)
- E4: by TOU peak-fraction tertile (low / medium / high)
- E5: Naïve Brier@52w by location group
- E6: Cross-model, cross-stratum summary table

### Stage F — Ablation & Stability (`ev_bench_F_ablation_stability.py`)

Three ablation axes with **no model retraining** (hyperparameters fixed):
- **F1** — Feature ablation on TV-Cox and PC-Hazard: measures ΔC-index when trajectory features (lag-1, delta, 4-week rolling) are removed. Architecture-invariant test.
- **F2** — Feature ablation on DeepSurv: tests value of weather and seasonality features in static models.
- **F3** — Leave-one-out ensemble: re-fits Ridge-Cox meta-learner with 9 of 10 OOF columns to measure each member's marginal contribution.

### Stage G01 — Bootstrap CIs (`ev_bench_G_01_bootstrap_ci.py`)

200-resample user-level bootstrap confidence intervals for C-index (TV-Cox and E4 ensemble) and IBS (PC-Hazard, DeepSurv, RSF). Frozen predictions — no model refit. Confirms E4 bootstrap CI [0.8874, 0.8973] exceeds TV-Cox [0.8270, 0.8407].

### Stage G02 — Fault-Engagement Interaction (`ev_bench_G_02_fault_engagement_interaction.py`)

Kaplan-Meier analysis testing whether fault exposure accelerates churn primarily for low-engagement users. Computes log-rank p-values and ΔS(12w), ΔS(52w) by engagement quartile × fault group.

### Stage G03 — TreeSHAP (`ev_bench_G_03_shap_treebased.py`)

TreeSHAP interpretability for GBM-WH and CatBoost-WH on 5,000 sampled test-panel rows. Generates beeswarm plots and convergence analysis (Spearman ρ between model SHAP rankings). Confirms session frequency and engagement regularity as top churn predictors across both architectures.

### Stage G04 — Paper Source of Truth (`ev_bench_G_04_paper_source.py`)

Single authoritative source for all numbers, tables, and figures appearing in the manuscript. Reads all upstream DuckDB artefacts and emits final paper elements to `outputs_ev/paper_source/`. Includes reliability diagrams (Figure C1), decision curves (Figure C2), and the tuning summary and label sensitivity analyses formerly maintained in separate scripts.

---

## Configuration Files

### `benchmark_shared_config_ev.toml`

Shared runtime settings consumed by every stage (A–G). Key parameters:

| Section | Key | Value |
|---------|-----|-------|
| `[benchmark]` | `seed` | 42 |
| `[benchmark]` | `test_size` | 0.30 |
| `[benchmark]` | `val_size` | 0.15 |
| `[churn]` | `churn_gap_days` | 90 |
| `[paths]` | `duckdb_filename` | `ev_benchmark.duckdb` |
| `[runtime]` | `cpu_cores` | configurable |

### `benchmark_modeling_contract_ev.toml`

Modeling contract declaring feature lists, hyperparameter grids, evaluation horizons, and calibration settings. Changes to this file break benchmark comparability and must be versioned.

---

## Orchestrator

```bash
# Run the full pipeline (C1 + C2 splits)
python ev_bench_orchestrator.py

# Resume from last failed stage
python ev_bench_orchestrator.py --resume

# Run specific stages only
python ev_bench_orchestrator.py --stages A,B,C,D

# Run C1 split only
python ev_bench_orchestrator.py --splits c1

# Dry-run — list all steps without executing
python ev_bench_orchestrator.py --dry-run
```

The orchestrator writes a resumable status file to `run_logs/orchestrator_status.json` and a timestamped log to `run_logs/orchestrator_YYYYMMDD_HHMMSS.log`.

---

## Key Outputs

All pipeline outputs land under `outputs_ev/`:

| Path | Description |
|------|-------------|
| `ev_benchmark.duckdb` | Central DuckDB file with all 200+ materialised tables |
| `data/*.csv` | Processed panel and enrollment datasets (train/val/test) |
| `eda/` | EDA plots: KM curves, gap distributions, correlation heatmaps |
| `models/` | Serialised models: `.joblib` (sklearn/sksurv), `.cbm` (CatBoost), `.pt` (PyTorch) |
| `ensemble/` | OOF prediction parquets, meta-learner coefficients |
| `ablation/` | Feature ablation C-index tables |
| `shap/` | TreeSHAP matrices (`.npy`) and global summaries (`.csv`) |
| `paper_source/tables/*.csv` | Final tables as they appear in the paper |
| `paper_source/figures/*.png` | Final figures as they appear in the paper |
| `paper_source/json/*.json` | Integrity check records, bootstrap CIs, SHAP convergence |
| `metadata/*.json` | Per-stage audit metadata with timestamps and run provenance |

---

## Requirements

- Python ≥ 3.11 (uses built-in `tomllib`)
- DuckDB
- scikit-learn, scikit-survival (`sksurv`)
- lifelines
- pycox (PC-Hazard, DeepSurv, DeepHit)
- xgboost, catboost, lightgbm
- torch, torchtuples
- shap
- matplotlib, seaborn

Install all dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note:** The raw dataset is not included in this repository. On first run, Stage A will download `Dataset.zip` (~50 MB) automatically from Figshare, or you can place the extracted CSVs in `raw_data/Dataset/`.

---

## Evaluation Protocol

All model stages follow an identical evaluation protocol:

1. **Hyperparameter tuning** on the validation set (grid sizes: 4–24 candidates per model)
2. **Test evaluation** on the locked 30% test set (16,830 users), performed once
3. **Metrics reported:** Harrell C-index, time-dependent concordance (`pycox concordance_td`), Integrated Brier Score (IBS), Brier@{4,8,12,24,52}w, time-dependent AUC, and Mean ACE (calibration)
4. **Stratified metrics** by `location_group`, TOU tier, and COVID cohort for all champion models
5. **Integrity checks** for the E4 champion: partition overlap (zero shared UserIDs), null-model baseline (C ≈ 0.50), permutation test (200 shuffles, empirical p < 0.005)

Two evaluation protocols are compared:
- **C1** — user-stratified random split (primary)
- **C2** — chronological split (temporal robustness)

---

## Citation

If you use this benchmark or dataset, please cite:

```bibtex
@dataset{zhang2025ev,
  author    = {Zhang, ...},
  title     = {EV Charging Transaction Dataset, Jiaxing, China},
  year      = {2025},
  doi       = {10.6084/m9.figshare.28182251.v3},
  publisher = {Figshare}
}
```

---

## License

See [LICENSE](LICENSE) for details.
