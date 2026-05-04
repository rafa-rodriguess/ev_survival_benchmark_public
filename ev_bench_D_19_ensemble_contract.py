from __future__ import annotations

"""Stage D19 — Ensemble Benchmark Contract.

Declares the full model pool, selection strategies, ensemble methods,
and generates the experiment matrix (selection × K × ensemble method).

Imported by D19A (val pool metrics), D19B (model selection), D19C (train/eval).
When run directly: scans available val_pred files, generates the experiment
matrix, and persists it to DuckDB + parquet.

──────────────────────────────────────────────────────────────────────────────
Model pool — 20 non-redundant base models (24 total − 4 sensibility variants):
  D02A  D03A  D03B  D03c  D04   D04b  D04c  D05
  D06A  D07A  D08A  D09   D10   D11   D12   D13
  D14   D15   D17   D18

Excluded (redundant sensibility variants): D02B, D06B, D07B, D08B

Selection tiers:
  T1 — Single-metric:         S01 (C-index), S02 (IBS), S03 (mean td-AUC)
  T2 — Multi-criteria:        S04 (Borda Count), S05 (TOPSIS), S06 (Wtd Score)
  T3 — Diversity:             S07_85/90/95 (Greedy Spearman), S08 (Min-Avg Corr)
  T4 — Marginal contribution: S09 (Leave-One-In greedy), S10 (Leave-One-Out)
  T5 — Calibration / Pareto:  S11 (Top-K by ACE), S12 (Pareto front C×IBS)

K variants (where applicable): 3, 5, 7, 10, ALL

Ensemble methods:
  E1 — Simple Average              (no training)
  E2 — C-index Weighted Average    (no training, weights ∝ val c_index)
  E3 — Rank-Weighted Average       (no training, weights ∝ 1/rank)
  E4 — Ridge-Cox (l1_ratio=1e-4)   (meta-learner, trained on val set)
  E5 — ElasticNet-Cox (l1_ratio=0.5) (meta-learner, trained on val set)
  E6 — Bayesian Model Averaging    (no training, Boltzmann T=0.1)

Experiment matrix dimensions:
  10 K-variant selection methods × 5 K values = 50 sel configs
   3 Greedy Spearman variants (θ)               =  3 sel configs
   1 Pareto front                               =  1 sel config
  ─────────────────────────────────────────────────────────────
  54 selection configs × 6 ensemble methods    = 324 total configs

DuckDB output tables:
  ev_d19_model_pool         — model pool with val_pred availability status
  ev_d19_selection_catalog  — selection method definitions
  ev_d19_ensemble_catalog   — ensemble method definitions
  ev_d19_experiment_matrix  — full config × ensemble matrix (status = pending)

Files:
  outputs_ev/ensemble/d19_model_pool.parquet
  outputs_ev/ensemble/d19_experiment_matrix.parquet
  outputs_ev/metadata/ev_d19_contract.json
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd
from ev_exec_log import log_exec

if sys.version_info >= (3, 11):
    import tomllib as toml_reader
else:
    import tomli as toml_reader

# ─────────────────────────────────────────────────────────────────────────────
STAGE_ID    = "D19"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"
CONTRACT_FILE      = "benchmark_modeling_contract_ev.toml"

# ─────────────────────────────────────────────────────────────────────────────
# MODEL POOL
# 20 non-redundant base models.  Sensibility variants (D02B, D06B, D07B, D08B)
# are excluded because each duplicates its parent family with only weight
# perturbations, adding noise rather than orthogonal signal to the ensemble.
#
# EV_ENSEMBLE_BLACKLIST — optional env var (comma-separated model_ids) to
# exclude specific models from the pool at runtime.  Example:
#   EV_ENSEMBLE_BLACKLIST=d04c python ev_bench_D_19_ensemble_contract.py
# Use case: sensitivity analysis without TV-Cox (case-mix artefact in C2).
# ─────────────────────────────────────────────────────────────────────────────
import os as _os
_BLACKLIST: set[str] = {
    m.strip().lower()
    for m in _os.environ.get("EV_ENSEMBLE_BLACKLIST", "").split(",")
    if m.strip()
}

MODEL_POOL: list[dict] = [
    m for m in [
    {"model_id": "d02a", "label": "D02A — DTH Linear",            "family": "A", "lp_col": "lp_d02a"},
    {"model_id": "d03a", "label": "D03A — Neural DTH",             "family": "A", "lp_col": "lp_d03a"},
    {"model_id": "d03b", "label": "D03B — Neural DTH Weighted",    "family": "A", "lp_col": "lp_d03b"},
    {"model_id": "d03c", "label": "D03c — PCHazard",               "family": "A", "lp_col": "lp_d03c"},
    {"model_id": "d04",  "label": "D04  — Cox PH Static",          "family": "B", "lp_col": "lp_d04"},
    {"model_id": "d04b", "label": "D04b — Stratified Cox PH",      "family": "B", "lp_col": "lp_d04b"},
    {"model_id": "d04c", "label": "D04c — TV-Cox Andersen-Gill",   "family": "A", "lp_col": "lp_d04c"},
    {"model_id": "d05",  "label": "D05  — DeepSurv",               "family": "B", "lp_col": "lp_d05"},
    {"model_id": "d06a", "label": "D06A — Piecewise Exponential",  "family": "A", "lp_col": "lp_d06a"},
    {"model_id": "d07a", "label": "D07A — GB Weekly Hazard",       "family": "A", "lp_col": "lp_d07a"},
    {"model_id": "d08a", "label": "D08A — CatBoost Weekly Hazard", "family": "A", "lp_col": "lp_d08a"},
    {"model_id": "d09",  "label": "D09  — Random Survival Forest", "family": "B", "lp_col": "lp_d09"},
    {"model_id": "d10",  "label": "D10  — GradBoost Cox",          "family": "B", "lp_col": "lp_d10"},
    {"model_id": "d11",  "label": "D11  — Weibull AFT",            "family": "B", "lp_col": "lp_d11"},
    {"model_id": "d12",  "label": "D12  — Royston-Parmár SPH",     "family": "B", "lp_col": "lp_d12"},
    {"model_id": "d13",  "label": "D13  — XGBoost AFT",            "family": "B", "lp_col": "lp_d13"},
    {"model_id": "d14",  "label": "D14  — Neural MTLR",            "family": "B", "lp_col": "lp_d14"},
    {"model_id": "d15",  "label": "D15  — DeepHit",                "family": "B", "lp_col": "lp_d15"},
    {"model_id": "d17",  "label": "D17  — Cure Mixture",           "family": "B", "lp_col": "lp_d17"},
    {"model_id": "d18",  "label": "D18  — Fine & Gray CS-Cox",     "family": "B", "lp_col": "lp_d18"},
    ] if m["model_id"] not in _BLACKLIST
]

if _BLACKLIST:
    print(f"  [D19] EV_ENSEMBLE_BLACKLIST active: excluding {sorted(_BLACKLIST)}")
    print(f"  [D19] Model pool size: {len(MODEL_POOL)} (from 20)")

MODEL_IDS: list[str] = [m["model_id"] for m in MODEL_POOL]

# ─────────────────────────────────────────────────────────────────────────────
# K VARIANTS — applied to every selection method that sets k_variants=True
# ─────────────────────────────────────────────────────────────────────────────
K_VARIANTS: list[int | str] = [3, 5, 7, 10, "ALL"]

# ─────────────────────────────────────────────────────────────────────────────
# SELECTION METHODS
#
# k_variants : True  → generate one experiment row per K in K_VARIANTS
#              False → single row, K = all available models (e.g. Pareto, S07)
# params     : additional hyper-parameters consumed by D19B
# ─────────────────────────────────────────────────────────────────────────────
SELECTION_METHODS: list[dict] = [
    # ── Tier 1 — Single-metric baselines ───────────────────────────────────
    {
        "sel_id": "S01", "tier": 1,
        "name":   "Top-K by C-index",
        "description": (
            "Sort models by val C-index (descending). Select Top-K."
        ),
        "k_variants": True,
        "params": {"metric": "c_index", "direction": "max"},
    },
    {
        "sel_id": "S02", "tier": 1,
        "name":   "Top-K by IBS",
        "description": (
            "Sort models by val Integrated Brier Score (ascending). Select Top-K."
        ),
        "k_variants": True,
        "params": {"metric": "ibs", "direction": "min"},
    },
    {
        "sel_id": "S03", "tier": 1,
        "name":   "Top-K by mean td-AUC",
        "description": (
            "Sort models by mean td-AUC-IPCW across benchmark horizons "
            "(descending). Select Top-K."
        ),
        "k_variants": True,
        "params": {"metric": "td_auc_mean", "direction": "max"},
    },
    # ── Tier 2 — Multi-criteria aggregation ────────────────────────────────
    {
        "sel_id": "S04", "tier": 2,
        "name":   "Borda Count",
        "description": (
            "Rank models independently by each criterion. Sum ordinal ranks "
            "(lower = better). Select Top-K by Borda score. "
            "Criteria: c_index↑, ibs↓, td_auc_mean↑, ace_mean↓."
        ),
        "k_variants": True,
        "params": {
            "criteria": [
                {"metric": "c_index",     "direction": "max"},
                {"metric": "ibs",         "direction": "min"},
                {"metric": "td_auc_mean", "direction": "max"},
                {"metric": "ace_mean",    "direction": "min"},
            ],
        },
    },
    {
        "sel_id": "S05", "tier": 2,
        "name":   "TOPSIS",
        "description": (
            "Technique for Order of Preference by Similarity to Ideal Solution. "
            "Normalize criteria, compute distance to ideal best / worst. "
            "Select Top-K by relative closeness score."
        ),
        "k_variants": True,
        "params": {
            "criteria": [
                {"metric": "c_index",     "direction": "max", "weight": 0.35},
                {"metric": "ibs",         "direction": "min", "weight": 0.35},
                {"metric": "td_auc_mean", "direction": "max", "weight": 0.20},
                {"metric": "ace_mean",    "direction": "min", "weight": 0.10},
            ],
        },
    },
    {
        "sel_id": "S06", "tier": 2,
        "name":   "Weighted Score (equal weights)",
        "description": (
            "Min-max normalize each metric; invert cost criteria so that "
            "higher = better for all. Weighted average with equal weights (0.25 each). "
            "Select Top-K by composite score."
        ),
        "k_variants": True,
        "params": {
            "criteria": [
                {"metric": "c_index",     "direction": "max", "weight": 0.25},
                {"metric": "ibs",         "direction": "min", "weight": 0.25},
                {"metric": "td_auc_mean", "direction": "max", "weight": 0.25},
                {"metric": "ace_mean",    "direction": "min", "weight": 0.25},
            ],
        },
    },
    # ── Tier 3 — Diversity ─────────────────────────────────────────────────
    {
        "sel_id": "S07_85", "tier": 3,
        "name":   "Greedy Spearman Diversity (θ=0.85)",
        "description": (
            "Greedy forward selection seeded by best val C-index model. "
            "Add candidate only if max pairwise Spearman correlation with "
            "already-selected models < θ=0.85. No K parameter."
        ),
        "k_variants": False,
        "params": {"theta": 0.85, "seed_metric": "c_index"},
    },
    {
        "sel_id": "S07_90", "tier": 3,
        "name":   "Greedy Spearman Diversity (θ=0.90)",
        "description": "Greedy Spearman diversity, θ=0.90.",
        "k_variants": False,
        "params": {"theta": 0.90, "seed_metric": "c_index"},
    },
    {
        "sel_id": "S07_95", "tier": 3,
        "name":   "Greedy Spearman Diversity (θ=0.95)",
        "description": "Greedy Spearman diversity, θ=0.95.",
        "k_variants": False,
        "params": {"theta": 0.95, "seed_metric": "c_index"},
    },
    {
        "sel_id": "S08", "tier": 3,
        "name":   "Min-Avg Correlation",
        "description": (
            "Select K models with the lowest mean pairwise Spearman correlation "
            "within the chosen subset (exhaustive for K≤7, greedy otherwise), "
            "maximizing ensemble diversity."
        ),
        "k_variants": True,
        "params": {"corr_method": "spearman"},
    },
    # ── Tier 4 — Marginal contribution ─────────────────────────────────────
    {
        "sel_id": "S09", "tier": 4,
        "name":   "Leave-One-In Greedy Forward",
        "description": (
            "Greedy forward selection: at each step add the model that "
            "maximally increases the simple-average val C-index of the "
            "current subset. Stop at K models."
        ),
        "k_variants": True,
        "params": {"gain_metric": "c_index"},
    },
    {
        "sel_id": "S10", "tier": 4,
        "name":   "Leave-One-Out Contribution",
        "description": (
            "For each model, compute |ΔC-index| when it is removed from the "
            "full-pool simple average. Rank by contribution descending. "
            "Select Top-K."
        ),
        "k_variants": True,
        "params": {"gain_metric": "c_index"},
    },
    # ── Tier 5 — Calibration & Pareto ─────────────────────────────────────
    {
        "sel_id": "S11", "tier": 5,
        "name":   "Top-K by Mean ACE (calibration)",
        "description": (
            "Sort models by mean Absolute Calibration Error across horizons "
            "(ascending = better calibrated). Select Top-K."
        ),
        "k_variants": True,
        "params": {"metric": "ace_mean", "direction": "min"},
    },
    {
        "sel_id": "S12", "tier": 5,
        "name":   "Pareto Front (C-index × IBS)",
        "description": (
            "Select all models on the Pareto-optimal front of "
            "{c_index↑, ibs↓}. No K parameter — set size depends on data."
        ),
        "k_variants": False,
        "params": {
            "objectives": [
                {"metric": "c_index", "direction": "max"},
                {"metric": "ibs",     "direction": "min"},
            ],
        },
    },
]

SELECTION_IDS: list[str] = [s["sel_id"] for s in SELECTION_METHODS]

# ─────────────────────────────────────────────────────────────────────────────
# ENSEMBLE METHODS
# ─────────────────────────────────────────────────────────────────────────────
ENSEMBLE_METHODS: list[dict] = [
    {
        "ens_id": "E1",
        "name":   "Simple Average",
        "description": "Unweighted mean of selected model lp scores. No training required.",
        "trained": False,
        "params": {},
    },
    {
        "ens_id": "E2",
        "name":   "C-index Weighted Average",
        "description": (
            "Weighted mean: weights ∝ val C-index (softmax-normalized so that "
            "better models receive exponentially higher weight). No training."
        ),
        "trained": False,
        "params": {"weight_metric": "c_index", "normalize": "softmax"},
    },
    {
        "ens_id": "E3",
        "name":   "Rank-Weighted Average",
        "description": (
            "Weights ∝ 1/(rank by val C-index), normalized to sum to 1. "
            "Robust to outlier metric values. No training."
        ),
        "trained": False,
        "params": {"weight_metric": "c_index_rank"},
    },
    {
        "ens_id": "E4",
        "name":   "Ridge-Cox",
        "description": (
            "CoxnetSurvivalAnalysis(l1_ratio=1e-4). Quasi-Ridge (near-L2) Cox "
            "meta-learner. Alpha selected by 3-fold GroupKFold CV on val set "
            "(grouped by UserID). Grid: 20 log-spaced alphas."
        ),
        "trained": True,
        "params": {"l1_ratio": 1e-4, "n_alphas": 20, "cv_folds": 3},
    },
    {
        "ens_id": "E5",
        "name":   "ElasticNet-Cox",
        "description": (
            "CoxnetSurvivalAnalysis(l1_ratio=0.5). L1+L2 Cox meta-learner — "
            "sparsity-inducing, may select fewer base models. "
            "Alpha grid and CV identical to E4."
        ),
        "trained": True,
        "params": {"l1_ratio": 0.5, "n_alphas": 20, "cv_folds": 3},
    },
    {
        "ens_id": "E6",
        "name":   "Bayesian Model Averaging",
        "description": (
            "Boltzmann weighting: w_i ∝ exp(c_index_i / T), T=0.1. "
            "Low temperature amplifies differences between models. No training."
        ),
        "trained": False,
        "params": {"temperature": 0.1, "weight_metric": "c_index"},
    },
]

ENSEMBLE_IDS: list[str] = [e["ens_id"] for e in ENSEMBLE_METHODS]

# ─────────────────────────────────────────────────────────────────────────────
# METRICS CONFIG
# Describes how each selection metric is sourced from DuckDB.
# Used by D19A to build the per-model val-set metric vector.
# All metrics come from the TEST-set tables (produced by each base script);
# D19A will recompute the equivalent metrics ON THE VAL SET from val_pred files.
# ─────────────────────────────────────────────────────────────────────────────
METRICS_CONFIG: list[dict] = [
    {
        "metric_id":   "c_index",
        "duckdb_table_suffix": "primary_metrics",      # ev_d{xx}_primary_metrics
        "filter_col":  "metric_name",
        "filter_val":  "c_index",
        "value_col":   "metric_value",
        "agg":         "first",
        "direction":   "max",
        "description": "Concordance index (val set, concordance_td)",
    },
    {
        "metric_id":   "ibs",
        "duckdb_table_suffix": "primary_metrics",
        "filter_col":  "metric_name",
        "filter_val":  "ibs",
        "value_col":   "metric_value",
        "agg":         "first",
        "direction":   "min",
        "description": "Integrated Brier Score (val set)",
    },
    {
        "metric_id":   "td_auc_mean",
        "duckdb_table_suffix": "secondary_metrics",    # ev_d{xx}_secondary_metrics
        "filter_col":  "metric_name",
        "filter_val":  "td_auc_ipcw",
        "value_col":   "metric_value",
        "agg":         "mean",
        "direction":   "max",
        "description": "Mean td-AUC-IPCW across benchmark horizons (val set)",
    },
    {
        "metric_id":   "ace_mean",
        "duckdb_table_suffix": "calibration_summary",  # ev_d{xx}_calibration_summary
        "filter_col":  None,                            # no filter — average all rows
        "filter_val":  None,
        "value_col":   "mean_ace",
        "agg":         "mean",
        "direction":   "min",
        "description": "Mean absolute calibration error across horizons (val set)",
    },
]

import os as _os
_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")

# DuckDB + panel constants (shared with base model scripts)
PANEL_TABLE   = f"ev_panel_weekly{_SPLIT}"
VAL_IDS_TABLE = f"ev_val_ids{_SPLIT}"
DURATION_COL  = "event_time_weeks"
EVENT_COL     = "delta"


# ─────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────────────────────────────────────
def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log_block(b: str, t: str) -> None:
    print(f"\n[START] {STAGE_ID}.{b} — {_ts()}\n"
          f"# {'='*62}\n# {b} — {t}\n# {'='*62}", flush=True)


def log_end(b: str) -> None:
    print(f"[END]   {STAGE_ID}.{b} — {_ts()}", flush=True)


def log_progress(b: str, msg: str) -> None:
    print(f"  [{b}] {msg}", flush=True)


def print_artifact(label: str, location: str) -> None:
    print(f"  ARTIFACT | {label:45s} | {location}", flush=True)


def materialize_table(con: duckdb.DuckDBPyConnection, df: pd.DataFrame,
                      table_name: str) -> None:
    table_name = f"{table_name}{_SPLIT}"
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.register("_tmp_df", df)
    con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM _tmp_df")
    con.unregister("_tmp_df")
    n = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    print(f"    → {table_name}: {n:,} rows", flush=True)


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Experiment matrix generator
# ─────────────────────────────────────────────────────────────────────────────
def generate_experiment_matrix(n_available: int) -> pd.DataFrame:
    """Build the full (selection_config × ensemble_method) experiment matrix.

    Parameters
    ----------
    n_available : int
        Number of models with val_pred files currently available.
        Used to cap K and resolve K='ALL'.

    Returns
    -------
    pd.DataFrame  with columns:
        config_id, sel_id, sel_name, sel_tier, k, k_effective,
        ens_id, ens_name, trained, status
    """
    rows: list[dict] = []

    for sel in SELECTION_METHODS:
        sid      = sel["sel_id"]
        sid_low  = sid.lower()

        k_list: list[int | str | None] = (
            K_VARIANTS if sel["k_variants"] else [None]
        )

        for k in k_list:
            if k is None:
                # Fixed-K methods (Pareto, Greedy Spearman): use all available
                k_eff, k_label, k_tag = n_available, "ALL", "kAL"
            elif k == "ALL":
                k_eff, k_label, k_tag = n_available, "ALL", "kAL"
            else:
                k_eff   = min(int(k), n_available)
                k_label = str(k)
                k_tag   = f"k{int(k):02d}"

            for ens in ENSEMBLE_METHODS:
                eid     = ens["ens_id"]
                eid_low = eid.lower()

                if sel["k_variants"]:
                    config_id = f"{sid_low}_{k_tag}_{eid_low}"
                else:
                    config_id = f"{sid_low}_{eid_low}"

                rows.append({
                    "config_id":   config_id,
                    "sel_id":      sid,
                    "sel_name":    sel["name"],
                    "sel_tier":    sel["tier"],
                    "k":           k_label,
                    "k_effective": k_eff,
                    "ens_id":      eid,
                    "ens_name":    ens["name"],
                    "trained":     ens["trained"],
                    "status":      "pending",
                    # result columns — filled by D19C
                    "val_c_index":    None,
                    "val_ibs":        None,
                    "val_td_auc":     None,
                    "test_c_index":   None,
                    "test_ibs":       None,
                    "test_td_auc":    None,
                    "n_models_used":  None,
                    "model_ids_used": None,
                })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap
# ─────────────────────────────────────────────────────────────────────────────
def load_context() -> tuple[duckdb.DuckDBPyConnection, Path, Path, Path]:
    log_block("1", "Bootstrap — load config and open DuckDB")

    with open(PROJECT_ROOT / SHARED_CONFIG_FILE, "rb") as f:
        shared_cfg = toml_reader.load(f)

    paths      = shared_cfg["paths"]
    output_dir = PROJECT_ROOT / paths["output_dir"]
    models_dir = output_dir / paths.get("models_subdir", "models")
    metadata_dir = output_dir / paths["metadata_subdir"]
    ensemble_dir = output_dir / "ensemble"
    duckdb_path  = output_dir / paths["duckdb_filename"]

    for d in (metadata_dir, ensemble_dir):
        d.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(duckdb_path))
    log_progress("1", f"DuckDB  : {duckdb_path}")
    log_progress("1", f"Models  : {models_dir}")
    log_progress("1", f"Ensemble: {ensemble_dir}")
    log_end("1")
    return con, models_dir, metadata_dir, ensemble_dir


# ─────────────────────────────────────────────────────────────────────────────
# Stage B1 — scan available val_pred files
# ─────────────────────────────────────────────────────────────────────────────
def scan_val_pred(models_dir: Path) -> pd.DataFrame:
    log_block("B1", "Scan val_pred availability")

    rows = []
    for m in MODEL_POOL:
        mid  = m["model_id"]
        path = models_dir / f"{mid}_val_pred{_SPLIT}.parquet"
        rows.append({
            **m,
            "val_pred_path": str(path),
            "available":     path.exists(),
        })

    df = pd.DataFrame(rows)
    n_avail = df["available"].sum()
    n_total = len(df)

    log_progress("B1", f"Available: {n_avail}/{n_total} models have val_pred")

    for _, row in df.iterrows():
        status = "OK " if row["available"] else "MISSING"
        log_progress("B1", f"  {status}  {row['model_id']:6s}  {row['label']}")

    if n_avail < n_total:
        missing = df.loc[~df["available"], "model_id"].tolist()
        log_progress("B1", f"WARNING: {len(missing)} models missing val_pred "
                           f"→ will be excluded from this run: {missing}")

    log_end("B1")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Stage B2 — generate experiment matrix
# ─────────────────────────────────────────────────────────────────────────────
def build_matrix(pool_df: pd.DataFrame) -> pd.DataFrame:
    log_block("B2", "Generate experiment matrix")

    n_available = int(pool_df["available"].sum())
    matrix_df   = generate_experiment_matrix(n_available)

    n_configs = len(matrix_df)
    n_trained = matrix_df["trained"].sum()

    log_progress("B2", f"Available models      : {n_available}")
    log_progress("B2", f"Total configs         : {n_configs}")
    log_progress("B2", f"  — untrained methods : {n_configs - n_trained}")
    log_progress("B2", f"  — trained methods   : {n_trained}")
    log_progress("B2", f"  — unique sel configs: "
                       f"{matrix_df['sel_id'].nunique()} × "
                       f"{matrix_df['k'].nunique()} K values")
    log_progress("B2", f"  — ensemble methods  : {matrix_df['ens_id'].nunique()}")

    log_end("B2")
    return matrix_df


# ─────────────────────────────────────────────────────────────────────────────
# Stage B3 — persist to DuckDB + parquet
# ─────────────────────────────────────────────────────────────────────────────
def persist(
    con: duckdb.DuckDBPyConnection,
    pool_df: pd.DataFrame,
    matrix_df: pd.DataFrame,
    metadata_dir: Path,
    ensemble_dir: Path,
) -> dict:
    log_block("B3", "Persist contract tables")

    # ── DuckDB tables ──────────────────────────────────────────────────────
    materialize_table(con, pool_df,    "ev_d19_model_pool")
    materialize_table(con, matrix_df,  "ev_d19_experiment_matrix")

    sel_catalog = pd.DataFrame([
        {
            "sel_id":      s["sel_id"],
            "tier":        s["tier"],
            "name":        s["name"],
            "k_variants":  s["k_variants"],
            "description": s["description"],
            "params_json": json.dumps(s["params"]),
        }
        for s in SELECTION_METHODS
    ])
    materialize_table(con, sel_catalog, "ev_d19_selection_catalog")

    ens_catalog = pd.DataFrame([
        {
            "ens_id":      e["ens_id"],
            "name":        e["name"],
            "trained":     e["trained"],
            "description": e["description"],
            "params_json": json.dumps(e["params"]),
        }
        for e in ENSEMBLE_METHODS
    ])
    materialize_table(con, ens_catalog, "ev_d19_ensemble_catalog")

    # ── Parquet files ──────────────────────────────────────────────────────
    pool_path   = ensemble_dir / "d19_model_pool.parquet"
    matrix_path = ensemble_dir / "d19_experiment_matrix.parquet"
    pool_df.to_parquet(pool_path,   index=False)
    matrix_df.to_parquet(matrix_path, index=False)
    print_artifact("d19_model_pool",        str(pool_path))
    print_artifact("d19_experiment_matrix", str(matrix_path))

    # ── JSON metadata ──────────────────────────────────────────────────────
    meta = {
        "stage":              STAGE_ID,
        "script":             SCRIPT_NAME,
        "generated_at":       _ts(),
        "n_pool_models":      len(pool_df),
        "n_available_models": int(pool_df["available"].sum()),
        "n_selection_methods": len(SELECTION_METHODS),
        "k_variants":         [str(k) for k in K_VARIANTS],
        "n_ensemble_methods": len(ENSEMBLE_METHODS),
        "n_total_configs":    len(matrix_df),
        "model_ids":          MODEL_IDS,
        "excluded_models":    ["d02b", "d06b", "d07b", "d08b"],
        "exclusion_reason":   "Redundant sensibility variants of their parent models",
    }
    json_path = metadata_dir / "ev_d19_contract.json"
    save_json(meta, json_path)
    print_artifact("ev_d19_contract.json", str(json_path))

    log_end("B3")
    return meta


# ─────────────────────────────────────────────────────────────────────────────
# Stage B4 — print summary table
# ─────────────────────────────────────────────────────────────────────────────
def print_summary(matrix_df: pd.DataFrame) -> None:
    log_block("B4", "Experiment matrix summary")

    # Configs per tier
    tier_summary = (
        matrix_df
        .drop_duplicates(subset=["sel_id", "k"])
        .groupby("sel_tier")
        .size()
        .reset_index(name="n_sel_configs")
    )
    tier_summary["n_configs_total"] = tier_summary["n_sel_configs"] * len(ENSEMBLE_METHODS)

    print("\n  ┌─────────────────────────────────────────────────────────┐")
    print("  │  Tier  │  Selection configs  │  Total configs (×6 ens)  │")
    print("  ├─────────────────────────────────────────────────────────┤")
    for _, row in tier_summary.iterrows():
        print(f"  │   T{int(row['sel_tier'])}   │        "
              f"{int(row['n_sel_configs']):>4}         │          "
              f"{int(row['n_configs_total']):>5}             │")
    total_sel = int(tier_summary["n_sel_configs"].sum())
    total_cfg = int(tier_summary["n_configs_total"].sum())
    print("  ├─────────────────────────────────────────────────────────┤")
    print(f"  │ TOTAL  │        {total_sel:>4}         │          {total_cfg:>5}             │")
    print("  └─────────────────────────────────────────────────────────┘\n")

    # Trained vs untrained
    n_trained   = int(matrix_df["trained"].sum())
    n_untrained = len(matrix_df) - n_trained
    log_progress("B4", f"  Untrained configs (E1/E2/E3/E6): {n_untrained}")
    log_progress("B4", f"  Trained configs   (E4/E5):       {n_trained}")

    log_end("B4")


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    log_exec(SCRIPT_NAME, "START")
    print(f"\n{'#'*68}")
    print(f"#  {STAGE_ID} — Ensemble Benchmark Contract                           #")
    print(f"#  {_ts()}                              #")
    print(f"{'#'*68}\n")

    con, models_dir, metadata_dir, ensemble_dir = load_context()

    pool_df   = scan_val_pred(models_dir)
    matrix_df = build_matrix(pool_df)
    meta      = persist(con, pool_df, matrix_df, metadata_dir, ensemble_dir)

    print_summary(matrix_df)

    n_missing = len(pool_df) - int(pool_df["available"].sum())
    if n_missing:
        print(f"\n  ⚠  {n_missing} model(s) missing val_pred — run their base scripts first.")
        print(f"     Missing: "
              f"{pool_df.loc[~pool_df['available'], 'model_id'].tolist()}")

    print(f"\n  Contract complete — {meta['n_total_configs']} configurations registered.")
    print(f"  Next step: ev_bench_D_19A_val_pool.py  (compute val-set metrics)\n")

    con.close()
    log_exec(SCRIPT_NAME, "END")


if __name__ == "__main__":
    main()
