from __future__ import annotations

"""Stage D08B — CatBoost weekly DTH (fault-weighted sensitivity).

What this file does
-------------------
- Identical to D08A but passes  sample_weight = 1 + 3.0 × fault_rate_week
  to CatBoostClassifier.fit() during both tuning and final fit,
  up-weighting person-period observations with high fault activity.
- Sensitivity test: isolates the effect of fault weighting on discrimination
  (C-index) and calibration (IBS) relative to the unweighted D08A baseline.
- No weights at inference time.
- CatBoost handles categorical features natively (no OHE or sklearn
  preprocessor needed).

Expected inputs
---------------
- benchmark_shared_config_ev.toml
- benchmark_modeling_contract_ev.toml
- outputs_ev/metadata/ev_d01_modeling_config.json  (written by D01)
- outputs_ev/ev_benchmark.duckdb                   (tables from B + C),
  includes fault_rate_week column in ev_panel_weekly.

Expected outputs (DuckDB)
-------------------------
  ev_d08b_treatment_audit
  ev_d08b_feature_manifest
  ev_d08b_tuning_results
  ev_d08b_test_predictions
  ev_d08b_primary_metrics
  ev_d08b_brier_by_horizon
  ev_d08b_secondary_metrics
  ev_d08b_support_by_horizon
  ev_d08b_stratified_metrics
  ev_d08b_calibration_summary
  ev_d08b_calibration_bins

Expected file artefacts
-----------------------
  outputs_ev/models/ev_d08b_model.cbm
  outputs_ev/models/d08b_oof.parquet
  outputs_ev/metadata/ev_d08b_config.json

Failure policy
--------------
Missing upstream artefacts, TOML keys, DuckDB tables, or feature columns
raise immediately.  No fallback or silent degradation.
"""

import gc
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from pycox.evaluation import EvalSurv
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sksurv.metrics import brier_score as sksurv_brier_score
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv, check_y_survival
from ev_exec_log import log_exec

if sys.version_info >= (3, 11):
    import tomllib as toml_reader
else:
    import tomli as toml_reader

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
import os as _os
_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")

STAGE_ID = "D08B"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent

SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"
CONTRACT_FILE = "benchmark_modeling_contract_ev.toml"
D01_METADATA_FILE = "ev_d01_modeling_config.json"

PANEL_TABLE = f"ev_panel_weekly{_SPLIT}"
TRAIN_IDS_TABLE = f"ev_train_ids{_SPLIT}"
TEST_IDS_TABLE = f"ev_test_ids{_SPLIT}"
REQUIRED_UPSTREAM_TABLES = [PANEL_TABLE, TRAIN_IDS_TABLE, TEST_IDS_TABLE]

REQUIRED_PANEL_COLS = [
    "UserID",
    "week",
    "event_at_week",
    "delta",
    "event_time_weeks",
    "location_group",
    "fault_rate_week",
]

CATEGORICAL_FEATURES = ["location_group"]
FAULT_WEIGHT_COLUMN = "fault_rate_week"
FAULT_WEIGHT_BASE = 1.0
FAULT_WEIGHT_MULTIPLIER = 3.0

MODEL_ID = "ev_d08b"
VALIDATION_TEST_SIZE = 0.20
EPSILON = 1e-8

# Candidate hyperparameter grid (same as D08A / reference D08B)
CATBOOST_CANDIDATE_GRID = (
    {"depth": 4, "learning_rate": 0.05, "iterations": 250, "l2_leaf_reg": 3.0},
    {"depth": 6, "learning_rate": 0.06, "iterations": 350, "l2_leaf_reg": 3.0},
    {"depth": 4, "learning_rate": 0.10, "iterations": 250, "l2_leaf_reg": 10.0},
    {"depth": 6, "learning_rate": 0.05, "iterations": 450, "l2_leaf_reg": 10.0},
)

CATBOOST_SEARCH_ROW_CAP = 120_000
CATBOOST_FINAL_ROW_CAP = 180_000
CATBOOST_MAX_EVENT_SHARE = 0.50
CATBOOST_MIN_NEGATIVE_SHARE = 0.25

PREVIEW_ROWS = 10


# ---------------------------------------------------------------------------
# Context dataclass
# ---------------------------------------------------------------------------
@dataclass
class PipelineContext:
    project_root: Path
    output_dir: Path
    metadata_dir: Path
    models_dir: Path
    duckdb_path: Path
    shared_config: dict[str, Any]
    modeling_contract: dict[str, Any]
    seed: int
    cpu_cores: int
    benchmark_horizons: list[int]
    calibration_bins: int
    numeric_features: list[str]
    all_features: list[str]
    con: duckdb.DuckDBPyConnection


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------
def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log_block(block: str, title: str) -> None:
    print(f"\n[START] {STAGE_ID}.{block} — {_ts()}")
    print("# " + "=" * 62)
    print(f"# {block} — {title}")
    print("# " + "=" * 62, flush=True)


def log_end(block: str) -> None:
    print(f"[END]   {STAGE_ID}.{block} — {_ts()}", flush=True)


def log_progress(block: str, msg: str) -> None:
    print(f"  [{block}] {msg}", flush=True)


def print_artifact(label: str, location: str) -> None:
    print(f"  ARTIFACT | {label:45s} | {location}", flush=True)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def require_keys(mapping: dict, keys: list[str], ctx: str) -> None:
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise KeyError(f"{ctx} missing required keys: {', '.join(missing)}")


def require_tables(con: duckdb.DuckDBPyConnection, tables: list[str]) -> None:
    existing = set(con.execute("SHOW TABLES").fetchdf()["name"].tolist())
    missing = [t for t in tables if t not in existing]
    if missing:
        raise FileNotFoundError(f"{STAGE_ID}: missing DuckDB table(s): {', '.join(missing)}")


def require_columns(df: pd.DataFrame, cols: list[str], table: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{table} missing columns: {', '.join(missing)}")


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def materialize_table(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, table_name: str) -> None:
    table_name = f"{table_name}{_SPLIT}"
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.register("_tmp_df", df)
    con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM _tmp_df")
    con.unregister("_tmp_df")
    n = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    print(f"    → {table_name}: {n:,} rows", flush=True)


# ---------------------------------------------------------------------------
# CatBoost row-sampling helpers
# ---------------------------------------------------------------------------
def _safe_catboost_row_budget(n_rows: int, n_features: int, requested_cap: int) -> int:
    """Reduce cap if feature count or dataset size makes full allocation unworkable."""
    feature_adjusted = max(60_000, int(4_500_000 / max(1, n_features)))
    return int(min(n_rows, requested_cap, feature_adjusted))


def _sample_catboost_rows(
    df: pd.DataFrame,
    target: np.ndarray,
    row_cap: int,
    seed: int,
) -> np.ndarray:
    """Stratified sample by (event × week-bucket) up to row_cap, preserving event rate."""
    target = np.asarray(target, dtype=np.int32)
    if df.shape[0] <= row_cap:
        return np.arange(df.shape[0], dtype=np.int32)

    rng = np.random.default_rng(seed)
    work = df[["week"]].copy()
    work["event"] = target
    work["row_idx"] = np.arange(df.shape[0], dtype=np.int32)
    work["week_bucket"] = pd.cut(
        work["week"].astype(float),
        bins=[-np.inf, 4, 8, 16, np.inf],
        labels=["w01_04", "w05_08", "w09_16", "w17_plus"],
        include_lowest=True,
    ).astype(str)
    work["stratum"] = work["event"].astype(str) + "__" + work["week_bucket"]

    pos_idx = work.loc[work["event"] == 1, "row_idx"].to_numpy(dtype=np.int32)
    neg_idx = work.loc[work["event"] == 0, "row_idx"].to_numpy(dtype=np.int32)

    max_pos = int(row_cap * CATBOOST_MAX_EVENT_SHARE)
    pos_sample = rng.choice(pos_idx, size=max_pos, replace=False).astype(np.int32) if pos_idx.shape[0] > max_pos else pos_idx
    remaining = max(max(0, row_cap - pos_sample.shape[0]), int(row_cap * CATBOOST_MIN_NEGATIVE_SHARE))
    remaining = min(remaining, neg_idx.shape[0])

    neg_pool = work.loc[work["event"] == 0, ["row_idx", "stratum"]].copy()
    neg_chunks: list[np.ndarray] = []
    if remaining > 0 and not neg_pool.empty:
        stratum_counts = neg_pool["stratum"].value_counts().sort_index()
        raw_alloc = (stratum_counts / stratum_counts.sum()) * remaining
        alloc = np.floor(raw_alloc).astype(int)
        residual = int(remaining - alloc.sum())
        if residual > 0:
            for s in (raw_alloc - alloc).sort_values(ascending=False).index[:residual]:
                alloc.loc[s] += 1
        for s, n_take in alloc.items():
            if n_take <= 0:
                continue
            s_idx = neg_pool.loc[neg_pool["stratum"] == s, "row_idx"].to_numpy(dtype=np.int32)
            neg_chunks.append(
                s_idx if s_idx.shape[0] <= n_take
                else rng.choice(s_idx, size=int(n_take), replace=False).astype(np.int32)
            )

    neg_sample = np.concatenate(neg_chunks).astype(np.int32) if neg_chunks else np.empty(0, dtype=np.int32)
    sampled = np.concatenate([pos_sample, neg_sample]).astype(np.int32)
    if sampled.shape[0] > row_cap:
        sampled = rng.choice(sampled, size=row_cap, replace=False).astype(np.int32)
    sampled.sort()
    return sampled


# ---------------------------------------------------------------------------
# CatBoost frame sanitisation
# ---------------------------------------------------------------------------
def sanitize_catboost_frame(
    frame: pd.DataFrame,
    categorical_features: list[str],
    numeric_features: list[str],
    frame_name: str,
) -> pd.DataFrame:
    """Convert categoricals to explicit strings and validate numerics for CatBoost."""
    safe = frame.copy()
    missing_cols = [c for c in categorical_features + numeric_features if c not in safe.columns]
    if missing_cols:
        raise KeyError(f"{frame_name} missing CatBoost feature columns: {', '.join(missing_cols)}")

    for col in categorical_features:
        s = safe[col].astype("string")
        s = s.fillna("missing")
        s = s.replace({"<NA>": "missing", "nan": "missing", "None": "missing"})
        safe[col] = s.astype(str)

    for col in numeric_features:
        safe[col] = pd.to_numeric(safe[col], errors="raise").astype(float)

    if safe[categorical_features].isna().any().any():
        raise ValueError(f"{frame_name} still has NA in categorical columns after sanitisation.")
    num_mat = safe[numeric_features].to_numpy(dtype=float)
    if np.isinf(num_mat).any():
        raise ValueError(f"{frame_name} contains infinite numeric values for CatBoost.")

    return safe[categorical_features + numeric_features]


# ---------------------------------------------------------------------------
# Context initialisation
# ---------------------------------------------------------------------------
def initialise_context() -> PipelineContext:
    log_block("1", "Bootstrap — load configs and open DuckDB")

    shared_cfg_path = PROJECT_ROOT / SHARED_CONFIG_FILE
    contract_path = PROJECT_ROOT / CONTRACT_FILE
    d01_meta_path = PROJECT_ROOT / "outputs_ev" / "metadata" / D01_METADATA_FILE

    for p in [shared_cfg_path, contract_path, d01_meta_path]:
        if not p.exists():
            raise FileNotFoundError(f"{STAGE_ID}: required file not found: {p}")

    with open(shared_cfg_path, "rb") as f:
        shared_cfg = toml_reader.load(f)
    with open(contract_path, "rb") as f:
        modeling_contract = toml_reader.load(f)

    require_keys(shared_cfg, ["paths", "benchmark", "runtime"], SHARED_CONFIG_FILE)
    require_keys(modeling_contract, ["benchmark", "feature_contract"], CONTRACT_FILE)

    paths = shared_cfg["paths"]
    output_dir = PROJECT_ROOT / paths["output_dir"]
    metadata_dir = output_dir / paths["metadata_subdir"]
    models_dir = output_dir / paths.get("models_subdir", "models")
    duckdb_path = output_dir / paths["duckdb_filename"]

    models_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    if not duckdb_path.exists():
        raise FileNotFoundError(f"{STAGE_ID}: DuckDB not found at {duckdb_path}")

    con = duckdb.connect(str(duckdb_path))
    log_progress("1", f"DuckDB opened: {duckdb_path}")

    bench = modeling_contract["benchmark"]
    require_keys(bench, ["seed", "benchmark_horizons", "calibration_bins"], "[benchmark]")
    seed = int(bench["seed"])
    horizons = [int(h) for h in bench["benchmark_horizons"]]
    cal_bins = int(bench["calibration_bins"])

    fc = modeling_contract["feature_contract"]
    require_keys(fc, ["dynamic_arm_features_linear"], "[feature_contract]")
    linear_features: list[str] = list(fc["dynamic_arm_features_linear"])
    numeric_features = [f for f in linear_features if f not in CATEGORICAL_FEATURES]

    cpu_cores = int(shared_cfg.get("runtime", {}).get("cpu_cores", 1))

    log_progress("1", f"seed={seed}  horizons={horizons}  cpu_cores={cpu_cores}")
    log_progress("1", f"n_candidates={len(CATBOOST_CANDIDATE_GRID)}  search_cap={CATBOOST_SEARCH_ROW_CAP:,}  final_cap={CATBOOST_FINAL_ROW_CAP:,}")
    log_progress("1", f"fault weight: {FAULT_WEIGHT_BASE} + {FAULT_WEIGHT_MULTIPLIER} × {FAULT_WEIGHT_COLUMN}")
    log_progress("1", f"linear features ({len(linear_features)}): {linear_features}")

    return PipelineContext(
        project_root=PROJECT_ROOT,
        output_dir=output_dir,
        metadata_dir=metadata_dir,
        models_dir=models_dir,
        duckdb_path=duckdb_path,
        shared_config=shared_cfg,
        modeling_contract=modeling_contract,
        seed=seed,
        cpu_cores=cpu_cores,
        benchmark_horizons=horizons,
        calibration_bins=cal_bins,
        numeric_features=numeric_features,
        all_features=linear_features,
        con=con,
    )


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_panel_splits(ctx: PipelineContext) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Returns (train_df, test_df, fault_weights_train)."""
    log_block("2", "Load and validate person-period panel splits")

    require_tables(ctx.con, REQUIRED_UPSTREAM_TABLES)

    train_df = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p "
        f"JOIN {TRAIN_IDS_TABLE} t ON p.UserID = t.UserID"
    ).fetchdf()
    test_df = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p "
        f"JOIN {TEST_IDS_TABLE} t ON p.UserID = t.UserID"
    ).fetchdf()

    for name, df in [("train", train_df), ("test", test_df)]:
        require_columns(df, REQUIRED_PANEL_COLS + ctx.all_features, f"ev_panel_weekly ({name})")
        if df.empty:
            raise ValueError(f"{STAGE_ID}: {name} panel is empty after ID join.")

    log_progress("2", f"train: {train_df.shape}  users={train_df['UserID'].nunique():,}")
    log_progress("2", f"test:  {test_df.shape}    users={test_df['UserID'].nunique():,}")

    train_df = train_df.sort_values(["UserID", "week"]).reset_index(drop=True)
    test_df  = test_df.sort_values(["UserID", "week"]).reset_index(drop=True)

    # Compute per-row fault weights (train only; not used at inference)
    fault_vals = pd.to_numeric(train_df[FAULT_WEIGHT_COLUMN], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy()
    fault_weights = FAULT_WEIGHT_BASE + FAULT_WEIGHT_MULTIPLIER * fault_vals
    w_mean = float(fault_weights.mean())
    w_max  = float(fault_weights.max())
    log_progress("2", f"fault weights — mean={w_mean:.4f}  max={w_max:.4f}  strategy=1+3×fault_rate_week")

    train_event_rate = float(train_df["event_at_week"].mean())
    test_event_rate  = float(test_df["event_at_week"].mean())
    log_progress("2", f"row-level event rate — train={train_event_rate:.4f}  test={test_event_rate:.4f}")

    audit_df = pd.DataFrame({
        "key": [
            "stage", "train_rows", "train_users", "test_rows", "test_users",
            "train_event_rate_at_row", "test_event_rate_at_row",
            "n_features", "numeric_features", "categorical_features",
            "catboost_search_row_cap", "catboost_final_row_cap",
            "fault_weight_col", "fault_weight_base", "fault_weight_multiplier",
            "fault_weight_mean", "fault_weight_max",
        ],
        "value": [
            STAGE_ID,
            str(len(train_df)), str(train_df["UserID"].nunique()),
            str(len(test_df)),  str(test_df["UserID"].nunique()),
            f"{train_event_rate:.6f}", f"{test_event_rate:.6f}",
            str(len(ctx.all_features)),
            ", ".join(ctx.numeric_features),
            ", ".join(CATEGORICAL_FEATURES),
            str(CATBOOST_SEARCH_ROW_CAP),
            str(CATBOOST_FINAL_ROW_CAP),
            FAULT_WEIGHT_COLUMN,
            str(FAULT_WEIGHT_BASE),
            str(FAULT_WEIGHT_MULTIPLIER),
            f"{w_mean:.6f}",
            f"{w_max:.6f}",
        ],
    })
    materialize_table(ctx.con, audit_df, "ev_d08b_treatment_audit")

    feature_manifest_df = pd.DataFrame({
        "feature_name": ctx.all_features,
        "role": ["categorical" if f in CATEGORICAL_FEATURES else "numeric" for f in ctx.all_features],
        "present_in_train": [f in train_df.columns for f in ctx.all_features],
        "present_in_test":  [f in test_df.columns  for f in ctx.all_features],
    })
    materialize_table(ctx.con, feature_manifest_df, "ev_d08b_feature_manifest")

    log_end("2")
    return train_df, test_df, fault_weights


# ---------------------------------------------------------------------------
# Survival truth helpers
# ---------------------------------------------------------------------------
def build_user_truth(df: pd.DataFrame, name: str) -> pd.DataFrame:
    required = ["UserID", "delta", "event_time_weeks"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"{name} missing columns for truth construction: {', '.join(missing)}")
    truth = (
        df.groupby("UserID", as_index=False)
        .agg(event=("delta", "max"), duration=("event_time_weeks", "first"))
        .sort_values("UserID")
        .reset_index(drop=True)
    )
    truth["duration"] = truth["duration"].apply(lambda t: max(1, int(np.floor(t))))
    truth["event"]    = truth["event"].astype(int)
    if truth["duration"].lt(0).any():
        raise ValueError(f"{name}: negative durations found.")
    return truth[["UserID", "event", "duration"]]


def get_horizon_pred(pred_df: pd.DataFrame, horizon: int, col: str) -> pd.DataFrame:
    eligible = pred_df.loc[pred_df["week"] <= horizon, ["UserID", "week", col]].copy()
    if eligible.empty:
        raise ValueError(f"No rows available at horizon {horizon}.")
    return (
        eligible.sort_values(["UserID", "week"])
        .groupby("UserID", as_index=False)
        .tail(1)[["UserID", col]]
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# IPCW AUC
# ---------------------------------------------------------------------------
def ipcw_auc(
    y_train_surv: Any,
    y_test_surv: Any,
    risk_scores: np.ndarray,
    horizon: float,
    tied_tol: float = 1e-8,
) -> float:
    test_event, test_time = check_y_survival(y_test_surv)
    risk_scores = np.asarray(risk_scores, dtype=float)
    if not np.isfinite(risk_scores).all():
        raise ValueError("risk_scores contains non-finite values.")
    cde = CensoringDistributionEstimator()
    cde.fit(y_train_surv)
    ipcw = cde.predict_ipcw(y_test_surv)
    order = np.argsort(-risk_scores)
    st = test_time[order]; se = test_event[order]; si = ipcw[order]
    is_case = (st <= horizon) & se
    is_ctrl  = st > horizon
    n_ctrl   = int(is_ctrl.sum())
    w_total  = float((is_case * si).sum())
    if n_ctrl <= 0 or w_total <= 0:
        raise ValueError(f"Insufficient support for IPCW AUC at horizon {horizon}.")
    diffs = np.concatenate(([np.inf], risk_scores[order]))
    tied = np.abs(np.diff(diffs)) <= tied_tol
    tp = np.cumsum(is_case * si) / w_total
    fp = np.cumsum(is_ctrl) / n_ctrl
    tied_idx = np.flatnonzero(tied) - 1
    tp = np.r_[0.0, np.delete(tp, tied_idx)]
    fp = np.r_[0.0, np.delete(fp, tied_idx)]
    return float(np.trapezoid(tp, fp))


# ---------------------------------------------------------------------------
# Calibration helpers
# ---------------------------------------------------------------------------
def calibration_bins_fn(
    pred_risk: np.ndarray,
    observed: np.ndarray,
    n_bins: int,
    horizon: int,
) -> pd.DataFrame:
    bins = np.quantile(pred_risk, np.linspace(0, 1, n_bins + 1))
    bins[0] -= 1e-9; bins[-1] += 1e-9
    labels = np.digitize(pred_risk, bins) - 1
    rows = []
    for b in range(n_bins):
        mask = labels == b
        if mask.sum() == 0:
            continue
        rows.append({
            "horizon_week": int(horizon),
            "bin_index": int(b),
            "n": int(mask.sum()),
            "mean_pred_risk": float(pred_risk[mask].mean()),
            "observed_rate": float(observed[mask].mean()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Stratified C-index helper
# ---------------------------------------------------------------------------
def stratified_cindex(
    pred_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    horizon: int,
    strat_col: str,
    strat_label: str,
) -> list[dict[str, Any]]:
    from lifelines.utils import concordance_index as ci_fn
    pred_h = get_horizon_pred(pred_df, horizon, "pred_risk")
    merged = truth_df.merge(pred_h, on="UserID", how="inner")
    rows = []
    for val, grp in merged.groupby(strat_col):
        if grp["event"].nunique() < 2 or len(grp) < 10:
            continue
        try:
            c = float(ci_fn(grp["duration"], -grp["pred_risk"], grp["event"]))
        except Exception:
            c = float("nan")
        rows.append({
            "horizon_week": int(horizon),
            "strat_type": strat_label,
            "strat_value": str(val),
            "n_users": int(len(grp)),
            "n_events": int(grp["event"].sum()),
            "c_index": c,
        })
    return rows


# ---------------------------------------------------------------------------
# Main training and evaluation pipeline
# ---------------------------------------------------------------------------
def tune_fit_evaluate(
    ctx: PipelineContext,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_weights_train: np.ndarray | None = None,
) -> None:
    log_block("3", "Tune, fit, and evaluate CatBoost weekly DTH (fault-weighted)")

    feature_cols = CATEGORICAL_FEATURES + ctx.numeric_features
    cat_feature_indices = [feature_cols.index(f) for f in CATEGORICAL_FEATURES]
    target_col = "event_at_week"

    y_train = train_df[target_col].astype(int).to_numpy()

    if not np.array_equal(np.unique(y_train), [0, 1]):
        raise ValueError(f"event_at_week must be binary {{0,1}}; found {np.unique(y_train)}")

    # ── Grouped validation split ─────────────────────────────────────────────
    groups = train_df["UserID"].astype(str).to_numpy()
    if len(np.unique(groups)) < 2:
        raise ValueError("Train panel must contain at least 2 users for group-split.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_TEST_SIZE, random_state=ctx.seed)
    sub_idx, val_idx = next(splitter.split(train_df, y_train, groups=groups))

    n_features = len(feature_cols)
    search_cap = _safe_catboost_row_budget(len(sub_idx), n_features, CATBOOST_SEARCH_ROW_CAP)
    final_cap  = _safe_catboost_row_budget(train_df.shape[0], n_features, CATBOOST_FINAL_ROW_CAP)

    subtrain_df_for_sampling = train_df.iloc[sub_idx].reset_index(drop=True)
    full_df_for_sampling     = train_df.reset_index(drop=True)

    y_sub_all  = y_train[sub_idx]
    search_idx = _sample_catboost_rows(subtrain_df_for_sampling, y_sub_all, search_cap, ctx.seed)
    final_idx  = _sample_catboost_rows(full_df_for_sampling, y_train, final_cap, ctx.seed + 1)

    # Sanitize frames
    log_progress("3", "Sanitising CatBoost feature frames")
    cat_subtrain_full = sanitize_catboost_frame(
        train_df.iloc[sub_idx].reset_index(drop=True)[feature_cols],
        CATEGORICAL_FEATURES, ctx.numeric_features, "catboost subtrain frame",
    )
    cat_subtrain = cat_subtrain_full.iloc[search_idx].reset_index(drop=True)
    cat_val = sanitize_catboost_frame(
        train_df.iloc[val_idx].reset_index(drop=True)[feature_cols],
        CATEGORICAL_FEATURES, ctx.numeric_features, "catboost validation frame",
    )
    cat_train_full = sanitize_catboost_frame(
        train_df[feature_cols],
        CATEGORICAL_FEATURES, ctx.numeric_features, "catboost train frame",
    )
    cat_train = cat_train_full.iloc[final_idx].reset_index(drop=True)
    cat_test = sanitize_catboost_frame(
        test_df[feature_cols],
        CATEGORICAL_FEATURES, ctx.numeric_features, "catboost test frame",
    )

    y_sub       = y_sub_all[search_idx].astype(np.int32)
    y_val       = y_train[val_idx].astype(np.int32)
    y_full_arr  = y_train[final_idx].astype(np.int32)

    w_sub  = sample_weights_train[sub_idx][search_idx] if sample_weights_train is not None else None
    w_full = sample_weights_train[final_idx]           if sample_weights_train is not None else None

    log_progress("3", f"search_rows={cat_subtrain.shape[0]:,}  val_rows={cat_val.shape[0]:,}  final_rows={cat_train.shape[0]:,}")
    if w_sub is not None:
        log_progress("3", f"sample weights — subtrain: mean={w_sub.mean():.4f}  final: mean={w_full.mean():.4f}")

    # ── Hyperparameter tuning ────────────────────────────────────────────────
    log_progress("3", f"Tuning {len(CATBOOST_CANDIDATE_GRID)} candidates")
    candidate_rows: list[dict[str, Any]] = []
    best_candidate: dict[str, Any] | None = None

    for cid, params in enumerate(CATBOOST_CANDIDATE_GRID, start=1):
        model = CatBoostClassifier(
            loss_function="Logloss",
            eval_metric="Logloss",
            random_seed=ctx.seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=ctx.cpu_cores,
            **params,
        )
        model.fit(
            cat_subtrain,
            y_sub,
            cat_features=cat_feature_indices,
            sample_weight=w_sub,
            eval_set=(cat_val, y_val),
            use_best_model=False,
        )
        val_pred = np.clip(
            np.asarray(model.predict_proba(cat_val)[:, 1], dtype=float),
            EPSILON, 1.0 - EPSILON,
        )
        if not np.isfinite(val_pred).all():
            raise ValueError(f"Candidate {cid} produced non-finite validation probabilities.")
        val_ll  = float(log_loss(y_val, val_pred, labels=[0, 1]))
        val_bs  = float(brier_score_loss(y_val, val_pred))
        val_auc = float(roc_auc_score(y_val, val_pred)) if np.unique(y_val).shape[0] >= 2 else float("nan")

        candidate_rows.append({
            "candidate_id":   int(cid),
            "depth":          int(params["depth"]),
            "learning_rate":  float(params["learning_rate"]),
            "iterations":     int(params["iterations"]),
            "l2_leaf_reg":    float(params["l2_leaf_reg"]),
            "fit_rows":       int(cat_subtrain.shape[0]),
            "fit_features":   int(cat_subtrain.shape[1]),
            "val_log_loss":   val_ll,
            "val_brier":      val_bs,
            "val_roc_auc":    val_auc,
            "fit_status":     "ok",
        })
        if best_candidate is None or val_ll < float(best_candidate["val_log_loss"]):
            best_candidate = {
                "candidate_id": int(cid),
                "params": {
                    "depth":         int(params["depth"]),
                    "learning_rate": float(params["learning_rate"]),
                    "iterations":    int(params["iterations"]),
                    "l2_leaf_reg":   float(params["l2_leaf_reg"]),
                },
                "val_log_loss": val_ll,
            }
        del model
        gc.collect()

    if best_candidate is None:
        raise RuntimeError(f"{STAGE_ID}: all CatBoost candidates failed during tuning.")

    bp = best_candidate["params"]
    log_progress("3", (
        f"Best: cid={best_candidate['candidate_id']}"
        f"  depth={bp['depth']}  lr={bp['learning_rate']}  iter={bp['iterations']}"
        f"  val_log_loss={best_candidate['val_log_loss']:.5f}"
    ))

    tuning_df = (
        pd.DataFrame(candidate_rows)
        .sort_values(["val_log_loss", "candidate_id"], ascending=[True, True], kind="mergesort")
        .reset_index(drop=True)
    )
    materialize_table(ctx.con, tuning_df, "ev_d08b_tuning_results")

    # ── Final fit ────────────────────────────────────────────────────────────
    log_progress("3", "Fitting best model on full training set")
    final_model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=ctx.seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=ctx.cpu_cores,
        **best_candidate["params"],
    )
    final_model.fit(
        cat_train,
        y_full_arr,
        cat_features=cat_feature_indices,
        sample_weight=w_full,
    )

    # ── Row-level predictions ─────────────────────────────────────────────────
    log_progress("3", "Generating predictions on test data")
    pred_hazard = np.clip(
        np.asarray(final_model.predict_proba(cat_test)[:, 1], dtype=float),
        EPSILON, 1.0 - EPSILON,
    )
    if not np.isfinite(pred_hazard).all():
        raise ValueError(f"{STAGE_ID}: model produced non-finite predictions.")

    pred_df = test_df[["UserID", "week"]].copy()
    pred_df["pred_hazard"] = pred_hazard
    pred_df = pred_df.sort_values(["UserID", "week"]).reset_index(drop=True)
    pred_df["pred_survival"] = pred_df.groupby("UserID")["pred_hazard"].transform(
        lambda s: (1.0 - s).cumprod()
    )
    pred_df["pred_risk"] = 1.0 - pred_df["pred_survival"]

    if not np.isfinite(pred_df[["pred_hazard", "pred_survival", "pred_risk"]].to_numpy()).all():
        raise ValueError(f"{STAGE_ID}: prediction surface contains non-finite values.")

    materialize_table(ctx.con, pred_df, "ev_d08b_test_predictions")

    # ── Survival truth ───────────────────────────────────────────────────────
    truth_train = build_user_truth(train_df, "train_panel")
    truth_test  = build_user_truth(test_df,  "test_panel")
    durations_test = truth_test["duration"].astype(int).to_numpy()
    events_test    = truth_test["event"].astype(bool).to_numpy()

    # ── Survival surface for EvalSurv ────────────────────────────────────────
    log_progress("3", "Assembling survival surface matrix")
    max_week = int(pred_df["week"].max())
    surv_pivot = (
        pred_df[["UserID", "week", "pred_survival"]]
        .pivot_table(index="UserID", columns="week", values="pred_survival", aggfunc="first")
        .sort_index()
    )
    all_weeks = list(range(1, max_week + 1))
    surv_pivot = surv_pivot.reindex(columns=all_weeks)
    surv_pivot = surv_pivot.ffill(axis=1).bfill(axis=1).fillna(1.0)
    surv_matrix = surv_pivot.to_numpy(dtype=np.float64).T  # shape (n_times, n_users)
    surv_matrix = np.clip(surv_matrix, EPSILON, 1.0)
    times_vec = np.array(all_weeks, dtype=np.float64)

    # ── EvalSurv C-index ─────────────────────────────────────────────────────
    user_order = surv_pivot.index.tolist()
    truth_aligned = truth_test.set_index("UserID").reindex(user_order).reset_index()
    durations_aligned = truth_aligned["duration"].astype(float).to_numpy()
    events_aligned    = truth_aligned["event"].astype(float).to_numpy()

    eval_surv = EvalSurv(
        pd.DataFrame(surv_matrix, index=times_vec, columns=user_order),
        durations_aligned,
        events_aligned,
        censor_surv="km",
    )
    c_index = float(eval_surv.concordance_td())

    # ── IBS + Brier@horizons (sksurv) ────────────────────────────────────────
    log_progress("3", "Computing IBS and Brier@horizons")
    y_train_surv = Surv.from_arrays(
        event=truth_train["event"].astype(bool).to_numpy(),
        time=truth_train["duration"].astype(float).to_numpy(),
    )
    y_test_surv = Surv.from_arrays(
        event=events_test,
        time=durations_test.astype(float),
    )

    # Cap at max benchmark horizon (consistent with D02A/D07A/D08A approach)
    max_brier_week = int(np.max(durations_test)) - 1
    brier_grid = np.arange(1, min(max(ctx.benchmark_horizons), max_brier_week) + 1, dtype=int)
    surv_df_for_ibs = pd.DataFrame(surv_matrix, index=times_vec, columns=user_order)
    surv_mat = (
        surv_df_for_ibs
        .reindex(brier_grid)
        .ffill()
        .fillna(1.0)
        .loc[brier_grid, user_order]
        .to_numpy(dtype=np.float64)
        .T  # shape (n_users, n_times)
    )

    brier_times, brier_scores = sksurv_brier_score(
        y_train_surv, y_test_surv, surv_mat, brier_grid.astype(float)
    )
    if len(brier_times) < 2:
        ibs = float(brier_scores[0])
    else:
        ibs = float(
            np.trapezoid(brier_scores.astype(float), brier_times.astype(float))
            / (float(brier_times[-1]) - float(brier_times[0]))
        )

    log_progress("3", f"C-index={c_index:.4f}  IBS={ibs:.4f}")

    # Brier at specific horizons
    brier_rows = []
    for h in ctx.benchmark_horizons:
        h_idx = np.array([int(h)])
        if h_idx[0] > max_brier_week or h_idx[0] < 1:
            continue
        surv_at_h = (
            surv_df_for_ibs
            .reindex(h_idx)
            .ffill()
            .fillna(1.0)
            .loc[h_idx, user_order]
            .to_numpy(dtype=np.float64)
            .T
        )
        _, bs_h = sksurv_brier_score(y_train_surv, y_test_surv, surv_at_h, h_idx.astype(float))
        brier_rows.append({
            "horizon_week": int(h),
            "brier_score": float(bs_h[0]),
        })

    primary_df = pd.DataFrame([
        {"metric_name": "c_index", "metric_value": c_index, "stage": STAGE_ID},
        {"metric_name": "ibs",     "metric_value": ibs,     "stage": STAGE_ID},
    ])
    materialize_table(ctx.con, primary_df, "ev_d08b_primary_metrics")
    materialize_table(ctx.con, pd.DataFrame(brier_rows), "ev_d08b_brier_by_horizon")

    # ── Secondary metrics per horizon ────────────────────────────────────────
    log_progress("3", "Computing per-horizon secondary metrics")
    secondary_rows: list[dict[str, Any]] = []
    support_rows:   list[dict[str, Any]] = []
    for h in ctx.benchmark_horizons:
        pred_h_df = get_horizon_pred(pred_df, h, "pred_risk")
        merged = truth_test.merge(pred_h_df, on="UserID", how="inner")
        at_risk   = int((merged["duration"] >= h).sum())
        n_events_h = int(((merged["duration"] <= h) & merged["event"].astype(bool)).sum())
        support_rows.append({
            "horizon_week": int(h),
            "n_users":   int(len(merged)),
            "n_at_risk": at_risk,
            "n_events":  n_events_h,
        })
        observed_h = ((merged["duration"] <= h) & merged["event"].astype(bool)).astype(int).to_numpy()
        risk_h = merged["pred_risk"].to_numpy()
        if observed_h.sum() < 2 or (1 - observed_h).sum() < 2:
            secondary_rows.extend([
                {"horizon_week": int(h), "metric": "risk_auc",    "value": float("nan"), "stage": STAGE_ID},
                {"horizon_week": int(h), "metric": "td_auc_ipcw", "value": float("nan"), "stage": STAGE_ID},
            ])
            continue
        try:
            risk_auc = float(roc_auc_score(observed_h, risk_h))
        except Exception:
            risk_auc = float("nan")
        try:
            td_auc = ipcw_auc(y_train_surv, y_test_surv, risk_h, float(h))
        except Exception:
            td_auc = float("nan")
        secondary_rows.extend([
            {"horizon_week": int(h), "metric": "risk_auc",    "value": risk_auc, "stage": STAGE_ID},
            {"horizon_week": int(h), "metric": "td_auc_ipcw", "value": td_auc,   "stage": STAGE_ID},
        ])

    materialize_table(ctx.con, pd.DataFrame(support_rows),   "ev_d08b_support_by_horizon")
    materialize_table(ctx.con, pd.DataFrame(secondary_rows), "ev_d08b_secondary_metrics")

    # ── Calibration ──────────────────────────────────────────────────────────
    cal_bins_frames: list[pd.DataFrame] = []
    cal_summary_rows: list[dict[str, Any]] = []
    for h in ctx.benchmark_horizons:
        pred_h_df = get_horizon_pred(pred_df, h, "pred_risk")
        merged = truth_test.merge(pred_h_df, on="UserID", how="inner")
        obs_h  = ((merged["duration"] <= h) & merged["event"].astype(bool)).astype(int).to_numpy()
        risk_h = merged["pred_risk"].to_numpy()
        bins_df = calibration_bins_fn(risk_h, obs_h, ctx.calibration_bins, h)
        if not bins_df.empty:
            cal_bins_frames.append(bins_df)
            ece = float(np.abs(bins_df["mean_pred_risk"] - bins_df["observed_rate"]).mean())
            cal_summary_rows.append({"horizon_week": int(h), "ece": ece, "n_bins": int(len(bins_df))})

    materialize_table(
        ctx.con,
        pd.concat(cal_bins_frames, ignore_index=True) if cal_bins_frames else pd.DataFrame(),
        "ev_d08b_calibration_bins",
    )
    materialize_table(ctx.con, pd.DataFrame(cal_summary_rows), "ev_d08b_calibration_summary")

    # ── Stratified C-index ───────────────────────────────────────────────────
    log_progress("3", "Computing EV-specific stratified C-index")
    strat_rows: list[dict[str, Any]] = []
    for h in ctx.benchmark_horizons:
        if "location_group" in test_df.columns:
            loc_col_src = test_df[["UserID", "location_group"]].drop_duplicates("UserID")
            truth_with_loc = truth_test.merge(loc_col_src, on="UserID", how="left")
            strat_rows.extend(stratified_cindex(pred_df, truth_with_loc, h, "location_group", "location_group"))
        if "tou_peak_fraction" in test_df.columns:
            tou_src = test_df[["UserID", "tou_peak_fraction"]].drop_duplicates("UserID").copy()
            try:
                tou_src["tou_tier"] = pd.qcut(
                    tou_src["tou_peak_fraction"], q=3,
                    labels=["low", "mid", "high"], duplicates="drop"
                ).astype(str)
            except ValueError:
                tou_src["tou_tier"] = pd.cut(
                    tou_src["tou_peak_fraction"],
                    bins=3, labels=["low", "mid", "high"]
                ).astype(str)
            truth_with_tou = truth_test.merge(tou_src[["UserID", "tou_tier"]], on="UserID", how="left")
            strat_rows.extend(stratified_cindex(pred_df, truth_with_tou, h, "tou_tier", "tou_peak_fraction_tier"))
    materialize_table(ctx.con, pd.DataFrame(strat_rows) if strat_rows else pd.DataFrame(), "ev_d08b_stratified_metrics")
    log_progress("3", f"Stratified metrics: {len(strat_rows)} rows")

    # ── Val-set linear predictors ────────────────────────────────────────────
    log_progress("3", "Generating val-set predictions (lp_d08b)")
    val_panel = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p "
        f"JOIN ev_val_ids v ON p.UserID = v.UserID"
    ).fetchdf().sort_values(["UserID", "week"]).reset_index(drop=True)
    cat_val_inf = sanitize_catboost_frame(
        val_panel[feature_cols], CATEGORICAL_FEATURES, ctx.numeric_features, "catboost val frame"
    )
    pred_haz_val = np.asarray(final_model.predict_proba(cat_val_inf)[:, 1], dtype=float)
    val_panel["pred_hazard"] = pred_haz_val
    val_pred_df = (
        val_panel.sort_values(["UserID", "week"])
        .groupby("UserID", as_index=False)
        .tail(1)[["UserID", "pred_hazard"]]
        .rename(columns={"pred_hazard": "lp_d08b"})
    )
    val_pred_path = ctx.models_dir / f"d08b_val_pred{_SPLIT}.parquet"
    val_pred_df.to_parquet(val_pred_path, index=False)
    print_artifact(f"d08b_val_pred{_SPLIT}", str(val_pred_path))

    # ── Artefact persistence ─────────────────────────────────────────────────
    log_progress("3", "Saving CatBoost model")
    model_path = ctx.models_dir / "ev_d08b_model.cbm"
    final_model.save_model(str(model_path))
    print_artifact("model", str(model_path))

    config_payload = {
        "stage":      STAGE_ID,
        "model_id":   MODEL_ID,
        "model_type": "CatBoostClassifier",
        "best_params": best_candidate["params"],
        "best_val_log_loss": float(best_candidate["val_log_loss"]),
        "c_index":    c_index,
        "ibs":        ibs,
        "search_rows": int(cat_subtrain.shape[0]),
        "final_rows":  int(cat_train.shape[0]),
        "n_features":  int(cat_subtrain.shape[1]),
        "cat_feature_indices": cat_feature_indices,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": ctx.numeric_features,
        "sample_weighted": True,
        "fault_weight_column": FAULT_WEIGHT_COLUMN,
        "fault_weight_formula": f"{FAULT_WEIGHT_BASE} + {FAULT_WEIGHT_MULTIPLIER} * {FAULT_WEIGHT_COLUMN}",
    }
    config_path = ctx.metadata_dir / "ev_d08b_config.json"
    save_json(config_payload, config_path)
    print_artifact("metadata", str(config_path))

    log_progress("3", f"D08B complete — C-index={c_index:.4f}  IBS={ibs:.4f}")
    log_end("3")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    log_block("0", f"{STAGE_ID} — CatBoost weekly DTH (fault-weighted sensitivity)")

    ctx = initialise_context()
    log_end("1")

    train_df, test_df, fault_weights = load_panel_splits(ctx)

    tune_fit_evaluate(ctx, train_df, test_df, sample_weights_train=fault_weights)

    log_block("FIN", f"{STAGE_ID} finished successfully — exit 0")
    ctx.con.close()


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
