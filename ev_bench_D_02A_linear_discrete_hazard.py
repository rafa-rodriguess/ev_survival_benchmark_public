from __future__ import annotations

"""Stage D02A — Logistic discrete-time hazard model (unweighted).

What this file does
-------------------
- Fits a logistic regression as a discrete-time hazard model on the EV
  person-period panel (Família A — Dynamic Weekly arm).
- Tunes regularisation strength via grouped validation split.
- Evaluates the tuned model: C-index, IBS, Brier@horizons, calibration,
  time-dependent AUC, and EV-specific stratified metrics
  (by location_group, TOU-tier majority, COVID cohort).
- Persists trained model, preprocessor, DuckDB audit tables, OOF linear
  predictors (parquet), and JSON metadata artefacts.

Expected inputs
---------------
- benchmark_shared_config_ev.toml
- benchmark_modeling_contract_ev.toml
- outputs_ev/metadata/ev_d01_modeling_config.json  (written by D01)
- outputs_ev/ev_benchmark.duckdb                   (tables from B + C)

Expected outputs (DuckDB)
-------------------------
  ev_d02a_treatment_audit
  ev_d02a_feature_manifest
  ev_d02a_tuning_results
  ev_d02a_test_predictions
  ev_d02a_primary_metrics
  ev_d02a_brier_by_horizon
  ev_d02a_secondary_metrics
  ev_d02a_support_by_horizon
  ev_d02a_stratified_metrics
  ev_d02a_calibration_summary
  ev_d02a_calibration_bins

Expected file artefacts
-----------------------
  outputs_ev/models/ev_d02a_model.joblib
  outputs_ev/models/ev_d02a_preprocessor.joblib
  outputs_ev/models/d02a_oof.parquet
  outputs_ev/metadata/ev_d02a_config.json

Failure policy
--------------
Missing upstream artefacts, TOML keys, DuckDB tables, or feature columns
raise immediately.  No fallback or silent degradation.
"""

import json
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# sklearn 1.8 deprecated the 'penalty' kwarg in favour of l1_ratio; suppress
# until we require sklearn>=1.10 across the whole benchmark.
warnings.filterwarnings(
    "ignore",
    message="'penalty' was deprecated",
    category=FutureWarning,
    module="sklearn",
)
warnings.filterwarnings(
    "ignore",
    message="Inconsistent values: penalty",
    category=UserWarning,
    module="sklearn",
)

import duckdb
import joblib
import numpy as np
import pandas as pd
from pycox.evaluation import EvalSurv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder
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

STAGE_ID = "D02A"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent

SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"
CONTRACT_FILE = "benchmark_modeling_contract_ev.toml"
D01_METADATA_FILE = "ev_d01_modeling_config.json"

# Input DuckDB tables (full panel, split index tables)
PANEL_TABLE = f"ev_panel_weekly{_SPLIT}"
TRAIN_IDS_TABLE = f"ev_train_ids{_SPLIT}"
TEST_IDS_TABLE = f"ev_test_ids{_SPLIT}"
REQUIRED_UPSTREAM_TABLES = [PANEL_TABLE, TRAIN_IDS_TABLE, TEST_IDS_TABLE]

# Person-period outcome columns required in the panel
REQUIRED_PANEL_COLS = [
    "UserID",
    "week",
    "event_at_week",   # discrete-time hazard target (1 at event week)
    "delta",           # absorbing event indicator
    "event_time_weeks",# survival duration (float weeks)
    "location_group",
]

# D02A uses the `dynamic_arm_features_linear` subset from the TOML
# Categorical features (OneHot encoded)
CATEGORICAL_FEATURES = ["location_group"]
# Numeric features (impute → MaxAbsScale)  — populated from TOML at runtime
# (set in initialise_context)

MODEL_ID = "ev_d02a"
VALIDATION_TEST_SIZE = 0.20

# Tuning grid: L1 and L2 with 4 values each
# l1_ratio=1.0 → L1 (Lasso), l1_ratio=0.0 → L2 (Ridge). saga solver required.
LINEAR_TUNING_GRID: tuple[dict[str, Any], ...] = (
    {"candidate_id": 1, "penalty": "l1", "C": 0.01},
    {"candidate_id": 2, "penalty": "l1", "C": 0.1},
    {"candidate_id": 3, "penalty": "l1", "C": 1.0},
    {"candidate_id": 4, "penalty": "l1", "C": 10.0},
    {"candidate_id": 5, "penalty": "l2", "C": 0.01},
    {"candidate_id": 6, "penalty": "l2", "C": 0.1},
    {"candidate_id": 7, "penalty": "l2", "C": 1.0},
    {"candidate_id": 8, "penalty": "l2", "C": 10.0},
)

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


def print_table(con: duckdb.DuckDBPyConnection, table_name: str, label: str) -> None:
    n = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    preview = con.execute(f"SELECT * FROM {table_name} LIMIT {PREVIEW_ROWS}").fetchdf()
    print(f"\n  [{label}] table={table_name}  rows={n:,}  cols={len(preview.columns)}", flush=True)
    if not preview.empty:
        print(preview.to_string(index=False), flush=True)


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
def load_panel_splits(ctx: PipelineContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_df, test_df) by joining ev_panel_weekly with split-id tables."""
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

    # Ensure sort order required by survival surface construction
    train_df = train_df.sort_values(["UserID", "week"]).reset_index(drop=True)
    test_df = test_df.sort_values(["UserID", "week"]).reset_index(drop=True)

    train_event_rate = float(train_df["event_at_week"].mean())
    test_event_rate = float(test_df["event_at_week"].mean())
    log_progress("2", f"row-level event rate — train={train_event_rate:.4f}  test={test_event_rate:.4f}")

    # Audit table
    audit_df = pd.DataFrame({
        "key": [
            "stage", "train_rows", "train_users", "test_rows", "test_users",
            "train_event_rate_at_row", "test_event_rate_at_row",
            "n_features", "numeric_features", "categorical_features",
        ],
        "value": [
            STAGE_ID,
            str(len(train_df)), str(train_df["UserID"].nunique()),
            str(len(test_df)), str(test_df["UserID"].nunique()),
            f"{train_event_rate:.6f}", f"{test_event_rate:.6f}",
            str(len(ctx.all_features)),
            ", ".join(ctx.numeric_features),
            ", ".join(CATEGORICAL_FEATURES),
        ],
    })
    materialize_table(ctx.con, audit_df, "ev_d02a_treatment_audit")

    feature_manifest_df = pd.DataFrame({
        "feature_name": ctx.all_features,
        "role": ["categorical" if f in CATEGORICAL_FEATURES else "numeric" for f in ctx.all_features],
        "present_in_train": [f in train_df.columns for f in ctx.all_features],
        "present_in_test": [f in test_df.columns for f in ctx.all_features],
    })
    materialize_table(ctx.con, feature_manifest_df, "ev_d02a_feature_manifest")

    log_end("2")
    return train_df, test_df


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def build_preprocessor(ctx: PipelineContext) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", MaxAbsScaler()),
                ]),
                ctx.numeric_features,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
                ]),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
        verbose_feature_names_out=True,
    )


# ---------------------------------------------------------------------------
# Model building / candidate evaluation
# ---------------------------------------------------------------------------
def _build_lr(candidate: dict[str, Any], seed: int) -> LogisticRegression:
    # liblinear: fast sparse L1/L2.  penalty param still works; suppress deprecation warnings.
    return LogisticRegression(
        penalty=str(candidate["penalty"]),
        C=float(candidate["C"]),
        solver="liblinear",
        max_iter=2000,
        random_state=seed,
    )


def _evaluate_candidate(
    candidate: dict[str, Any],
    seed: int,
    X_sub: Any,
    y_sub: np.ndarray,
    X_val: Any,
    y_val: np.ndarray,
) -> dict[str, Any]:
    model = _build_lr(candidate, seed)
    model.fit(X_sub, y_sub)
    pred = np.clip(model.predict_proba(X_val)[:, 1], 1e-8, 1 - 1e-8)
    return {
        "candidate_id": int(candidate["candidate_id"]),
        "penalty": str(candidate["penalty"]),
        "C": float(candidate["C"]),
        "val_log_loss": float(log_loss(y_val, pred, labels=[0, 1])),
        "val_brier": float(brier_score_loss(y_val, pred)),
        "val_roc_auc": float(roc_auc_score(y_val, pred)),
        "val_pr_auc": float(average_precision_score(y_val, pred)),
    }


# ---------------------------------------------------------------------------
# Survival truth helpers
# ---------------------------------------------------------------------------
def build_user_truth(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """One row per user: event and duration (in weeks, integer)."""
    required = ["UserID", "delta", "event_time_weeks"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"{name} missing columns for truth construction: {', '.join(missing)}")
    truth = (
        df.groupby("UserID", as_index=False)
        .agg(
            event=("delta", "max"),
            duration=("event_time_weeks", "first"),
        )
        .sort_values("UserID")
        .reset_index(drop=True)
    )
    truth["duration"] = truth["duration"].apply(lambda t: max(1, int(np.floor(t))))
    truth["event"] = truth["event"].astype(int)
    if truth["duration"].lt(0).any():
        raise ValueError(f"{name}: negative durations found.")
    return truth[["UserID", "event", "duration"]]


def get_horizon_pred(pred_df: pd.DataFrame, horizon: int, col: str) -> pd.DataFrame:
    """Last available prediction at or before `horizon` weeks for each user."""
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
    st = test_time[order]
    se = test_event[order]
    si = ipcw[order]

    is_case = (st <= horizon) & se
    is_ctrl = st > horizon
    n_ctrl = int(is_ctrl.sum())
    w_total = float((is_case * si).sum())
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
def calibration_bins(
    pred_risk: np.ndarray,
    observed: np.ndarray,
    n_bins: int,
    horizon: int,
) -> pd.DataFrame:
    bins = np.quantile(pred_risk, np.linspace(0, 1, n_bins + 1))
    bins[0] -= 1e-9
    bins[-1] += 1e-9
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
# Stratified evaluation helper
# ---------------------------------------------------------------------------
def stratified_cindex(
    pred_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    horizon: int,
    strat_col: str,
    strat_label: str,
) -> list[dict[str, Any]]:
    """C-index by stratum at a given horizon."""
    pred_h = get_horizon_pred(pred_df, horizon, "pred_risk")
    merged = truth_df.merge(pred_h, on="UserID", how="inner")
    rows = []
    for val, grp in merged.groupby(strat_col):
        if grp["event"].nunique() < 2 or len(grp) < 10:
            continue
        try:
            y_s = Surv.from_arrays(
                event=grp["event"].astype(bool).to_numpy(),
                time=grp["duration"].astype(float).to_numpy(),
            )
            risk = grp["pred_risk"].to_numpy()
            # concordance index: fraction of concordant pairs
            from lifelines.utils import concordance_index as ci_fn
            c = float(ci_fn(grp["duration"], -risk, grp["event"]))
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
    sample_weight: np.ndarray | None = None,
) -> None:
    log_block("3", "Tune, fit, and evaluate linear discrete-time hazard")

    # ── Features and targets ────────────────────────────────────────────────
    feature_cols = ctx.numeric_features + CATEGORICAL_FEATURES
    target_col = "event_at_week"

    X_train_raw = train_df[feature_cols].copy()
    y_train = train_df[target_col].astype(int).to_numpy()
    X_test_raw = test_df[feature_cols].copy()
    y_test = test_df[target_col].astype(int).to_numpy()

    unique_train = np.unique(y_train)
    if not np.array_equal(unique_train, [0, 1]):
        raise ValueError(f"event_at_week must be binary {{0,1}}; found {unique_train}")

    # ── Preprocessing ────────────────────────────────────────────────────────
    log_progress("3", "Fitting preprocessor on train data")
    preprocessor = build_preprocessor(ctx)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    feature_names_out = preprocessor.get_feature_names_out().tolist()
    log_progress("3", f"Preprocessed: {X_train.shape[1]} output features")

    # ── Grouped validation split ─────────────────────────────────────────────
    groups = train_df["UserID"].astype(str).to_numpy()
    if len(np.unique(groups)) < 2:
        raise ValueError("Train panel must contain at least 2 users for group-split.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_TEST_SIZE, random_state=ctx.seed)
    sub_idx, val_idx = next(splitter.split(X_train, y_train, groups=groups))

    X_sub, X_val = X_train[sub_idx], X_train[val_idx]
    y_sub, y_val = y_train[sub_idx], y_train[val_idx]
    w_sub = sample_weight[sub_idx] if sample_weight is not None else None

    log_progress("3", f"Subtrain rows={X_sub.shape[0]}  validation rows={X_val.shape[0]}")

    # ── Hyperparameter tuning ────────────────────────────────────────────────
    log_progress("3", f"Tuning {len(LINEAR_TUNING_GRID)} candidates (joblib n_jobs={ctx.cpu_cores})")
    results = joblib.Parallel(n_jobs=ctx.cpu_cores, prefer="threads")(
        joblib.delayed(_evaluate_candidate)(c, ctx.seed, X_sub, y_sub, X_val, y_val)
        for c in LINEAR_TUNING_GRID
    )
    tuning_df = (
        pd.DataFrame(results)
        .sort_values(["val_log_loss", "val_brier", "candidate_id"])
        .reset_index(drop=True)
    )
    best = tuning_df.iloc[0].to_dict()
    log_progress("3", f"Best candidate: id={int(best['candidate_id'])} penalty={best['penalty']} C={best['C']:.2f}  val_log_loss={best['val_log_loss']:.5f}")
    materialize_table(ctx.con, tuning_df, "ev_d02a_tuning_results")

    # ── Final fit ────────────────────────────────────────────────────────────
    log_progress("3", "Fitting best model on full train data")
    final_model = _build_lr(best, ctx.seed)
    if sample_weight is not None:
        final_model.fit(X_train, y_train, sample_weight=sample_weight)
    else:
        final_model.fit(X_train, y_train)

    # ── Row-level predictions ─────────────────────────────────────────────────
    log_progress("3", "Generating row-level hazard predictions on test data")
    pred_hazard = np.clip(final_model.predict_proba(X_test)[:, 1], 1e-8, 1 - 1e-8)

    pred_df = test_df[["UserID", "week"]].copy()
    pred_df["pred_hazard"] = pred_hazard
    pred_df = pred_df.sort_values(["UserID", "week"]).reset_index(drop=True)
    pred_df["pred_survival"] = pred_df.groupby("UserID")["pred_hazard"].transform(
        lambda s: (1.0 - s).cumprod()
    )
    pred_df["pred_risk"] = 1.0 - pred_df["pred_survival"]

    if not np.isfinite(pred_df[["pred_hazard", "pred_survival", "pred_risk"]].to_numpy()).all():
        raise ValueError("Model produced non-finite predictions.")

    materialize_table(ctx.con, pred_df, "ev_d02a_test_predictions")

    # ── Survival truth ───────────────────────────────────────────────────────
    truth_train = build_user_truth(train_df, "train_panel")
    truth_test = build_user_truth(test_df, "test_panel")
    durations_test = truth_test["duration"].astype(int).to_numpy()
    events_test = truth_test["event"].astype(int).to_numpy()

    y_train_surv = Surv.from_arrays(
        event=truth_train["event"].astype(bool).to_numpy(),
        time=truth_train["duration"].astype(float).to_numpy(),
    )
    y_test_surv = Surv.from_arrays(
        event=truth_test["event"].astype(bool).to_numpy(),
        time=truth_test["duration"].astype(float).to_numpy(),
    )

    # ── Survival surface for pycox EvalSurv ─────────────────────────────────
    log_progress("3", "Assembling survival surface matrix")
    surv_wide = (
        pred_df[["UserID", "week", "pred_survival"]]
        .pivot(index="week", columns="UserID", values="pred_survival")
        .sort_index()
    )
    max_week = max(int(pred_df["week"].max()), max(ctx.benchmark_horizons))
    full_idx = pd.Index(np.arange(0, max_week + 1, dtype=int), name="week")
    surv_wide = surv_wide.reindex(full_idx).ffill().fillna(1.0)
    ordered_users = truth_test["UserID"].tolist()
    surv_wide = surv_wide.reindex(columns=ordered_users)
    if surv_wide.isna().any().any():
        raise ValueError("Survival surface contains NaN after alignment.")

    eval_surv = EvalSurv(
        surv=surv_wide,
        durations=durations_test,
        events=events_test,
        censor_surv="km",
    )

    # ── IBS ─────────────────────────────────────────────────────────────────
    log_progress("3", "Computing IBS and Brier@horizons")
    max_brier_week = int(np.max(durations_test)) - 1
    if max_brier_week < 1:
        raise ValueError("Insufficient follow-up for Brier score computation.")
    brier_grid = np.arange(1, min(max(ctx.benchmark_horizons), max_brier_week) + 1, dtype=int)
    surv_mat = surv_wide.loc[brier_grid, ordered_users].to_numpy(dtype=float).T

    brier_times, brier_scores = sksurv_brier_score(
        y_train_surv, y_test_surv, surv_mat, brier_grid.astype(float)
    )
    if len(brier_times) < 2:
        ibs = float(brier_scores[0])
        ibs_note = "single_admissible_time"
    else:
        ibs = float(
            np.trapezoid(brier_scores.astype(float), brier_times.astype(float))
            / (float(brier_times[-1]) - float(brier_times[0]))
        )
        ibs_note = "integrated_brier_score"

    c_index = float(eval_surv.concordance_td())
    log_progress("3", f"C-index={c_index:.4f}  IBS={ibs:.4f}")

    primary_df = pd.DataFrame([
        {"metric_name": "c_index", "metric_value": c_index, "notes": "pycox_concordance_td"},
        {"metric_name": "ibs", "metric_value": ibs, "notes": ibs_note},
    ])
    materialize_table(ctx.con, primary_df, "ev_d02a_primary_metrics")

    brier_horizon_df = (
        pd.DataFrame({
            "horizon_week": brier_times.astype(int),
            "brier_score": brier_scores.astype(float),
        })
        .loc[lambda df: df["horizon_week"].isin(ctx.benchmark_horizons)]
        .reset_index(drop=True)
    )
    materialize_table(ctx.con, brier_horizon_df, "ev_d02a_brier_by_horizon")

    # ── Per-horizon secondary metrics ───────────────────────────────────────
    log_progress("3", "Computing per-horizon secondary metrics")
    support_rows, auc_rows, cal_bin_rows = [], [], []
    max_ipcw_time = float(truth_train.loc[truth_train["event"] == 0, "duration"].max())

    for h in ctx.benchmark_horizons:
        pred_surv_h = get_horizon_pred(pred_df, h, "pred_survival").rename(columns={"pred_survival": "pred_surv_h"})
        pred_risk_h = get_horizon_pred(pred_df, h, "pred_risk").rename(columns={"pred_risk": "pred_risk_h"})
        ev_df = truth_test.merge(pred_surv_h, on="UserID").merge(pred_risk_h, on="UserID")
        ev_df["evaluable"] = (
            ((ev_df["event"] == 1) & (ev_df["duration"] <= h))
            | (ev_df["duration"] >= h)
        ).astype(int)
        ev_df = ev_df.loc[ev_df["evaluable"] == 1].copy()
        if ev_df.empty:
            raise ValueError(f"No evaluable users at horizon {h}.")
        ev_df["obs_event_h"] = ((ev_df["event"] == 1) & (ev_df["duration"] <= h)).astype(int)

        support_rows.append({
            "horizon_week": int(h),
            "n_evaluable": int(len(ev_df)),
            "n_events": int(ev_df["obs_event_h"].sum()),
            "event_rate": float(ev_df["obs_event_h"].mean()),
        })

        obs_nuniq = int(ev_df["obs_event_h"].nunique())
        if obs_nuniq >= 2:
            roc = float(roc_auc_score(ev_df["obs_event_h"], ev_df["pred_risk_h"]))
        else:
            roc = float("nan")
        auc_rows.append({"horizon_week": int(h), "metric_name": "risk_auc", "metric_value": roc})

        # TD-AUC (IPCW)
        supported = truth_test.merge(pred_risk_h, on="UserID")
        supported = supported.loc[
            (supported["duration"] < max_ipcw_time) & supported["pred_risk_h"].notna()
        ].copy()
        if supported.empty or supported["event"].nunique() < 2:
            td_auc = float("nan")
        else:
            y_t = Surv.from_arrays(
                event=supported["event"].astype(bool).to_numpy(),
                time=supported["duration"].astype(float).to_numpy(),
            )
            try:
                td_auc = ipcw_auc(y_train_surv, y_t, supported["pred_risk_h"].to_numpy(), float(h))
            except Exception:
                td_auc = float("nan")
        auc_rows.append({"horizon_week": int(h), "metric_name": "td_auc_ipcw", "metric_value": td_auc})

        # Calibration bins
        cal_bin_rows.extend(
            calibration_bins(
                ev_df["pred_risk_h"].to_numpy(),
                ev_df["obs_event_h"].to_numpy(),
                ctx.calibration_bins,
                h,
            ).to_dict("records")
        )

    support_df = pd.DataFrame(support_rows)
    secondary_df = pd.DataFrame(auc_rows)
    cal_bins_df = pd.DataFrame(cal_bin_rows)

    materialize_table(ctx.con, support_df, "ev_d02a_support_by_horizon")
    materialize_table(ctx.con, secondary_df, "ev_d02a_secondary_metrics")
    materialize_table(ctx.con, cal_bins_df, "ev_d02a_calibration_bins")

    # Calibration summary: mean absolute calibration error per horizon
    cal_summary = (
        cal_bins_df.assign(abs_err=lambda df: (df["mean_pred_risk"] - df["observed_rate"]).abs())
        .groupby("horizon_week", as_index=False)
        .agg(mean_ace=("abs_err", "mean"), n_bins=("bin_index", "count"))
    )
    materialize_table(ctx.con, cal_summary, "ev_d02a_calibration_summary")

    # ── EV-specific stratified metrics ──────────────────────────────────────
    log_progress("3", "Computing EV-specific stratified C-index")

    # Merge static columns into truth_test for stratification
    strat_cols_needed = ["location_group"]
    static_join = test_df[["UserID"] + strat_cols_needed].drop_duplicates("UserID")
    truth_strat = truth_test.merge(static_join, on="UserID", how="left")

    # TOU majority tier: derive from pred_df — use tou_peak_fraction if available
    if "tou_peak_fraction" in test_df.columns and "tou_super_peak_fraction" in test_df.columns:
        tou_df = (
            test_df.groupby("UserID")[["tou_peak_fraction", "tou_super_peak_fraction"]]
            .mean()
            .reset_index()
        )
        tou_df["tou_majority_tier"] = tou_df.apply(
            lambda r: "super_peak" if r["tou_super_peak_fraction"] >= 0.3
            else ("peak" if r["tou_peak_fraction"] >= 0.3 else "off_peak"),
            axis=1,
        )
        truth_strat = truth_strat.merge(tou_df[["UserID", "tou_majority_tier"]], on="UserID", how="left")
        strat_cols_needed.append("tou_majority_tier")

    strat_rows: list[dict[str, Any]] = []
    for strat_col in strat_cols_needed:
        if strat_col not in truth_strat.columns:
            continue
        for h in ctx.benchmark_horizons:
            strat_rows.extend(stratified_cindex(pred_df, truth_strat, h, strat_col, strat_col))

    if strat_rows:
        materialize_table(ctx.con, pd.DataFrame(strat_rows), "ev_d02a_stratified_metrics")
        log_progress("3", f"Stratified metrics: {len(strat_rows)} rows across {len(strat_cols_needed)} strata")

    # ── Val-set linear predictors ────────────────────────────────────────────
    log_progress("3", "Generating val-set predictions (lp_d02a)")
    val_panel = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p "
        f"JOIN ev_val_ids v ON p.UserID = v.UserID"
    ).fetchdf().sort_values(["UserID", "week"]).reset_index(drop=True)
    X_val_raw = val_panel[feature_cols].copy()
    X_val = preprocessor.transform(X_val_raw)
    pred_haz_val = np.clip(final_model.predict_proba(X_val)[:, 1], 1e-8, 1 - 1e-8)
    val_panel["pred_hazard"] = pred_haz_val
    val_pred_df = (
        val_panel.sort_values(["UserID", "week"])
        .groupby("UserID", as_index=False)
        .tail(1)[["UserID", "pred_hazard"]]
        .rename(columns={"pred_hazard": "lp_d02a"})
    )
    val_pred_path = ctx.models_dir / f"d02a_val_pred{_SPLIT}.parquet"
    val_pred_df.to_parquet(val_pred_path, index=False)
    print_artifact(f"d02a_val_pred{_SPLIT}", str(val_pred_path))

    # ── Save model artefacts ─────────────────────────────────────────────────
    log_progress("3", "Saving model and preprocessor")
    model_path = ctx.models_dir / f"{MODEL_ID}_model.joblib"
    preproc_path = ctx.models_dir / f"{MODEL_ID}_preprocessor.joblib"
    joblib.dump(final_model, model_path)
    joblib.dump(preprocessor, preproc_path)
    print_artifact("model", str(model_path))
    print_artifact("preprocessor", str(preproc_path))

    # ── Metadata JSON ────────────────────────────────────────────────────────
    meta = {
        "stage": STAGE_ID,
        "script": SCRIPT_NAME,
        "run_timestamp": _ts(),
        "seed": ctx.seed,
        "model_family": "logistic_discrete_time_hazard_unweighted",
        "best_candidate": {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in best.items()},
        "numeric_features": ctx.numeric_features,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_features": ctx.all_features,
        "feature_names_out_n": len(feature_names_out),
        "train_rows": int(len(train_df)),
        "train_users": int(train_df["UserID"].nunique()),
        "test_rows": int(len(test_df)),
        "test_users": int(test_df["UserID"].nunique()),
        "c_index": float(c_index),
        "ibs": float(ibs),
        "benchmark_horizons": ctx.benchmark_horizons,
        "model_path": str(model_path),
        "preprocessor_path": str(preproc_path),
    }
    meta_path = ctx.metadata_dir / "ev_d02a_config.json"
    save_json(meta, meta_path)
    print_artifact("metadata", str(meta_path))

    log_progress("3", f"D02A complete — C-index={c_index:.4f}  IBS={ibs:.4f}")
    log_end("3")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    log_block("0", f"{STAGE_ID} — Logistic discrete-time hazard (unweighted)")
    ctx = initialise_context()
    train_df, test_df = load_panel_splits(ctx)
    tune_fit_evaluate(ctx, train_df, test_df, sample_weight=None)
    ctx.con.close()
    log_block("FIN", f"{STAGE_ID} finished successfully — exit 0")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
