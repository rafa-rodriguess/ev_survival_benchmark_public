from __future__ import annotations

"""Stage D09 — Random Survival Forest (Família B — Tree).

Comparable-window enrollment-level features (first 4 weeks).
sksurv.ensemble.RandomSurvivalForest with grouped CV tuning.

OOF column  : lp_d09  (1 - S(52) risk score)
Artefacts   : ev_d09_model.joblib, ev_d09_preprocessor.joblib,
              d09_oof.parquet, ev_d09_config.json
"""

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from pycox.evaluation import EvalSurv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import brier_score as sksurv_brier_score
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv, check_y_survival
from ev_exec_log import log_exec

if sys.version_info >= (3, 11):
    import tomllib as toml_reader
else:
    import tomli as toml_reader

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
import os as _os
_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")

STAGE_ID = "D09"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent

SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"
CONTRACT_FILE = "benchmark_modeling_contract_ev.toml"

TRAIN_TABLE = f"ev_enrollment_static_train{_SPLIT}"
TEST_TABLE = f"ev_enrollment_static_test{_SPLIT}"
REQUIRED_UPSTREAM_TABLES = [TRAIN_TABLE, TEST_TABLE]

DURATION_COL = "event_time_weeks"
EVENT_COL = "delta"
ID_COL = "UserID"

CATEGORICAL_FEATURES = ["location_group"]
NUMERIC_FEATURES = [
    "kwh_first_4_weeks",
    "sessions_first_4_weeks",
    "avg_temp_first_4_weeks",
    "fault_rate_first_4_weeks",
    "is_user_stop_rate_first_4_weeks",
    "first_session_month",
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

VALIDATION_FRACTION = 0.10
LOW_VARIANCE_THRESHOLD = 1e-12
MODEL_ID = "ev_d09"

RSF_TUNING_GRID: tuple[dict[str, Any], ...] = (
    {"candidate_id":  1, "n_estimators": 200, "min_samples_leaf":  3, "max_depth": None, "max_features": "sqrt"},
    {"candidate_id":  2, "n_estimators": 300, "min_samples_leaf":  5, "max_depth": None, "max_features": "sqrt"},
    {"candidate_id":  3, "n_estimators": 200, "min_samples_leaf":  3, "max_depth":    8, "max_features":  0.8},
    {"candidate_id":  4, "n_estimators": 300, "min_samples_leaf": 10, "max_depth":    8, "max_features":  0.7},
    {"candidate_id":  5, "n_estimators": 500, "min_samples_leaf":  3, "max_depth": None, "max_features": "sqrt"},
    {"candidate_id":  6, "n_estimators": 500, "min_samples_leaf":  5, "max_depth": None, "max_features": "sqrt"},
    {"candidate_id":  7, "n_estimators": 200, "min_samples_leaf":  1, "max_depth": None, "max_features": "sqrt"},
    {"candidate_id":  8, "n_estimators": 300, "min_samples_leaf":  1, "max_depth":    6, "max_features": "sqrt"},
    {"candidate_id":  9, "n_estimators": 200, "min_samples_leaf":  5, "max_depth":    6, "max_features":  0.8},
    {"candidate_id": 10, "n_estimators": 500, "min_samples_leaf":  3, "max_depth":    8, "max_features":  0.8},
    {"candidate_id": 11, "n_estimators": 300, "min_samples_leaf": 10, "max_depth": None, "max_features":  0.7},
    {"candidate_id": 12, "n_estimators": 500, "min_samples_leaf": 10, "max_depth":    8, "max_features":  0.7},
)


# ---------------------------------------------------------------------------
# Context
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
    con: duckdb.DuckDBPyConnection


# ---------------------------------------------------------------------------
# Logging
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
# Utilities
# ---------------------------------------------------------------------------
def require_tables(con: duckdb.DuckDBPyConnection, tables: list[str]) -> None:
    existing = set(con.execute("SHOW TABLES").fetchdf()["name"].tolist())
    missing = [t for t in tables if t not in existing]
    if missing:
        raise FileNotFoundError(f"{STAGE_ID}: missing table(s): {', '.join(missing)}")

def require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{name} missing columns: {', '.join(missing)}")

def materialize_table(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, table_name: str) -> None:
    table_name = f"{table_name}{_SPLIT}"
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.register("_tmp_df", df)
    con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM _tmp_df")
    con.unregister("_tmp_df")
    n = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    print(f"    → {table_name}: {n:,} rows", flush=True)

def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def apply_low_variance_filter(
    X_train: np.ndarray, X_test: np.ndarray, feature_names: list[str], threshold: float = LOW_VARIANCE_THRESHOLD
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    variances = np.var(X_train, axis=0)
    keep_mask = variances > threshold
    if not keep_mask.any():
        raise ValueError("All features dropped by low-variance filter.")
    dropped = [f for f, k in zip(feature_names, keep_mask) if not k]
    kept = [f for f, k in zip(feature_names, keep_mask) if k]
    return X_train[:, keep_mask], X_test[:, keep_mask], kept, dropped


# ---------------------------------------------------------------------------
# Context init
# ---------------------------------------------------------------------------
def initialise_context() -> PipelineContext:
    log_block("1", "Bootstrap — load configs and open DuckDB")

    shared_cfg_path = PROJECT_ROOT / SHARED_CONFIG_FILE
    contract_path = PROJECT_ROOT / CONTRACT_FILE
    for p in [shared_cfg_path, contract_path]:
        if not p.exists():
            raise FileNotFoundError(f"{STAGE_ID}: not found: {p}")

    with open(shared_cfg_path, "rb") as f:
        shared_cfg = toml_reader.load(f)
    with open(contract_path, "rb") as f:
        modeling_contract = toml_reader.load(f)

    paths = shared_cfg["paths"]
    output_dir = PROJECT_ROOT / paths["output_dir"]
    metadata_dir = output_dir / paths["metadata_subdir"]
    models_dir = output_dir / paths.get("models_subdir", "models")
    duckdb_path = output_dir / paths["duckdb_filename"]
    models_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    if not duckdb_path.exists():
        raise FileNotFoundError(f"{STAGE_ID}: DuckDB not found: {duckdb_path}")

    con = duckdb.connect(str(duckdb_path))
    log_progress("1", f"DuckDB opened: {duckdb_path}")

    bench = modeling_contract["benchmark"]
    seed = int(bench["seed"])
    horizons = [int(h) for h in bench["benchmark_horizons"]]
    cal_bins = int(bench["calibration_bins"])
    cpu_cores = int(shared_cfg.get("runtime", {}).get("cpu_cores", 4))

    log_progress("1", f"seed={seed}  horizons={horizons}  cpu_cores={cpu_cores}")
    log_progress("1", f"tuning grid: {len(RSF_TUNING_GRID)} candidates")

    log_end("1")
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
        con=con,
    )


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_splits(ctx: PipelineContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    log_block("2", "Load enrollment-level splits")
    require_tables(ctx.con, REQUIRED_UPSTREAM_TABLES)

    train_df = ctx.con.execute(f"SELECT * FROM {TRAIN_TABLE}").fetchdf()
    test_df = ctx.con.execute(f"SELECT * FROM {TEST_TABLE}").fetchdf()

    for name, df in [("train", train_df), ("test", test_df)]:
        require_columns(df, [ID_COL, DURATION_COL, EVENT_COL] + ALL_FEATURES, name)
        if df.empty:
            raise ValueError(f"{STAGE_ID}: {name} table is empty.")
        df[DURATION_COL] = pd.to_numeric(df[DURATION_COL], errors="raise").astype(float)
        df[EVENT_COL] = pd.to_numeric(df[EVENT_COL], errors="raise").astype(int)
        df[ID_COL] = df[ID_COL].astype(str)
        n_zero = (df[DURATION_COL] <= 0).sum()
        if n_zero > 0:
            log_progress("2", f"WARNING: {name} has {n_zero} rows with duration<=0; clamping to 0.5")
            df.loc[df[DURATION_COL] <= 0, DURATION_COL] = 0.5

    log_progress("2", f"train: {train_df.shape}  users={train_df[ID_COL].nunique():,}  events={int(train_df[EVENT_COL].sum())}")
    log_progress("2", f"test:  {test_df.shape}    users={test_df[ID_COL].nunique():,}  events={int(test_df[EVENT_COL].sum())}")

    audit_df = pd.DataFrame({
        "key": ["stage", "train_rows", "train_users", "train_events", "test_rows", "test_users", "test_events", "duration_col", "event_col"],
        "value": [STAGE_ID, str(len(train_df)), str(train_df[ID_COL].nunique()), str(int(train_df[EVENT_COL].sum())),
                  str(len(test_df)), str(test_df[ID_COL].nunique()), str(int(test_df[EVENT_COL].sum())), DURATION_COL, EVENT_COL],
    })
    materialize_table(ctx.con, audit_df, "ev_d09_treatment_audit")

    feature_manifest_df = pd.DataFrame({
        "feature_name": ALL_FEATURES,
        "role": ["categorical" if f in CATEGORICAL_FEATURES else "numeric" for f in ALL_FEATURES],
    })
    materialize_table(ctx.con, feature_manifest_df, "ev_d09_feature_manifest")

    log_end("2")
    return train_df, test_df


# ---------------------------------------------------------------------------
# IPCW AUC helper
# ---------------------------------------------------------------------------
def ipcw_auc(y_train_surv: Any, y_test_surv: Any, risk_scores: np.ndarray, horizon: float, tied_tol: float = 1e-8) -> float:
    test_event, test_time = check_y_survival(y_test_surv)
    risk_scores = np.asarray(risk_scores, dtype=float)
    if not np.isfinite(risk_scores).all():
        return float("nan")
    cde = CensoringDistributionEstimator()
    cde.fit(y_train_surv)
    ipcw = cde.predict_ipcw(y_test_surv)
    order = np.argsort(-risk_scores)
    st, se, si = test_time[order], test_event[order], ipcw[order]
    is_case = (st <= horizon) & se
    is_ctrl = st > horizon
    n_ctrl = int(is_ctrl.sum())
    w_total = float((is_case * si).sum())
    if n_ctrl <= 0 or w_total <= 0:
        return float("nan")
    diffs = np.concatenate(([np.inf], risk_scores[order]))
    tied = np.abs(np.diff(diffs)) <= tied_tol
    tp = np.cumsum(is_case * si) / w_total
    fp = np.cumsum(is_ctrl) / n_ctrl
    tied_idx = np.flatnonzero(tied) - 1
    tp = np.r_[0.0, np.delete(tp, tied_idx)]
    fp = np.r_[0.0, np.delete(fp, tied_idx)]
    return float(np.trapezoid(tp, fp))


def calibration_bins_df(pred_risk: np.ndarray, observed: np.ndarray, n_bins: int, horizon: int) -> pd.DataFrame:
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
            "horizon_week": int(horizon), "bin_index": int(b), "n": int(mask.sum()),
            "mean_pred_risk": float(pred_risk[mask].mean()), "observed_rate": float(observed[mask].mean()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Build survival surface from RSF step functions
# ---------------------------------------------------------------------------
def build_surv_wide(surv_funcs: list, time_grid: np.ndarray, user_ids: np.ndarray) -> pd.DataFrame:
    """Evaluate RSF step functions at time_grid → DataFrame[index=time, columns=user_ids].

    Clips time_grid to each function's domain; extrapolates using last known value.
    """
    mat = np.zeros((len(time_grid), len(user_ids)))
    for i, sf in enumerate(surv_funcs):
        t_lo, t_hi = float(sf.domain[0]), float(sf.domain[1])
        # Clip query times to domain, evaluate, then restore shape
        t_clipped = np.clip(time_grid, t_lo, t_hi)
        mat[:, i] = sf(t_clipped)
    df = pd.DataFrame(mat, index=time_grid, columns=user_ids)
    df.index.name = "week"
    return df


# ---------------------------------------------------------------------------
# Tune, fit, evaluate
# ---------------------------------------------------------------------------
def tune_fit_evaluate(ctx: PipelineContext, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    log_block("3", "Tune, fit, and evaluate Random Survival Forest (Família B)")

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), NUMERIC_FEATURES),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="missing")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    X_train_enc = np.asarray(preprocessor.fit_transform(train_df[ALL_FEATURES]), dtype=np.float64)
    X_test_enc = np.asarray(preprocessor.transform(test_df[ALL_FEATURES]), dtype=np.float64)
    feature_names_enc = preprocessor.get_feature_names_out().tolist()

    X_train, X_test, feature_names_out, dropped_features = apply_low_variance_filter(X_train_enc, X_test_enc, feature_names_enc)
    log_progress("3", f"Features: {len(feature_names_enc)} encoded → {len(feature_names_out)} after filter  dropped={dropped_features}")

    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError("Non-finite values in feature matrices.")

    durations_train = train_df[DURATION_COL].astype(float).to_numpy()
    events_train = train_df[EVENT_COL].astype(int).to_numpy()
    durations_test = test_df[DURATION_COL].astype(float).to_numpy()
    events_test = test_df[EVENT_COL].astype(int).to_numpy()
    user_ids_train = train_df[ID_COL].astype(str).to_numpy()
    user_ids_test = test_df[ID_COL].astype(str).to_numpy()

    y_train_surv = Surv.from_arrays(event=events_train.astype(bool), time=durations_train)
    y_test_surv = Surv.from_arrays(event=events_test.astype(bool), time=durations_test)

    # Validation split for tuning
    splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=ctx.seed)
    sub_idx, val_idx = next(splitter.split(X_train, events_train, groups=user_ids_train))

    X_sub, X_val = X_train[sub_idx], X_train[val_idx]
    y_sub = Surv.from_arrays(event=events_train[sub_idx].astype(bool), time=durations_train[sub_idx])
    y_val = Surv.from_arrays(event=events_train[val_idx].astype(bool), time=durations_train[val_idx])

    log_progress("3", f"Tuning {len(RSF_TUNING_GRID)} candidates  sub={len(sub_idx):,}  val={len(val_idx):,}")

    tuning_rows = []
    for c in RSF_TUNING_GRID:
        try:
            m = RandomSurvivalForest(
                n_estimators=int(c["n_estimators"]),
                min_samples_leaf=int(c["min_samples_leaf"]),
                max_depth=c["max_depth"],
                max_features=c["max_features"],
                random_state=ctx.seed,
                n_jobs=ctx.cpu_cores,
            )
            m.fit(X_sub, y_sub)
            val_ci = float(m.score(X_val, y_val))
        except Exception as exc:
            val_ci = float("nan")
            log_progress("3", f"  cid={c['candidate_id']} failed: {exc}")
        tuning_rows.append({
            "candidate_id": int(c["candidate_id"]),
            "n_estimators": int(c["n_estimators"]),
            "min_samples_leaf": int(c["min_samples_leaf"]),
            "max_depth": str(c["max_depth"]),
            "max_features": str(c["max_features"]),
            "val_cindex": float(val_ci),
        })
        log_progress("3", f"  cid={c['candidate_id']}  n_est={c['n_estimators']}  mlsl={c['min_samples_leaf']}  val_ci={val_ci:.4f}")

    valid_rows = [r for r in tuning_rows if np.isfinite(r["val_cindex"])]
    if not valid_rows:
        raise RuntimeError("All RSF tuning candidates failed.")
    best = max(valid_rows, key=lambda r: (r["val_cindex"], -r["candidate_id"]))

    tuning_df = pd.DataFrame(tuning_rows).sort_values("val_cindex", ascending=False).reset_index(drop=True)
    materialize_table(ctx.con, tuning_df, "ev_d09_tuning_results")
    log_progress("3", f"Best: cid={best['candidate_id']}  n_est={best['n_estimators']}  mlsl={best['min_samples_leaf']}  val_ci={best['val_cindex']:.4f}")

    # Final fit on full training set
    log_progress("3", "Fitting final RSF on full training set")
    best_model = RandomSurvivalForest(
        n_estimators=int(best["n_estimators"]),
        min_samples_leaf=int(best["min_samples_leaf"]),
        max_depth=None if best["max_depth"] == "None" else int(best["max_depth"]),
        max_features=float(best["max_features"]) if best["max_features"] not in ("sqrt", "log2") else best["max_features"],
        random_state=ctx.seed,
        n_jobs=ctx.cpu_cores,
    )
    best_model.fit(X_train, y_train_surv)

    # Survival surface on test set
    log_progress("3", "Generating test survival functions")
    max_week = max(int(np.ceil(durations_train.max())), int(np.ceil(durations_test.max())), max(ctx.benchmark_horizons))
    time_grid = np.arange(1, max_week + 1, dtype=float)

    surv_funcs_test = best_model.predict_survival_function(X_test)
    surv_wide = build_surv_wide(surv_funcs_test, time_grid, user_ids_test)
    surv_wide.index = pd.Index(time_grid.astype(int), name="week")

    # Clip survival to [0, 1]
    surv_wide = surv_wide.clip(0.0, 1.0)

    # EvalSurv concordance
    eval_surv = EvalSurv(surv=surv_wide, durations=durations_test, events=events_test, censor_surv="km")
    c_index = float(eval_surv.concordance_td())

    # IBS
    max_brier_week = int(durations_test.max()) - 1
    brier_grid = np.arange(1, min(max(ctx.benchmark_horizons), max_brier_week) + 1, dtype=int)
    surv_mat = surv_wide.loc[brier_grid, user_ids_test].to_numpy(dtype=float).T
    brier_times, brier_scores = sksurv_brier_score(y_train_surv, y_test_surv, surv_mat, brier_grid.astype(float))

    if len(brier_times) < 2:
        ibs = float(brier_scores[0])
        ibs_note = "single_admissible_time"
    else:
        ibs = float(np.trapezoid(brier_scores.astype(float), brier_times.astype(float)) / (float(brier_times[-1]) - float(brier_times[0])))
        ibs_note = "integrated_brier_score"

    log_progress("3", f"C-index={c_index:.4f}  IBS={ibs:.4f}")

    primary_df = pd.DataFrame([
        {"metric_name": "c_index", "metric_value": c_index, "notes": "pycox_concordance_td"},
        {"metric_name": "ibs", "metric_value": ibs, "notes": ibs_note},
    ])
    materialize_table(ctx.con, primary_df, "ev_d09_primary_metrics")

    brier_df = (
        pd.DataFrame({"horizon_week": brier_times.astype(int), "brier_score": brier_scores.astype(float)})
        .loc[lambda df: df["horizon_week"].isin(ctx.benchmark_horizons)]
        .reset_index(drop=True)
    )
    materialize_table(ctx.con, brier_df, "ev_d09_brier_by_horizon")

    # Per-horizon secondary metrics
    log_progress("3", "Computing per-horizon secondary metrics")
    support_rows, sec_rows, cal_bin_rows = [], [], []
    pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test})
    max_ipcw_time = durations_train[events_train == 0].max() if (events_train == 0).any() else durations_train.max()

    for h in ctx.benchmark_horizons:
        h_week = min(h, int(surv_wide.index.max()))
        pred_risk_h = 1.0 - surv_wide.loc[h_week, user_ids_test].to_numpy(dtype=float)
        ev_df = pred_df.copy()
        ev_df["pred_risk_h"] = pred_risk_h
        ev_df["evaluable"] = (((ev_df["event"] == 1) & (ev_df["duration"] <= h)) | (ev_df["duration"] >= h)).astype(int)
        ev_df = ev_df.loc[ev_df["evaluable"] == 1].copy()
        if ev_df.empty:
            continue
        ev_df["obs_h"] = ((ev_df["event"] == 1) & (ev_df["duration"] <= h)).astype(int)

        support_rows.append({"horizon_week": int(h), "n_evaluable": int(len(ev_df)), "n_events": int(ev_df["obs_h"].sum()), "event_rate": float(ev_df["obs_h"].mean())})

        from sklearn.metrics import roc_auc_score
        obs_nq = int(ev_df["obs_h"].nunique())
        roc_val = float(roc_auc_score(ev_df["obs_h"], ev_df["pred_risk_h"])) if obs_nq >= 2 else float("nan")
        sec_rows.append({"horizon_week": int(h), "metric_name": "risk_auc", "metric_value": roc_val})

        supported_mask = (pred_df["duration"] < max_ipcw_time) & np.isfinite(pred_risk_h)
        sup_df = pred_df.loc[supported_mask].copy()
        sup_df["pred_risk_h"] = pred_risk_h[supported_mask.to_numpy()]
        if not sup_df.empty and sup_df["event"].nunique() >= 2:
            y_t = Surv.from_arrays(event=sup_df["event"].astype(bool).to_numpy(), time=sup_df["duration"].astype(float).to_numpy())
            try:
                td_auc = ipcw_auc(y_train_surv, y_t, sup_df["pred_risk_h"].to_numpy(), float(h))
            except Exception:
                td_auc = float("nan")
        else:
            td_auc = float("nan")
        sec_rows.append({"horizon_week": int(h), "metric_name": "td_auc_ipcw", "metric_value": td_auc})

        cal_bin_rows.extend(calibration_bins_df(ev_df["pred_risk_h"].to_numpy(), ev_df["obs_h"].to_numpy(), ctx.calibration_bins, h).to_dict("records"))

    materialize_table(ctx.con, pd.DataFrame(support_rows), "ev_d09_support_by_horizon")
    materialize_table(ctx.con, pd.DataFrame(sec_rows), "ev_d09_secondary_metrics")
    materialize_table(ctx.con, pd.DataFrame(cal_bin_rows), "ev_d09_calibration_bins")
    cal_summary = (
        pd.DataFrame(cal_bin_rows)
        .assign(abs_err=lambda df: (df["mean_pred_risk"] - df["observed_rate"]).abs())
        .groupby("horizon_week", as_index=False)
        .agg(mean_ace=("abs_err", "mean"), n_bins=("bin_index", "count"))
    )
    materialize_table(ctx.con, cal_summary, "ev_d09_calibration_summary")

    # Test predictions table
    test_pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test})
    for h in ctx.benchmark_horizons:
        h_week = min(h, int(surv_wide.index.max()))
        test_pred_df[f"pred_survival_{h}w"] = surv_wide.loc[h_week, user_ids_test].to_numpy(dtype=float)
        test_pred_df[f"pred_risk_{h}w"] = 1.0 - test_pred_df[f"pred_survival_{h}w"]
    materialize_table(ctx.con, test_pred_df, "ev_d09_test_predictions")

    # ── Val-set predictions ────────────────────────────────────────────
    log_progress("3", "Generating val-set predictions (lp_d09)")
    val_df = ctx.con.execute(f"SELECT * FROM ev_enrollment_static_val{_SPLIT}").fetchdf()
    user_ids_val = val_df[ID_COL].astype(str).to_numpy()
    X_val_enc = np.asarray(preprocessor.transform(val_df[ALL_FEATURES]), dtype=np.float64)
    keep_mask = np.var(X_train_enc, axis=0) > LOW_VARIANCE_THRESHOLD
    X_val = X_val_enc[:, keep_mask]
    surv_funcs_val = best_model.predict_survival_function(X_val)
    surv_val = build_surv_wide(surv_funcs_val, time_grid, user_ids_val)
    h_val = min(max(ctx.benchmark_horizons), int(surv_val.index.max()))
    val_risk = 1.0 - surv_val.loc[h_val, user_ids_val].to_numpy(dtype=float)
    val_pred_df = pd.DataFrame({"UserID": user_ids_val, "lp_d09": val_risk})
    val_pred_path = ctx.models_dir / f"d09_val_pred{_SPLIT}.parquet"
    val_pred_df.to_parquet(val_pred_path, index=False)
    print_artifact(f"d09_val_pred{_SPLIT}", str(val_pred_path))

    # Save model and preprocessor
    model_path = ctx.models_dir / f"{MODEL_ID}_model.joblib"
    preproc_path = ctx.models_dir / f"{MODEL_ID}_preprocessor.joblib"
    joblib.dump(best_model, model_path)
    joblib.dump(preprocessor, preproc_path)
    print_artifact("model", str(model_path))
    print_artifact("preprocessor", str(preproc_path))

    meta = {
        "stage": STAGE_ID, "script": SCRIPT_NAME, "run_timestamp": _ts(),
        "seed": ctx.seed, "model_family": "random_survival_forest",
        "duration_col": DURATION_COL, "event_col": EVENT_COL,
        "categorical_features": CATEGORICAL_FEATURES, "numeric_features": NUMERIC_FEATURES,
        "n_features_encoded": len(feature_names_enc), "n_features_out": len(feature_names_out),
        "dropped_features": dropped_features,
        "best_n_estimators": int(best["n_estimators"]),
        "best_min_samples_leaf": int(best["min_samples_leaf"]),
        "best_max_depth": best["max_depth"],
        "best_max_features": str(best["max_features"]),
        "best_val_cindex": float(best["val_cindex"]),
        "train_users": int(train_df[ID_COL].nunique()),
        "test_users": int(test_df[ID_COL].nunique()),
        "c_index": c_index, "ibs": ibs,
        "benchmark_horizons": ctx.benchmark_horizons,
    }
    meta_path = ctx.metadata_dir / "ev_d09_config.json"
    save_json(meta, meta_path)
    print_artifact("metadata", str(meta_path))

    log_progress("3", f"D09 complete — C-index={c_index:.4f}  IBS={ibs:.4f}")
    log_end("3")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    log_block("0", f"{STAGE_ID} — Random Survival Forest (Família B — Tree)")
    ctx = initialise_context()
    train_df, test_df = load_splits(ctx)
    tune_fit_evaluate(ctx, train_df, test_df)
    ctx.con.close()
    log_block("FIN", f"{STAGE_ID} finished successfully — exit 0")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
