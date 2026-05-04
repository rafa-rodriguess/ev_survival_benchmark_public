from __future__ import annotations

"""Stage D04c — TV-Cox / Andersen-Gill counting-process Cox (Família A).

Uses ev_panel_weekly in counting-process (start, stop) format.
CoxTimeVaryingFitter from lifelines fits the Andersen-Gill intensity model,
using the same temporal features as D03A as time-varying covariates.

Prediction: log partial hazard from LAST observed week per user used as risk score.
Comparison with static D04 measures the value of time-varying covariates.

OOF column  : lp_d04c  (partial hazard at last week, sign-flipped so higher = more risk)
Artefacts   : ev_d04c_model.joblib, ev_d04c_preprocessor.joblib,
              d04c_oof.parquet, ev_d04c_config.json
"""

import json
import sys
import traceback
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.metrics import brier_score as sksurv_brier_score, concordance_index_censored
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv, check_y_survival
from ev_exec_log import log_exec

if sys.version_info >= (3, 11):
    import tomllib as toml_reader
else:
    import tomli as toml_reader

# ---------------------------------------------------------------------------
import os as _os
_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")

STAGE_ID = "D04c"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"
CONTRACT_FILE = "benchmark_modeling_contract_ev.toml"
PANEL_TABLE = f"ev_panel_weekly{_SPLIT}"
TRAIN_IDS_TABLE = f"ev_train_ids{_SPLIT}"
TEST_IDS_TABLE = f"ev_test_ids{_SPLIT}"
REQUIRED_UPSTREAM_TABLES = [PANEL_TABLE, TRAIN_IDS_TABLE, TEST_IDS_TABLE]
DURATION_COL = "event_time_weeks"
EVENT_COL = "delta"
ID_COL = "UserID"
CATEGORICAL_FEATURES = ["location_group"]
# v2: time-varying covariates for TV-Cox (week excluded — used as time axis)
TEMPORAL_FEATURES = [
    # snapshot (v1)
    "n_sessions_week", "total_kwh_week", "avg_session_duration_min",
    "has_fault_week", "fault_rate_week", "recency", "streak", "cumulative_sessions",
    "avg_kwh_session", "is_user_stop_rate", "tou_peak_fraction", "tou_super_peak_fraction",
    "log_kwh", "avg_temp_week",
    # v2: lag-1
    "lag1_n_sessions", "lag1_total_kwh", "lag1_fault_rate", "lag1_recency",
    "lag1_avg_kwh_session", "lag1_user_stop_rate",
    # v2: delta
    "delta_n_sessions", "delta_total_kwh", "delta_fault_rate", "delta_recency",
    # v2: rolling 4-week
    "roll4w_mean_n_sessions", "roll4w_mean_kwh", "roll4w_mean_fault_rate", "roll4w_std_n_sessions",
    # v2: enrollment anchor
    "kwh_first_4_weeks", "sessions_first_4_weeks",
    "fault_rate_first_4_weeks", "is_user_stop_rate_first_4_weeks",
]
# Note: "week" excluded here; it's used as the time axis (stop column)
ALL_FEATURES = CATEGORICAL_FEATURES + TEMPORAL_FEATURES
LOW_VARIANCE_THRESHOLD = 1e-12
MODEL_ID = "ev_d04c"

TV_COX_TUNING_GRID: tuple[dict[str, Any], ...] = (
    {"candidate_id":  1, "penalizer": 0.001, "l1_ratio": 0.00},
    {"candidate_id":  2, "penalizer": 0.010, "l1_ratio": 0.00},
    {"candidate_id":  3, "penalizer": 0.100, "l1_ratio": 0.00},
    {"candidate_id":  4, "penalizer": 0.010, "l1_ratio": 0.50},
    {"candidate_id":  5, "penalizer": 0.001, "l1_ratio": 0.50},
    {"candidate_id":  6, "penalizer": 0.100, "l1_ratio": 0.50},
    {"candidate_id":  7, "penalizer": 0.500, "l1_ratio": 0.00},
    {"candidate_id":  8, "penalizer": 0.500, "l1_ratio": 0.50},
    {"candidate_id":  9, "penalizer": 1.000, "l1_ratio": 0.00},
    {"candidate_id": 10, "penalizer": 1.000, "l1_ratio": 0.50},
    {"candidate_id": 11, "penalizer": 0.050, "l1_ratio": 0.00},
    {"candidate_id": 12, "penalizer": 0.050, "l1_ratio": 0.25},
)


@dataclass
class PipelineContext:
    project_root: Path; output_dir: Path; metadata_dir: Path; models_dir: Path
    duckdb_path: Path; shared_config: dict[str, Any]; modeling_contract: dict[str, Any]
    seed: int; cpu_cores: int; benchmark_horizons: list[int]; calibration_bins: int
    con: duckdb.DuckDBPyConnection


def _ts() -> str: return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
def log_block(b, t): print(f"\n[START] {STAGE_ID}.{b} — {_ts()}\n# {'='*62}\n# {b} — {t}\n# {'='*62}", flush=True)
def log_end(b): print(f"[END]   {STAGE_ID}.{b} — {_ts()}", flush=True)
def log_progress(b, msg): print(f"  [{b}] {msg}", flush=True)
def print_artifact(label, location): print(f"  ARTIFACT | {label:45s} | {location}", flush=True)

def require_tables(con, tables):
    existing = set(con.execute("SHOW TABLES").fetchdf()["name"].tolist())
    missing = [t for t in tables if t not in existing]
    if missing: raise FileNotFoundError(f"{STAGE_ID}: missing: {', '.join(missing)}")

def materialize_table(con, df, table_name):
    table_name = f"{table_name}{_SPLIT}"
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.register("_tmp_df", df)
    con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM _tmp_df")
    con.unregister("_tmp_df")
    n = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    print(f"    → {table_name}: {n:,} rows", flush=True)

def save_json(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def ipcw_auc(y_train_surv, y_test_surv, risk_scores, horizon, tied_tol=1e-8):
    test_event, test_time = check_y_survival(y_test_surv)
    risk_scores = np.asarray(risk_scores, dtype=float)
    if not np.isfinite(risk_scores).all(): return float("nan")
    cde = CensoringDistributionEstimator(); cde.fit(y_train_surv)
    ipcw = cde.predict_ipcw(y_test_surv)
    order = np.argsort(-risk_scores)
    st, se, si = test_time[order], test_event[order], ipcw[order]
    is_case = (st <= horizon) & se; is_ctrl = st > horizon
    n_ctrl = int(is_ctrl.sum()); w_total = float((is_case * si).sum())
    if n_ctrl <= 0 or w_total <= 0: return float("nan")
    diffs = np.concatenate(([np.inf], risk_scores[order]))
    tied = np.abs(np.diff(diffs)) <= tied_tol
    tp = np.cumsum(is_case * si) / w_total; fp = np.cumsum(is_ctrl) / n_ctrl
    tied_idx = np.flatnonzero(tied) - 1
    tp = np.r_[0.0, np.delete(tp, tied_idx)]; fp = np.r_[0.0, np.delete(fp, tied_idx)]
    return float(np.trapezoid(tp, fp))

def calibration_bins_df(pred_risk, observed, n_bins, horizon):
    bins = np.quantile(pred_risk, np.linspace(0, 1, n_bins + 1))
    bins[0] -= 1e-9; bins[-1] += 1e-9
    labels = np.digitize(pred_risk, bins) - 1
    rows = []
    for b in range(n_bins):
        mask = labels == b
        if mask.sum() == 0: continue
        rows.append({"horizon_week": int(horizon), "bin_index": int(b), "n": int(mask.sum()),
                     "mean_pred_risk": float(pred_risk[mask].mean()), "observed_rate": float(observed[mask].mean())})
    return pd.DataFrame(rows)


def initialise_context() -> PipelineContext:
    log_block("1", "Bootstrap")
    with open(PROJECT_ROOT / SHARED_CONFIG_FILE, "rb") as f: shared_cfg = toml_reader.load(f)
    with open(PROJECT_ROOT / CONTRACT_FILE, "rb") as f: mc = toml_reader.load(f)
    paths = shared_cfg["paths"]
    output_dir = PROJECT_ROOT / paths["output_dir"]
    metadata_dir = output_dir / paths["metadata_subdir"]
    models_dir = output_dir / paths.get("models_subdir", "models")
    duckdb_path = output_dir / paths["duckdb_filename"]
    models_dir.mkdir(parents=True, exist_ok=True); metadata_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(duckdb_path))
    bench = mc["benchmark"]
    seed = int(bench["seed"]); horizons = [int(h) for h in bench["benchmark_horizons"]]
    cal_bins = int(bench["calibration_bins"]); cpu_cores = int(shared_cfg.get("runtime", {}).get("cpu_cores", 4))
    log_progress("1", f"DuckDB: {duckdb_path}  seed={seed}  n_candidates={len(TV_COX_TUNING_GRID)}")
    log_end("1")
    return PipelineContext(PROJECT_ROOT, output_dir, metadata_dir, models_dir, duckdb_path, shared_cfg, mc, seed, cpu_cores, horizons, cal_bins, con)


def load_panel_splits(ctx) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Load ev_panel_weekly; returns panel (for TV-Cox fitting) + user-level (for eval)."""
    log_block("2", "Load Família A panel splits (counting-process format)")
    require_tables(ctx.con, REQUIRED_UPSTREAM_TABLES)
    train_panel = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p JOIN {TRAIN_IDS_TABLE} t ON p.UserID = t.UserID"
    ).fetchdf()
    test_panel = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p JOIN {TEST_IDS_TABLE} t ON p.UserID = t.UserID"
    ).fetchdf()
    for p in [train_panel, test_panel]:
        p[ID_COL] = p[ID_COL].astype(str)
        for col in TEMPORAL_FEATURES:
            if col in p.columns: p[col] = pd.to_numeric(p[col], errors="coerce")
        for col in CATEGORICAL_FEATURES:
            if col in p.columns: p[col] = p[col].astype(str)
    log_progress("2", f"train panel: {train_panel.shape}  test panel: {test_panel.shape}")
    avail_tvfeats = [f for f in ALL_FEATURES if f in train_panel.columns]
    cat_avail = [f for f in CATEGORICAL_FEATURES if f in avail_tvfeats]
    num_avail = [f for f in avail_tvfeats if f not in CATEGORICAL_FEATURES]

    # Build user-level summary for evaluation
    def user_level_summary(panel: pd.DataFrame) -> pd.DataFrame:
        out = panel.groupby(ID_COL, sort=False).agg(
            duration=(DURATION_COL, "first"),
            event=(EVENT_COL, "first"),
        ).reset_index()
        out.loc[out["duration"] <= 0, "duration"] = 0.5
        return out

    train_user = user_level_summary(train_panel)
    test_user = user_level_summary(test_panel)
    log_progress("2", f"train users: {len(train_user):,}  test users: {len(test_user):,}")
    log_progress("2", f"Available features ({len(avail_tvfeats)}): {avail_tvfeats}")

    audit_df = pd.DataFrame({"key": ["stage", "train_users", "train_panel_rows", "test_users", "test_panel_rows"],
                              "value": [STAGE_ID, str(len(train_user)), str(len(train_panel)),
                                        str(len(test_user)), str(len(test_panel))]})
    materialize_table(ctx.con, audit_df, "ev_d04c_treatment_audit")
    feature_manifest_df = pd.DataFrame({"feature_name": avail_tvfeats,
                                         "role": ["categorical" if f in CATEGORICAL_FEATURES else "time_varying" for f in avail_tvfeats]})
    materialize_table(ctx.con, feature_manifest_df, "ev_d04c_feature_manifest")
    log_end("2")
    return train_panel, test_panel, train_user, test_user, avail_tvfeats


def build_counting_df(panel: pd.DataFrame, avail_feats: list[str], preprocessor, fit: bool = False) -> pd.DataFrame:
    """Build lifelines counting-process DataFrame (id, start, stop, event, features)."""
    panel = panel.sort_values([ID_COL, "week"]).copy()
    # Fill missing feature values
    feat_vals = np.asarray(
        preprocessor.fit_transform(panel[avail_feats]) if fit else preprocessor.transform(panel[avail_feats]),
        dtype=np.float64
    )
    # Clip to prevent near-collinear features from blowing up the Cox Hessian
    feat_vals = np.clip(feat_vals, -5.0, 5.0)
    feat_col_names = preprocessor.get_feature_names_out().tolist()
    cp_df = pd.DataFrame(feat_vals, columns=feat_col_names, index=panel.index)
    cp_df[ID_COL] = panel[ID_COL].values
    cp_df["start"] = (panel["week"] - 1).clip(lower=0).values
    cp_df["stop"] = panel["week"].values
    cp_df["event"] = panel["event_at_week"].astype(int).values
    # Ensure stop > start (avoid zero-length intervals)
    mask_zero = cp_df["stop"] <= cp_df["start"]
    if mask_zero.any():
        cp_df.loc[mask_zero, "stop"] = cp_df.loc[mask_zero, "start"] + 0.5
    return cp_df


def tune_fit_evaluate(ctx, train_panel, test_panel, train_user, test_user, avail_feats) -> None:
    log_block("3", "Tune, fit, and evaluate TV-Cox (Família A)")
    cat_avail = [f for f in CATEGORICAL_FEATURES if f in avail_feats]
    num_avail = [f for f in avail_feats if f not in CATEGORICAL_FEATURES]
    transformers = []
    if num_avail: transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), num_avail))
    if cat_avail: transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_avail))
    preprocessor = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)

    train_cp = build_counting_df(train_panel, avail_feats, preprocessor, fit=True)
    feat_col_names = preprocessor.get_feature_names_out().tolist()

    durations_train = train_user["duration"].astype(float).to_numpy()
    events_train = train_user["event"].astype(int).to_numpy()
    durations_test = test_user["duration"].astype(float).to_numpy()
    events_test = test_user["event"].astype(int).to_numpy()
    user_ids_train = train_user[ID_COL].astype(str).to_numpy()
    user_ids_test = test_user[ID_COL].astype(str).to_numpy()
    y_train_surv = Surv.from_arrays(event=events_train.astype(bool), time=durations_train)
    y_test_surv = Surv.from_arrays(event=events_test.astype(bool), time=durations_test)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=ctx.seed)
    sub_users, val_users = next(splitter.split(user_ids_train, events_train, groups=user_ids_train))
    sub_user_ids = set(user_ids_train[sub_users]); val_user_ids = set(user_ids_train[val_users])
    sub_cp = train_cp[train_cp[ID_COL].isin(sub_user_ids)].copy()
    val_user_df = train_user[train_user[ID_COL].isin(val_user_ids)].copy()

    log_progress("3", f"Tuning {len(TV_COX_TUNING_GRID)} candidates  train_rows={len(train_cp):,}")
    tuning_rows = []
    for c in TV_COX_TUNING_GRID:
        try:
            ctv = CoxTimeVaryingFitter(penalizer=c["penalizer"], l1_ratio=c["l1_ratio"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ctv.fit(sub_cp, id_col=ID_COL, event_col="event", start_col="start", stop_col="stop", formula=" + ".join(feat_col_names))
            # Validate: predict partial hazard for val users at last-week features
            val_cp = train_cp[train_cp[ID_COL].isin(val_user_ids)].copy()
            val_last = val_cp.sort_values([ID_COL, "stop"]).groupby(ID_COL, sort=False).last().reset_index()
            ph_val = ctv.predict_partial_hazard(val_last[feat_col_names]).to_numpy().flatten()
            val_user_sorted = val_user_df.set_index(ID_COL).loc[val_last[ID_COL].astype(str).values]
            ci, *_ = concordance_index_censored(
                val_user_sorted["event"].astype(bool).to_numpy(),
                val_user_sorted["duration"].astype(float).to_numpy(),
                ph_val
            )
            val_ci = float(ci)
        except Exception as exc:
            val_ci = float("nan"); log_progress("3", f"  cid={c['candidate_id']} failed: {exc}")
        tuning_rows.append({"candidate_id": c["candidate_id"], "penalizer": c["penalizer"],
                            "l1_ratio": c["l1_ratio"], "val_ci": val_ci})
        log_progress("3", f"  cid={c['candidate_id']}  pen={c['penalizer']}  val_ci={val_ci:.4f}" if np.isfinite(val_ci) else f"  cid={c['candidate_id']}  FAILED")

    valid_rows = [r for r in tuning_rows if np.isfinite(r["val_ci"])]
    if not valid_rows: raise RuntimeError("All TV-Cox tuning candidates failed.")
    best = max(valid_rows, key=lambda r: (r["val_ci"], -r["candidate_id"]))
    materialize_table(ctx.con, pd.DataFrame(tuning_rows).sort_values("val_ci", ascending=False).reset_index(drop=True), "ev_d04c_tuning_results")
    log_progress("3", f"Best: cid={best['candidate_id']}  pen={best['penalizer']}  val_ci={best['val_ci']:.4f}")

    log_progress("3", "Fitting final TV-Cox on full training panel")
    # Retry with escalating penalizer if condensed full-data Hessian diverges
    penalizer_fallbacks = [best["penalizer"], 0.1, 0.5, 1.0, 5.0]
    ctv_final = None
    for pen in penalizer_fallbacks:
        try:
            _ctv = CoxTimeVaryingFitter(penalizer=pen, l1_ratio=0.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _ctv.fit(train_cp, id_col=ID_COL, event_col="event", start_col="start", stop_col="stop",
                         formula=" + ".join(feat_col_names))
            ctv_final = _ctv
            log_progress("3", f"Final fit converged with penalizer={pen}")
            break
        except Exception as exc:
            log_progress("3", f"Final fit penalizer={pen} failed: {exc}")
    if ctv_final is None:
        raise RuntimeError("Final TV-Cox fit failed for all penalizer fallbacks.")

    log_progress("3", "Predicting test risk via last-week partial hazard")
    test_cp = build_counting_df(test_panel, avail_feats, preprocessor, fit=False)
    test_last = test_cp.sort_values([ID_COL, "stop"]).groupby(ID_COL, sort=False).last().reset_index()
    # Ensure test_last is aligned to user_ids_test
    test_last_aligned = test_last.set_index(ID_COL).reindex(user_ids_test)
    ph_test = ctv_final.predict_partial_hazard(test_last_aligned[feat_col_names]).to_numpy(dtype=float).flatten()

    # C-index (concordance) using partial hazard as risk score
    ci_cens, *_ = concordance_index_censored(events_test.astype(bool), durations_test, ph_test)
    c_index = float(ci_cens)
    log_progress("3", f"C-index (concordance_index_censored)={c_index:.4f}")

    # IBS: Need survival curve for each user. TV-Cox doesn't directly give per-user S(t).
    # Approximate via baseline Breslow + partial hazard: S(t|x) = S0(t)^exp(lp)
    # lifelines returns S0 from `baseline_survival_`
    base_surv = ctv_final.baseline_survival_  # DataFrame: index=time, column="baseline survival"
    base_T = base_surv.index.to_numpy(dtype=float)
    base_S = base_surv.iloc[:, 0].to_numpy(dtype=float)
    # Extrapolate to time grid
    max_week = max(int(np.ceil(durations_train.max())), int(np.ceil(durations_test.max())), max(ctx.benchmark_horizons))
    t_max_train = float(durations_train.max())
    time_grid = np.arange(1.0, min(max_week, t_max_train) + 1, 1.0)
    S0_interp = np.interp(time_grid, base_T, base_S, left=1.0, right=base_S[-1])  # (n_times,)
    # Compute survival surface: S(t|x) = S0(t)^exp(lp_x) = S0(t)^ph_x
    ph_test_clipped = np.clip(ph_test, 1e-6, 1e6)
    # S_mat[i, j] = S0_interp[i] ^ ph_test_clipped[j]
    log_S0 = np.log(np.clip(S0_interp, 1e-12, 1.0))  # (n_times,)
    log_S_mat = np.outer(log_S0, ph_test_clipped)  # (n_times, n_users)
    surv_mat = np.exp(log_S_mat)
    surv_mat = np.clip(surv_mat, 0.0, 1.0)

    surv_wide = pd.DataFrame(surv_mat, index=time_grid.astype(int), columns=pd.Index(user_ids_test))
    surv_wide.index.name = "week"

    # T2 Onda 2: standardized brier_grid bounded by test duration (sksurv requires grid[-1] < max(test_time))
    max_brier_week = int(np.floor(durations_test.max())) - 1
    brier_grid = np.arange(1, min(max(ctx.benchmark_horizons), max_brier_week) + 1, dtype=int)
    surv_brier_mat = (
        surv_wide.reindex(brier_grid).ffill().fillna(1.0)
        .loc[brier_grid, user_ids_test].to_numpy(dtype=float).T
    )
    try:
        brier_times, brier_scores = sksurv_brier_score(y_train_surv, y_test_surv, surv_brier_mat, brier_grid)
        if len(brier_times) < 2: ibs = float(brier_scores[0]); ibs_note = "single_time"
        else:
            ibs = float(np.trapezoid(brier_scores.astype(float), brier_times.astype(float)) / (float(brier_times[-1]) - float(brier_times[0])))
            ibs_note = "integrated_brier_score"
    except Exception as e:
        log_progress("3", f"WARNING: Brier failed ({e}); NaN\n{traceback.format_exc()}"); ibs = float("nan"); ibs_note = "brier_failed"
    log_progress("3", f"C-index={c_index:.4f}  IBS={ibs:.4f}")

    materialize_table(ctx.con, pd.DataFrame([{"metric_name": "c_index", "metric_value": c_index, "notes": "concordance_index_censored_partial_hazard"},
                                              {"metric_name": "ibs", "metric_value": ibs, "notes": ibs_note}]), "ev_d04c_primary_metrics")
    try:
        brier_df = (pd.DataFrame({"horizon_week": brier_times.astype(int), "brier_score": brier_scores.astype(float)})
                    .loc[lambda df: df["horizon_week"].isin(ctx.benchmark_horizons)].reset_index(drop=True))
    except: brier_df = pd.DataFrame(columns=["horizon_week", "brier_score"])
    materialize_table(ctx.con, brier_df, "ev_d04c_brier_by_horizon")

    support_rows, sec_rows, cal_bin_rows = [], [], []
    pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test})
    max_ipcw_time = durations_train[events_train == 0].max() if (events_train == 0).any() else durations_train.max()
    from sklearn.metrics import roc_auc_score
    surv_idx = surv_wide.index.astype(int)
    for h in ctx.benchmark_horizons:
        h_int = min(h, int(surv_idx.max()))
        if h_int not in surv_idx: h_int = int(surv_idx[surv_idx <= h_int].max())
        pred_risk_h = 1.0 - surv_wide.loc[h_int, user_ids_test].to_numpy(dtype=float)
        ev_df = pred_df.copy(); ev_df["pred_risk_h"] = pred_risk_h
        ev_df["evaluable"] = (((ev_df["event"] == 1) & (ev_df["duration"] <= h)) | (ev_df["duration"] >= h)).astype(int)
        ev_df = ev_df.loc[ev_df["evaluable"] == 1].copy()
        if ev_df.empty: continue
        ev_df["obs_h"] = ((ev_df["event"] == 1) & (ev_df["duration"] <= h)).astype(int)
        support_rows.append({"horizon_week": int(h), "n_evaluable": int(len(ev_df)), "n_events": int(ev_df["obs_h"].sum()), "event_rate": float(ev_df["obs_h"].mean())})
        roc_val = float(roc_auc_score(ev_df["obs_h"], ev_df["pred_risk_h"])) if ev_df["obs_h"].nunique() >= 2 else float("nan")
        sec_rows.append({"horizon_week": int(h), "metric_name": "risk_auc", "metric_value": roc_val})
        supported_mask = (pred_df["duration"] < max_ipcw_time) & np.isfinite(pred_risk_h)
        sup_df = pred_df.loc[supported_mask].copy(); sup_df["pred_risk_h"] = pred_risk_h[supported_mask.to_numpy()]
        y_t = Surv.from_arrays(event=sup_df["event"].astype(bool).to_numpy(), time=sup_df["duration"].astype(float).to_numpy())
        try: td_auc = ipcw_auc(y_train_surv, y_t, sup_df["pred_risk_h"].to_numpy(), float(h))
        except: td_auc = float("nan")
        sec_rows.append({"horizon_week": int(h), "metric_name": "td_auc_ipcw", "metric_value": td_auc})
        cal_bin_rows.extend(calibration_bins_df(ev_df["pred_risk_h"].to_numpy(), ev_df["obs_h"].to_numpy(), ctx.calibration_bins, h).to_dict("records"))

    materialize_table(ctx.con, pd.DataFrame(support_rows), "ev_d04c_support_by_horizon")
    materialize_table(ctx.con, pd.DataFrame(sec_rows), "ev_d04c_secondary_metrics")
    materialize_table(ctx.con, pd.DataFrame(cal_bin_rows), "ev_d04c_calibration_bins")
    cal_summary = (pd.DataFrame(cal_bin_rows).assign(abs_err=lambda df: (df["mean_pred_risk"] - df["observed_rate"]).abs())
                   .groupby("horizon_week", as_index=False).agg(mean_ace=("abs_err", "mean"), n_bins=("bin_index", "count")))
    materialize_table(ctx.con, cal_summary, "ev_d04c_calibration_summary")

    test_pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test, "partial_hazard": ph_test})
    for h in ctx.benchmark_horizons:
        h_int = min(h, int(surv_idx.max()))
        if h_int not in surv_idx: h_int = int(surv_idx[surv_idx <= h_int].max())
        test_pred_df[f"pred_survival_{h}w"] = surv_wide.loc[h_int, user_ids_test].to_numpy(dtype=float)
        test_pred_df[f"pred_risk_{h}w"] = 1.0 - test_pred_df[f"pred_survival_{h}w"]
    materialize_table(ctx.con, test_pred_df, "ev_d04c_test_predictions")

    # ── Val-set predictions ───────────────────────────────────────────────────
    log_progress("3", "Generating val-set predictions (lp_d04c)")
    val_panel_raw = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p JOIN ev_val_ids v ON p.UserID = v.UserID"
    ).fetchdf()
    val_panel_raw[ID_COL] = val_panel_raw[ID_COL].astype(str)
    val_cp = build_counting_df(val_panel_raw, avail_feats, preprocessor, fit=False)
    user_ids_val = val_panel_raw[ID_COL].unique().astype(str)
    val_last = val_cp.sort_values([ID_COL, "stop"]).groupby(ID_COL, sort=False).last().reset_index()
    val_last_aligned = val_last.set_index(ID_COL).reindex(user_ids_val)
    ph_val = ctv_final.predict_partial_hazard(val_last_aligned[feat_col_names]).to_numpy(dtype=float).flatten()
    ph_val_clipped = np.clip(ph_val, 1e-6, 1e6)
    log_S_val = np.outer(log_S0, ph_val_clipped)
    surv_val_mat = np.clip(np.exp(log_S_val), 0.0, 1.0)
    surv_val_wide = pd.DataFrame(surv_val_mat, index=time_grid.astype(int), columns=pd.Index(user_ids_val))
    h_val = min(max(ctx.benchmark_horizons), int(surv_val_wide.index.max()))
    if h_val not in surv_val_wide.index: h_val = int(surv_val_wide.index.max())
    val_lp = 1.0 - surv_val_wide.loc[h_val, user_ids_val].to_numpy(dtype=float)
    val_pred_df = pd.DataFrame({"UserID": user_ids_val, "lp_d04c": val_lp})
    val_pred_path = ctx.models_dir / f"d04c_val_pred{_SPLIT}.parquet"
    val_pred_df.to_parquet(val_pred_path, index=False)
    print_artifact(f"d04c_val_pred{_SPLIT}", str(val_pred_path))

    model_path = ctx.models_dir / f"{MODEL_ID}_model.joblib"
    preproc_path = ctx.models_dir / f"{MODEL_ID}_preprocessor.joblib"
    joblib.dump(ctv_final, model_path); joblib.dump(preprocessor, preproc_path)
    print_artifact("model", str(model_path)); print_artifact("preprocessor", str(preproc_path))

    meta = {"stage": STAGE_ID, "script": SCRIPT_NAME, "run_timestamp": _ts(), "seed": ctx.seed,
            "model_family": "tv_cox_andersen_gill", "data_source": "ev_panel_weekly (counting-process)",
            "duration_col": DURATION_COL, "event_col": EVENT_COL,
            "time_varying_features": avail_feats,
            "best_penalizer": float(best["penalizer"]), "best_l1_ratio": float(best["l1_ratio"]),
            "best_val_ci": float(best["val_ci"]),
            "train_users": int(len(train_user)), "test_users": int(len(test_user)),
            "c_index": c_index, "ibs": ibs, "benchmark_horizons": ctx.benchmark_horizons}
    save_json(meta, ctx.metadata_dir / "ev_d04c_config.json")
    print_artifact("metadata", str(ctx.metadata_dir / "ev_d04c_config.json"))
    if _SPLIT:
        split_cfg = ctx.metadata_dir / f"ev_d04c_config{_SPLIT}.json"
        save_json(meta, split_cfg)
        print_artifact("metadata", str(split_cfg))
    log_progress("3", f"D04c complete — C-index={c_index:.4f}  IBS={ibs:.4f}")
    log_end("3")


def main() -> None:
    log_block("0", f"{STAGE_ID} — TV-Cox / Andersen-Gill counting-process Cox (Família A)")
    ctx = initialise_context()
    train_panel, test_panel, train_user, test_user, avail_feats = load_panel_splits(ctx)
    tune_fit_evaluate(ctx, train_panel, test_panel, train_user, test_user, avail_feats)
    ctx.con.close()
    log_block("FIN", f"{STAGE_ID} finished successfully — exit 0")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
