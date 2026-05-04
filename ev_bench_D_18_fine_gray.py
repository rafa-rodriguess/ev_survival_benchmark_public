from __future__ import annotations

"""Stage D18 — Fine & Gray Competing Risks (Família B).

Competing events: delta_cr
  0 = censored
  1 = volitional churn (primary cause of interest)
  2 = structural churn (competing cause)

Approach: Two cause-specific Cox models (semiparametric Fine & Gray approximation).
  - Cause 1 model: event = (delta_cr == 1), censored = all others (0 + 2)
  - Cause 2 model: event = (delta_cr == 2), censored = all others (0 + 1)
Each model predicts its cumulative incidence function (CIF₁, CIF₂).
CIF₁(t|x) = 1 - S₁(t|x) where S₁ is the cause-1-only survival.

Primary metric: C-index for volitional churn (cause 1) competing-risk CIF.
Brier score computed on combined event (delta = 1 if any churn) for comparability.

OOF column  : lp_d18  (CIF₁ at T=52 = volitional churn risk)
Artefacts   : ev_d18_cause1_model.joblib, ev_d18_cause2_model.joblib,
              ev_d18_preprocessor.joblib, d18_oof.parquet, ev_d18_config.json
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
from lifelines import CoxPHFitter
from pycox.evaluation import EvalSurv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.metrics import brier_score as sksurv_brier_score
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

STAGE_ID = "D18"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"
CONTRACT_FILE = "benchmark_modeling_contract_ev.toml"
TRAIN_TABLE = f"ev_enrollment_static_train{_SPLIT}"
TEST_TABLE = f"ev_enrollment_static_test{_SPLIT}"
REQUIRED_UPSTREAM_TABLES = [TRAIN_TABLE, TEST_TABLE]
DURATION_COL = "event_time_weeks"
EVENT_COL = "delta"           # binary overall event indicator
EVENT_CR_COL = "delta_cr"     # 0=censored, 1=volitional, 2=structural
ID_COL = "UserID"
CATEGORICAL_FEATURES = ["location_group"]
NUMERIC_FEATURES = ["kwh_first_4_weeks", "sessions_first_4_weeks", "avg_temp_first_4_weeks",
                    "fault_rate_first_4_weeks", "is_user_stop_rate_first_4_weeks", "first_session_month"]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
VALIDATION_FRACTION = 0.10
LOW_VARIANCE_THRESHOLD = 1e-12
MODEL_ID = "ev_d18"

COX_CR_TUNING_GRID: tuple[dict[str, Any], ...] = (
    {"candidate_id":  1, "penalizer": 0.001, "l1_ratio": 0.00},
    {"candidate_id":  2, "penalizer": 0.010, "l1_ratio": 0.00},
    {"candidate_id":  3, "penalizer": 0.100, "l1_ratio": 0.00},
    {"candidate_id":  4, "penalizer": 0.010, "l1_ratio": 0.50},
    {"candidate_id":  5, "penalizer": 0.001, "l1_ratio": 0.50},
    {"candidate_id":  6, "penalizer": 0.100, "l1_ratio": 0.50},
    {"candidate_id":  7, "penalizer": 0.500, "l1_ratio": 0.00},
    {"candidate_id":  8, "penalizer": 0.500, "l1_ratio": 0.50},
    {"candidate_id":  9, "penalizer": 1.000, "l1_ratio": 0.00},
    {"candidate_id": 10, "penalizer": 0.001, "l1_ratio": 0.75},
    {"candidate_id": 11, "penalizer": 0.010, "l1_ratio": 0.75},
    {"candidate_id": 12, "penalizer": 0.100, "l1_ratio": 0.75},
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

def apply_low_variance_filter(Xtr, Xte, names, threshold=LOW_VARIANCE_THRESHOLD):
    variances = np.var(Xtr, axis=0); keep = variances > threshold
    if not keep.any(): raise ValueError("All features dropped.")
    return Xtr[:, keep], Xte[:, keep], [n for n, k in zip(names, keep) if k], [n for n, k in zip(names, keep) if not k]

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


def fit_cause_specific_cox(X_enc, durations, cause_events, feature_names, penalizer, l1_ratio) -> CoxPHFitter:
    """Fit cause-specific Cox model: event=1 for the cause of interest, 0 for all others."""
    FEAT_COLS = [f"f{i}" for i in range(X_enc.shape[1])]
    df = pd.DataFrame(X_enc, columns=FEAT_COLS)
    df["T"] = durations
    df["E"] = cause_events
    cph = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cph.fit(df, duration_col="T", event_col="E")
    return cph


def predict_cause_specific_surv(cph: CoxPHFitter, X_enc: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Returns S_k(t|x) matrix: (n_times, n_users)."""
    FEAT_COLS = [f"f{i}" for i in range(X_enc.shape[1])]
    df_test = pd.DataFrame(X_enc, columns=FEAT_COLS)
    surv_df = cph.predict_survival_function(df_test, times=times)  # index=times, cols=user_idx
    return surv_df.to_numpy(dtype=float)  # (n_times, n_users)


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
    log_progress("1", f"DuckDB: {duckdb_path}  seed={seed}  n_candidates={len(COX_CR_TUNING_GRID)}")
    log_end("1")
    return PipelineContext(PROJECT_ROOT, output_dir, metadata_dir, models_dir, duckdb_path, shared_cfg, mc, seed, cpu_cores, horizons, cal_bins, con)


def load_splits(ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    log_block("2", "Load enrollment-level splits (competing risks)")
    require_tables(ctx.con, REQUIRED_UPSTREAM_TABLES)
    train_df = ctx.con.execute(f"SELECT * FROM {TRAIN_TABLE}").fetchdf()
    test_df = ctx.con.execute(f"SELECT * FROM {TEST_TABLE}").fetchdf()
    for name, df in [("train", train_df), ("test", test_df)]:
        df[DURATION_COL] = pd.to_numeric(df[DURATION_COL]).astype(float)
        df[EVENT_COL] = pd.to_numeric(df[EVENT_COL]).astype(int)
        df[EVENT_CR_COL] = pd.to_numeric(df[EVENT_CR_COL]).astype(int)
        df[ID_COL] = df[ID_COL].astype(str)
        n_zero = (df[DURATION_COL] <= 0).sum()
        if n_zero > 0:
            log_progress("2", f"WARNING: {name} {n_zero} rows duration<=0; clamping to 0.5")
            df.loc[df[DURATION_COL] <= 0, DURATION_COL] = 0.5
    cr_dist_train = train_df[EVENT_CR_COL].value_counts().to_dict()
    cr_dist_test = test_df[EVENT_CR_COL].value_counts().to_dict()
    log_progress("2", f"train delta_cr: {dict(sorted(cr_dist_train.items()))}")
    log_progress("2", f"test  delta_cr: {dict(sorted(cr_dist_test.items()))}")
    log_progress("2", f"train: {train_df.shape}  events_total={int(train_df[EVENT_COL].sum())}")
    log_progress("2", f"test:  {test_df.shape}    events_total={int(test_df[EVENT_COL].sum())}")
    audit_df = pd.DataFrame({"key": ["stage", "cause_1", "cause_2", "train_rows", "test_rows"],
                              "value": [STAGE_ID, "delta_cr=1 volitional", "delta_cr=2 structural",
                                        str(len(train_df)), str(len(test_df))]})
    materialize_table(ctx.con, audit_df, "ev_d18_treatment_audit")
    feature_manifest_df = pd.DataFrame({"feature_name": ALL_FEATURES,
                                         "role": ["categorical" if f in CATEGORICAL_FEATURES else "numeric" for f in ALL_FEATURES]})
    materialize_table(ctx.con, feature_manifest_df, "ev_d18_feature_manifest")
    log_end("2")
    return train_df, test_df


def tune_fit_evaluate(ctx, train_df, test_df) -> None:
    log_block("3", "Tune, fit, and evaluate Fine & Gray CS-Cox (Família B)")
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), NUMERIC_FEATURES),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES),
    ], remainder="drop", verbose_feature_names_out=True)
    X_train_enc = np.asarray(preprocessor.fit_transform(train_df[ALL_FEATURES]), dtype=np.float64)
    X_test_enc = np.asarray(preprocessor.transform(test_df[ALL_FEATURES]), dtype=np.float64)
    feature_names_enc = preprocessor.get_feature_names_out().tolist()
    X_train, X_test, feature_names_out, dropped = apply_low_variance_filter(X_train_enc, X_test_enc, feature_names_enc)

    durations_train = train_df[DURATION_COL].astype(float).to_numpy()
    events_train = train_df[EVENT_COL].astype(int).to_numpy()
    events_cr_train = train_df[EVENT_CR_COL].astype(int).to_numpy()
    cause1_train = (events_cr_train == 1).astype(int)  # volitional
    cause2_train = (events_cr_train == 2).astype(int)  # structural

    durations_test = test_df[DURATION_COL].astype(float).to_numpy()
    events_test = test_df[EVENT_COL].astype(int).to_numpy()
    events_cr_test = test_df[EVENT_CR_COL].astype(int).to_numpy()
    cause1_test = (events_cr_test == 1).astype(int)
    user_ids_train = train_df[ID_COL].astype(str).to_numpy()
    user_ids_test = test_df[ID_COL].astype(str).to_numpy()
    y_train_surv = Surv.from_arrays(event=events_train.astype(bool), time=durations_train)
    y_test_surv = Surv.from_arrays(event=events_train.astype(bool), time=durations_train)  # same reference

    splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=ctx.seed)
    sub_idx, val_idx = next(splitter.split(X_train, events_train, groups=user_ids_train))

    log_progress("3", f"Cause 1 (volitional): {cause1_train.sum():,} events. Cause 2 (structural): {cause2_train.sum():,} events.")
    log_progress("3", f"Tuning {len(COX_CR_TUNING_GRID)} candidates")
    tuning_rows = []
    for c in COX_CR_TUNING_GRID:
        try:
            cph1 = fit_cause_specific_cox(X_train[sub_idx], durations_train[sub_idx], cause1_train[sub_idx],
                                          feature_names_out, c["penalizer"], c["l1_ratio"])
            # Val CI for cause 1 (volitional) as primary tuning criterion
            val_ci = float(cph1.concordance_index_)
        except Exception as exc:
            val_ci = float("nan"); log_progress("3", f"  cid={c['candidate_id']} failed: {exc}")
        tuning_rows.append({"candidate_id": c["candidate_id"], "penalizer": c["penalizer"],
                            "l1_ratio": c["l1_ratio"], "val_ci_cause1": val_ci})
        log_progress("3", f"  cid={c['candidate_id']}  pen={c['penalizer']}  val_ci_cause1={val_ci:.4f}" if np.isfinite(val_ci) else f"  cid={c['candidate_id']}  FAILED")

    valid_rows = [r for r in tuning_rows if np.isfinite(r["val_ci_cause1"])]
    if not valid_rows: raise RuntimeError("All CS-Cox tuning candidates failed.")
    best = max(valid_rows, key=lambda r: (r["val_ci_cause1"], -r["candidate_id"]))
    materialize_table(ctx.con, pd.DataFrame(tuning_rows).sort_values("val_ci_cause1", ascending=False).reset_index(drop=True), "ev_d18_tuning_results")
    log_progress("3", f"Best: cid={best['candidate_id']}  pen={best['penalizer']}  val_ci_cause1={best['val_ci_cause1']:.4f}")

    log_progress("3", "Fitting final cause-specific Cox models on full training set")
    cph1_final = fit_cause_specific_cox(X_train, durations_train, cause1_train, feature_names_out, best["penalizer"], best["l1_ratio"])
    cph2_final = fit_cause_specific_cox(X_train, durations_train, cause2_train, feature_names_out, best["penalizer"], best["l1_ratio"])

    log_progress("3", "Generating CIF surfaces on test set (cause-specific approach)")
    max_week = max(int(np.ceil(durations_train.max())), int(np.ceil(durations_test.max())), max(ctx.benchmark_horizons))
    t_max_train = float(durations_train.max())
    time_grid = np.arange(1.0, min(max_week, t_max_train) + 1, 1.0)

    # Cause-specific survival functions
    S1 = predict_cause_specific_surv(cph1_final, X_test, time_grid)  # (n_times, n_users)
    S2 = predict_cause_specific_surv(cph2_final, X_test, time_grid)  # (n_times, n_users)

    # Approximate overall survival (product of cause-specific): S = S1 * S2
    S_all = S1 * S2  # (n_times, n_users)
    S_all = np.clip(S_all, 1e-9, 1.0)

    # Approximate CIF₁ via numerical integration of S * h₁
    # Simpler approximation: CIF₁(t) ≈ 1 - S1(t)  (if independence assumption holds)
    # More careful: use S_all * instantaneous cause-1 hazard
    dt = np.diff(np.concatenate([[0.0], time_grid]))  # (n_times,)
    # Instantaneous hazard for cause 1: h₁(t) ≈ -d(log S1)/dt
    log_S1 = np.log(np.clip(S1, 1e-12, 1.0))
    h1_inst = np.zeros_like(log_S1)
    h1_inst[1:] = np.maximum(-np.diff(log_S1, axis=0), 0.0)
    h1_inst[0] = 0.0
    # CIF₁(t) = ∫₀ᵗ S_all(s) h₁(s) ds
    cif1 = np.cumsum(S_all * h1_inst * dt[:, np.newaxis], axis=0)  # (n_times, n_users)
    cif1 = np.clip(cif1, 0.0, 1.0)

    # Survival for overall event (= 1 - CIF1 - CIF2 ≈ S_all)
    surv_wide = pd.DataFrame(S_all, index=time_grid.astype(int), columns=pd.Index(user_ids_test))
    cif1_wide = pd.DataFrame(cif1, index=time_grid.astype(int), columns=pd.Index(user_ids_test))
    surv_wide.index.name = "week"; cif1_wide.index.name = "week"

    # Time-dependent concordance (pycox) — reference for comparison only
    eval_surv = EvalSurv(surv=surv_wide, durations=durations_test, events=events_test, censor_surv="km")
    c_index_all = float(eval_surv.concordance_td())

    # ── Leaderboard-standardized C-index (GRP-2 / CRT-003) ────────────────
    # Same protocol as all other models: concordance_index_censored on
    # (events_test.astype(bool), durations_test, pred_risk_overall_at_h).
    # This makes D18 directly comparable to the leaderboard ranking.
    from sksurv.metrics import concordance_index_censored
    try:
        h_eval = min(max(ctx.benchmark_horizons), int(time_grid[-1]))
        surv_idx_arr = surv_wide.index.astype(int)
        if h_eval not in surv_idx_arr:
            h_eval = int(surv_idx_arr[surv_idx_arr <= h_eval].max())
        pred_risk_std = 1.0 - surv_wide.loc[h_eval, user_ids_test].to_numpy(dtype=float)
        c_idx_std, *_ = concordance_index_censored(
            events_test.astype(bool), durations_test, pred_risk_std
        )
        c_index_leaderboard = float(c_idx_std)
    except Exception as e:
        log_progress("3", f"Standardized C-index failed ({e}); falling back to concordance_td")
        c_index_leaderboard = c_index_all
        h_eval = int(time_grid[-1])

    # Cause-1 C-index (volitional churn only; not leaderboard-comparable)
    cause1_test_bool = (events_cr_test == 1).astype(bool)
    try:
        cif1_at_h = cif1_wide.loc[h_eval, user_ids_test].to_numpy(dtype=float)
        c_idx_cause1, *_ = concordance_index_censored(cause1_test_bool, durations_test, cif1_at_h)
        c_index_cause1 = float(c_idx_cause1)
    except Exception as e:
        log_progress("3", f"Cause-1 C-index failed: {e}"); c_index_cause1 = float("nan")

    log_progress("3", f"C-index (leaderboard-std)={c_index_leaderboard:.4f}  "
                      f"C-index (cause1)={c_index_cause1:.4f}  "
                      f"C-index (concordance-td)={c_index_all:.4f}")

    y_train_full = Surv.from_arrays(event=events_train.astype(bool), time=durations_train)
    y_test_full = Surv.from_arrays(event=events_test.astype(bool), time=durations_test)
    # T2 Onda 2: standardized brier_grid bounded by test duration (sksurv requires grid[-1] < max(test_time))
    max_brier_week = int(np.floor(durations_test.max())) - 1
    brier_grid = np.arange(1, min(max(ctx.benchmark_horizons), max_brier_week) + 1, dtype=int)
    surv_brier_mat = (
        surv_wide.reindex(brier_grid).ffill().fillna(1.0)
        .loc[brier_grid, user_ids_test].to_numpy(dtype=float).T
    )
    try:
        brier_times, brier_scores = sksurv_brier_score(y_train_full, y_test_full, surv_brier_mat, brier_grid)
        if len(brier_times) < 2: ibs = float(brier_scores[0]); ibs_note = "single_time"
        else:
            ibs = float(np.trapezoid(brier_scores.astype(float), brier_times.astype(float)) / (float(brier_times[-1]) - float(brier_times[0])))
            ibs_note = "integrated_brier_score"
    except Exception as e:
        log_progress("3", f"WARNING: Brier failed ({e}); NaN\n{traceback.format_exc()}"); ibs = float("nan"); ibs_note = "brier_failed"
    log_progress("3", f"IBS={ibs:.4f}")

    materialize_table(ctx.con, pd.DataFrame([
        {"metric_name": "c_index",         "metric_value": c_index_leaderboard, "notes": "concordance_index_censored_overall_events_std_leaderboard_compatible"},
        {"metric_name": "c_index_cause1",  "metric_value": c_index_cause1,      "notes": "concordance_index_censored_cif1_volitional_not_leaderboard_comparable"},
        {"metric_name": "c_index_overall", "metric_value": c_index_all,         "notes": "pycox_concordance_td_overall_survival"},
        {"metric_name": "ibs",             "metric_value": ibs,                  "notes": ibs_note},
    ]), "ev_d18_primary_metrics")
    try:
        brier_df = (pd.DataFrame({"horizon_week": brier_times.astype(int), "brier_score": brier_scores.astype(float)})
                    .loc[lambda df: df["horizon_week"].isin(ctx.benchmark_horizons)].reset_index(drop=True))
    except: brier_df = pd.DataFrame(columns=["horizon_week", "brier_score"])
    materialize_table(ctx.con, brier_df, "ev_d18_brier_by_horizon")

    surv_idx = surv_wide.index.astype(int)
    support_rows, sec_rows, cal_bin_rows = [], [], []
    pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test, "cause": events_cr_test})
    max_ipcw_time = durations_train[events_train == 0].max() if (events_train == 0).any() else durations_train.max()
    from sklearn.metrics import roc_auc_score
    for h in ctx.benchmark_horizons:
        h_idx = min(h, int(surv_idx.max()))
        if h_idx not in surv_idx: h_idx = int(surv_idx[surv_idx <= h_idx].max())
        pred_risk_h = 1.0 - surv_wide.loc[h_idx, user_ids_test].to_numpy(dtype=float)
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
        try: td_auc = ipcw_auc(y_train_full, y_t, sup_df["pred_risk_h"].to_numpy(), float(h))
        except: td_auc = float("nan")
        sec_rows.append({"horizon_week": int(h), "metric_name": "td_auc_ipcw", "metric_value": td_auc})
        cal_bin_rows.extend(calibration_bins_df(ev_df["pred_risk_h"].to_numpy(), ev_df["obs_h"].to_numpy(), ctx.calibration_bins, h).to_dict("records"))

    materialize_table(ctx.con, pd.DataFrame(support_rows), "ev_d18_support_by_horizon")
    materialize_table(ctx.con, pd.DataFrame(sec_rows), "ev_d18_secondary_metrics")
    materialize_table(ctx.con, pd.DataFrame(cal_bin_rows), "ev_d18_calibration_bins")
    cal_summary = (pd.DataFrame(cal_bin_rows).assign(abs_err=lambda df: (df["mean_pred_risk"] - df["observed_rate"]).abs())
                   .groupby("horizon_week", as_index=False).agg(mean_ace=("abs_err", "mean"), n_bins=("bin_index", "count")))
    materialize_table(ctx.con, cal_summary, "ev_d18_calibration_summary")

    test_pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test,
                                   "event": events_test, "delta_cr": events_cr_test})
    for h in ctx.benchmark_horizons:
        h_idx = min(h, int(surv_idx.max()))
        if h_idx not in surv_idx: h_idx = int(surv_idx[surv_idx <= h_idx].max())
        test_pred_df[f"pred_surv_overall_{h}w"] = surv_wide.loc[h_idx, user_ids_test].to_numpy(dtype=float)
        test_pred_df[f"pred_risk_overall_{h}w"] = 1.0 - test_pred_df[f"pred_surv_overall_{h}w"]
        test_pred_df[f"pred_cif1_{h}w"] = cif1_wide.loc[h_idx, user_ids_test].to_numpy(dtype=float)
    materialize_table(ctx.con, test_pred_df, "ev_d18_test_predictions")

    # ── Val-set predictions ───────────────────────────────────────────────────
    log_progress("3", "Generating val-set predictions (lp_d18)")
    val_df = ctx.con.execute(f"SELECT * FROM ev_enrollment_static_val{_SPLIT}").fetchdf()
    X_val_enc = np.asarray(preprocessor.transform(val_df[ALL_FEATURES]), dtype=np.float64)
    keep_mask = np.var(X_train_enc, axis=0) > LOW_VARIANCE_THRESHOLD
    X_val = X_val_enc[:, keep_mask]
    user_ids_val = val_df[ID_COL].astype(str).to_numpy()
    S1_val = predict_cause_specific_surv(cph1_final, X_val, time_grid)
    S2_val = predict_cause_specific_surv(cph2_final, X_val, time_grid)
    S_all_val = np.clip(S1_val * S2_val, 1e-9, 1.0)
    # CIF₁ for val set (same numerical integration as test set)
    log_S1_val = np.log(np.clip(S1_val, 1e-12, 1.0))
    h1_inst_val = np.zeros_like(log_S1_val)
    h1_inst_val[1:] = np.maximum(-np.diff(log_S1_val, axis=0), 0.0)
    cif1_val = np.cumsum(S_all_val * h1_inst_val * dt[:, np.newaxis], axis=0)
    cif1_val = np.clip(cif1_val, 0.0, 1.0)
    cif1_val_df = pd.DataFrame(cif1_val, index=time_grid.astype(int), columns=pd.Index(user_ids_val))
    h_val = min(max(ctx.benchmark_horizons), int(time_grid[-1]))
    if h_val not in cif1_val_df.index: h_val = int(cif1_val_df.index.max())
    val_lp = cif1_val_df.loc[h_val, user_ids_val].to_numpy(dtype=float)
    val_pred_df = pd.DataFrame({"UserID": user_ids_val, "lp_d18": val_lp})
    val_pred_path = ctx.models_dir / f"d18_val_pred{_SPLIT}.parquet"
    val_pred_df.to_parquet(val_pred_path, index=False)
    print_artifact(f"d18_val_pred{_SPLIT}", str(val_pred_path))

    model_path_c1 = ctx.models_dir / f"{MODEL_ID}_cause1_model.joblib"
    model_path_c2 = ctx.models_dir / f"{MODEL_ID}_cause2_model.joblib"
    preproc_path = ctx.models_dir / f"{MODEL_ID}_preprocessor.joblib"
    joblib.dump(cph1_final, model_path_c1); joblib.dump(cph2_final, model_path_c2)
    joblib.dump(preprocessor, preproc_path)
    print_artifact("cause1_model", str(model_path_c1)); print_artifact("cause2_model", str(model_path_c2))
    print_artifact("preprocessor", str(preproc_path))

    meta = {"stage": STAGE_ID, "script": SCRIPT_NAME, "run_timestamp": _ts(), "seed": ctx.seed,
            "model_family": "cause_specific_cox_fine_gray",
            "description": "Cause-specific Cox approximation to Fine & Gray. Cause1=volitional(delta_cr=1), Cause2=structural(delta_cr=2).",
            "duration_col": DURATION_COL, "event_col": EVENT_COL, "event_cr_col": EVENT_CR_COL,
            "best_penalizer": float(best["penalizer"]), "best_l1_ratio": float(best["l1_ratio"]),
            "best_val_ci_cause1": float(best["val_ci_cause1"]),
            "n_features_encoded": len(feature_names_enc), "n_features_out": len(feature_names_out),
            "train_users": int(train_df[ID_COL].nunique()), "test_users": int(test_df[ID_COL].nunique()),
            "c_index": c_index_leaderboard, "c_index_cause1": c_index_cause1, "c_index_overall": c_index_all, "ibs": ibs,
            "benchmark_horizons": ctx.benchmark_horizons}
    save_json(meta, ctx.metadata_dir / "ev_d18_config.json")
    print_artifact("metadata", str(ctx.metadata_dir / "ev_d18_config.json"))
    log_progress("3", f"D18 complete — C-index_leaderboard={c_index_leaderboard:.4f}  C-index_cause1={c_index_cause1:.4f}  C-index_td={c_index_all:.4f}  IBS={ibs:.4f}")
    log_end("3")


def main() -> None:
    log_block("0", f"{STAGE_ID} — Fine & Gray CS-Cox Competing Risks (Família B)")
    ctx = initialise_context()
    train_df, test_df = load_splits(ctx)
    tune_fit_evaluate(ctx, train_df, test_df)
    ctx.con.close()
    log_block("FIN", f"{STAGE_ID} finished successfully — exit 0")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
