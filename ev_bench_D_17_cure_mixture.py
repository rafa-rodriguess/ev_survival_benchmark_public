from __future__ import annotations

"""Stage D17 — Parametric Cure Mixture Model (Família B).

Two-component mixture: a logistic cure fraction π(x) and a Weibull
distribution for the susceptibles S*(t|x). The unconditional survival
is S(t|x) = π(x) + (1 - π(x)) * S*(t|x).

We implement this using a custom EM-inspired approach:
1. Fit logistic regression for cure fraction π(x) on long-term survivors
2. Fit Weibull AFT on events only via lifelines WeibullAFTFitter
3. Combine into mixture survival function

OOF column  : lp_d17  (1 - S(52) risk score)
Artefacts   : ev_d17_cure_model.joblib, ev_d17_preprocessor.joblib,
              d17_oof.parquet, ev_d17_config.json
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
from lifelines import KaplanMeierFitter, WeibullAFTFitter
from pycox.evaluation import EvalSurv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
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

STAGE_ID = "D17"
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
NUMERIC_FEATURES = ["kwh_first_4_weeks", "sessions_first_4_weeks", "avg_temp_first_4_weeks",
                    "fault_rate_first_4_weeks", "is_user_stop_rate_first_4_weeks", "first_session_month"]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
VALIDATION_FRACTION = 0.10
LOW_VARIANCE_THRESHOLD = 1e-12
MODEL_ID = "ev_d17"
KM_PLATEAU_THRESHOLD = 0.05  # If KM(max_t) > threshold, cure fraction model is justified

CURE_TUNING_GRID: tuple[dict[str, Any], ...] = (
    {"candidate_id":  1, "penalizer": 0.001, "logit_C": 1.0},
    {"candidate_id":  2, "penalizer": 0.010, "logit_C": 1.0},
    {"candidate_id":  3, "penalizer": 0.100, "logit_C": 0.1},
    {"candidate_id":  4, "penalizer": 0.010, "logit_C": 0.1},
    {"candidate_id":  5, "penalizer": 0.001, "logit_C": 0.1},
    {"candidate_id":  6, "penalizer": 0.100, "logit_C": 1.0},
    {"candidate_id":  7, "penalizer": 0.500, "logit_C": 1.0},
    {"candidate_id":  8, "penalizer": 0.500, "logit_C": 0.1},
    {"candidate_id":  9, "penalizer": 0.001, "logit_C": 0.5},
    {"candidate_id": 10, "penalizer": 0.010, "logit_C": 0.5},
    {"candidate_id": 11, "penalizer": 0.100, "logit_C": 0.5},
    {"candidate_id": 12, "penalizer": 1.000, "logit_C": 1.0},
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


def compute_mixture_surv(pi_susceptible: np.ndarray, weibull_surv_mat: np.ndarray) -> np.ndarray:
    """Mixture survival: S(t|x) = (1-pi_susceptible) + pi_susceptible * S_weibull(t|x).
    
    Args:
        pi_susceptible: (n_users,) — fraction who are susceptible (will eventually churn).
        weibull_surv_mat: (n_times, n_users) — Weibull survival matrix for susceptibles.
    Returns:
        (n_times, n_users) mixture survival matrix.
    """
    cure_fraction = 1.0 - pi_susceptible  # (n_users,) — fraction who are cured
    return cure_fraction[np.newaxis, :] + pi_susceptible[np.newaxis, :] * weibull_surv_mat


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
    log_progress("1", f"DuckDB: {duckdb_path}  seed={seed}  n_candidates={len(CURE_TUNING_GRID)}")
    log_end("1")
    return PipelineContext(PROJECT_ROOT, output_dir, metadata_dir, models_dir, duckdb_path, shared_cfg, mc, seed, cpu_cores, horizons, cal_bins, con)


def load_splits(ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    log_block("2", "Load enrollment-level splits")
    require_tables(ctx.con, REQUIRED_UPSTREAM_TABLES)
    train_df = ctx.con.execute(f"SELECT * FROM {TRAIN_TABLE}").fetchdf()
    test_df = ctx.con.execute(f"SELECT * FROM {TEST_TABLE}").fetchdf()
    for name, df in [("train", train_df), ("test", test_df)]:
        df[DURATION_COL] = pd.to_numeric(df[DURATION_COL]).astype(float)
        df[EVENT_COL] = pd.to_numeric(df[EVENT_COL]).astype(int)
        df[ID_COL] = df[ID_COL].astype(str)
        n_zero = (df[DURATION_COL] <= 0).sum()
        if n_zero > 0:
            log_progress("2", f"WARNING: {name} {n_zero} rows duration<=0; clamping to 0.5")
            df.loc[df[DURATION_COL] <= 0, DURATION_COL] = 0.5
    log_progress("2", f"train: {train_df.shape}  users={train_df[ID_COL].nunique():,}  events={int(train_df[EVENT_COL].sum())}")
    log_progress("2", f"test:  {test_df.shape}    users={test_df[ID_COL].nunique():,}  events={int(test_df[EVENT_COL].sum())}")

    # Check KM plateau — model is most appropriate when S(T_max) > KM_PLATEAU_THRESHOLD
    kmf = KaplanMeierFitter()
    kmf.fit(train_df[DURATION_COL], train_df[EVENT_COL])
    km_max = float(kmf.survival_function_at_times([float(train_df[DURATION_COL].max())]).values[0])
    log_progress("2", f"KM plateau at T_max: S(T_max)={km_max:.4f}  (threshold={KM_PLATEAU_THRESHOLD})")
    if km_max < KM_PLATEAU_THRESHOLD:
        log_progress("2", f"WARNING: KM plateau S(T_max)={km_max:.4f} < {KM_PLATEAU_THRESHOLD}. Cure fraction may be minimal.")
    else:
        log_progress("2", f"INFO: KM plateau S(T_max)={km_max:.4f} ≥ {KM_PLATEAU_THRESHOLD}. Cure fraction model supported.")

    audit_df = pd.DataFrame({"key": ["stage", "train_rows", "train_events", "test_rows", "test_events", "km_plateau"],
                              "value": [STAGE_ID, str(len(train_df)), str(int(train_df[EVENT_COL].sum())),
                                        str(len(test_df)), str(int(test_df[EVENT_COL].sum())), f"{km_max:.4f}"]})
    materialize_table(ctx.con, audit_df, "ev_d17_treatment_audit")
    feature_manifest_df = pd.DataFrame({"feature_name": ALL_FEATURES,
                                         "role": ["categorical" if f in CATEGORICAL_FEATURES else "numeric" for f in ALL_FEATURES]})
    materialize_table(ctx.con, feature_manifest_df, "ev_d17_feature_manifest")
    log_end("2")
    return train_df, test_df


def tune_fit_evaluate(ctx, train_df, test_df) -> None:
    log_block("3", "Tune, fit, and evaluate Cure Mixture Model (Família B)")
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
    durations_test = test_df[DURATION_COL].astype(float).to_numpy()
    events_test = test_df[EVENT_COL].astype(int).to_numpy()
    user_ids_train = train_df[ID_COL].astype(str).to_numpy()
    user_ids_test = test_df[ID_COL].astype(str).to_numpy()
    y_train_surv = Surv.from_arrays(event=events_train.astype(bool), time=durations_train)
    y_test_surv = Surv.from_arrays(event=events_test.astype(bool), time=durations_test)

    splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=ctx.seed)
    sub_idx, val_idx = next(splitter.split(X_train, events_train, groups=user_ids_train))

    # Label for cure logistic model: 1 = susceptible (churned), 0 = censored (potential cure)
    susceptible_train = events_train.copy()

    log_progress("3", f"Tuning {len(CURE_TUNING_GRID)} candidates  events={events_train.sum():,}  censored={int((events_train==0).sum()):,}")
    tuning_rows = []
    for c in CURE_TUNING_GRID:
        try:
            # 1) Logistic for cure fraction (susceptible vs. cured)
            logit = LogisticRegression(C=c["logit_C"], max_iter=500, random_state=ctx.seed)
            logit.fit(X_train[sub_idx], susceptible_train[sub_idx])
            pi_susceptible_val = logit.predict_proba(X_train[val_idx])[:, 1]

            # 2) Weibull AFT for susceptibles only
            events_sub = events_train[sub_idx]
            dur_sub = durations_train[sub_idx]
            # Fit on all sub data (not just events) — AFT handles censored data
            feat_df_sub = pd.DataFrame(X_train[sub_idx], columns=feature_names_out)
            feat_df_sub[DURATION_COL] = dur_sub
            feat_df_sub[EVENT_COL] = events_sub
            weibull = WeibullAFTFitter(penalizer=c["penalizer"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                weibull.fit(feat_df_sub, duration_col=DURATION_COL, event_col=EVENT_COL)

            # Predict survival at single horizon for CI approximation
            feat_df_val = pd.DataFrame(X_train[val_idx], columns=feature_names_out)
            feat_df_val[DURATION_COL] = durations_train[val_idx]
            feat_df_val[EVENT_COL] = events_train[val_idx]
            times_val = np.array([max(ctx.benchmark_horizons)], dtype=float)
            surv_weibull_val = weibull.predict_survival_function(feat_df_val, times=times_val).to_numpy()  # (n_times, n_users)
            # mixture S(t|x)
            mixture_surv_val = (1.0 - pi_susceptible_val)[np.newaxis, :] + pi_susceptible_val[np.newaxis, :] * surv_weibull_val
            risk_val = 1.0 - mixture_surv_val[0]  # (n_users,)
            from sksurv.metrics import concordance_index_ipcw
            y_sub_surv = Surv.from_arrays(event=events_train[sub_idx].astype(bool), time=durations_train[sub_idx])
            y_val_surv = Surv.from_arrays(event=events_train[val_idx].astype(bool), time=durations_train[val_idx])
            try:
                max_t = float(min(durations_train[sub_idx].max(), durations_train[val_idx].max())) - 1.0
                ci, *_ = concordance_index_ipcw(y_sub_surv, y_val_surv, risk_val, tau=max_t)
                ci = float(ci)
            except Exception:
                # Fallback: simple concordance
                from sksurv.metrics import concordance_index_censored
                c_idx = concordance_index_censored(events_train[val_idx].astype(bool), durations_train[val_idx], -risk_val)
                ci = float(c_idx[0])
        except Exception as exc:
            ci = float("nan"); log_progress("3", f"  cid={c['candidate_id']} failed: {exc}")
        tuning_rows.append({"candidate_id": c["candidate_id"], "penalizer": c["penalizer"],
                            "logit_C": c["logit_C"], "val_ci": ci})
        log_progress("3", f"  cid={c['candidate_id']}  pen={c['penalizer']}  logit_C={c['logit_C']}  val_ci={ci:.4f}" if np.isfinite(ci) else f"  cid={c['candidate_id']}  FAILED")

    valid_rows = [r for r in tuning_rows if np.isfinite(r["val_ci"])]
    if not valid_rows: raise RuntimeError("All cure mixture candidates failed.")
    best = max(valid_rows, key=lambda r: (r["val_ci"], -r["candidate_id"]))
    materialize_table(ctx.con, pd.DataFrame(tuning_rows).sort_values("val_ci", ascending=False).reset_index(drop=True), "ev_d17_tuning_results")
    log_progress("3", f"Best: cid={best['candidate_id']}  pen={best['penalizer']}  logit_C={best['logit_C']}  val_ci={best['val_ci']:.4f}")

    log_progress("3", "Fitting final cure mixture on full training set")
    logit_final = LogisticRegression(C=best["logit_C"], max_iter=500, random_state=ctx.seed)
    logit_final.fit(X_train, susceptible_train)

    feat_df_full = pd.DataFrame(X_train, columns=feature_names_out)
    feat_df_full[DURATION_COL] = durations_train
    feat_df_full[EVENT_COL] = events_train
    weibull_final = WeibullAFTFitter(penalizer=best["penalizer"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weibull_final.fit(feat_df_full, duration_col=DURATION_COL, event_col=EVENT_COL)

    log_progress("3", "Generating survival surface on test set")
    pi_susceptible_test = logit_final.predict_proba(X_test)[:, 1]
    feat_df_test = pd.DataFrame(X_test, columns=feature_names_out)
    feat_df_test[DURATION_COL] = durations_test
    feat_df_test[EVENT_COL] = events_test

    max_week = max(int(np.ceil(durations_train.max())), int(np.ceil(durations_test.max())), max(ctx.benchmark_horizons))
    t_max_train = float(durations_train.max())
    time_grid = np.arange(1.0, min(max_week, t_max_train) + 1, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        surv_weibull_test = weibull_final.predict_survival_function(feat_df_test, times=time_grid).to_numpy(dtype=float)  # (n_times, n_users)
    surv_mixture = compute_mixture_surv(pi_susceptible_test, surv_weibull_test)  # (n_times, n_users)
    surv_mixture = np.clip(surv_mixture, 0.0, 1.0)

    surv_wide = pd.DataFrame(surv_mixture, index=time_grid.astype(int), columns=pd.Index(user_ids_test))
    surv_wide.index.name = "week"

    eval_surv = EvalSurv(surv=surv_wide, durations=durations_test, events=events_test, censor_surv="km")
    c_index = float(eval_surv.concordance_td())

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

    materialize_table(ctx.con, pd.DataFrame([{"metric_name": "c_index", "metric_value": c_index, "notes": "pycox_concordance_td"},
                                              {"metric_name": "ibs", "metric_value": ibs, "notes": ibs_note}]), "ev_d17_primary_metrics")
    try:
        brier_df = (pd.DataFrame({"horizon_week": brier_times.astype(int), "brier_score": brier_scores.astype(float)})
                    .loc[lambda df: df["horizon_week"].isin(ctx.benchmark_horizons)].reset_index(drop=True))
    except: brier_df = pd.DataFrame(columns=["horizon_week", "brier_score"])
    materialize_table(ctx.con, brier_df, "ev_d17_brier_by_horizon")

    support_rows, sec_rows, cal_bin_rows = [], [], []
    pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test})
    max_ipcw_time = durations_train[events_train == 0].max() if (events_train == 0).any() else durations_train.max()
    from sklearn.metrics import roc_auc_score
    surv_idx = surv_wide.index.astype(float)
    for h in ctx.benchmark_horizons:
        h_int = min(h, int(surv_idx.max()))
        if h_int not in surv_wide.index:
            h_int = int(surv_idx[surv_idx <= h].max()) if len(surv_idx[surv_idx <= h]) > 0 else int(surv_idx.min())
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

    materialize_table(ctx.con, pd.DataFrame(support_rows), "ev_d17_support_by_horizon")
    materialize_table(ctx.con, pd.DataFrame(sec_rows), "ev_d17_secondary_metrics")
    materialize_table(ctx.con, pd.DataFrame(cal_bin_rows), "ev_d17_calibration_bins")
    cal_summary = (pd.DataFrame(cal_bin_rows).assign(abs_err=lambda df: (df["mean_pred_risk"] - df["observed_rate"]).abs())
                   .groupby("horizon_week", as_index=False).agg(mean_ace=("abs_err", "mean"), n_bins=("bin_index", "count")))
    materialize_table(ctx.con, cal_summary, "ev_d17_calibration_summary")

    test_pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test,
                                   "pi_susceptible": pi_susceptible_test})
    for h in ctx.benchmark_horizons:
        h_int = min(h, int(surv_idx.max()))
        if h_int not in surv_wide.index:
            h_int = int(surv_idx[surv_idx <= h].max()) if len(surv_idx[surv_idx <= h]) > 0 else int(surv_idx.min())
        test_pred_df[f"pred_survival_{h}w"] = surv_wide.loc[h_int, user_ids_test].to_numpy(dtype=float)
        test_pred_df[f"pred_risk_{h}w"] = 1.0 - test_pred_df[f"pred_survival_{h}w"]
    materialize_table(ctx.con, test_pred_df, "ev_d17_test_predictions")

    # ── Val-set predictions ────────────────────────────────────────────
    log_progress("3", "Generating val-set predictions (lp_d17)")
    val_df = ctx.con.execute(f"SELECT * FROM ev_enrollment_static_val{_SPLIT}").fetchdf()
    user_ids_val = val_df[ID_COL].astype(str).to_numpy()
    X_val_enc = np.asarray(preprocessor.transform(val_df[ALL_FEATURES]), dtype=np.float64)
    keep_mask = np.var(X_train_enc, axis=0) > LOW_VARIANCE_THRESHOLD
    X_val = X_val_enc[:, keep_mask]
    pi_susceptible_val = logit_final.predict_proba(X_val)[:, 1]
    feat_df_val = pd.DataFrame(X_val, columns=feature_names_out)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        surv_weibull_val = weibull_final.predict_survival_function(feat_df_val, times=time_grid).to_numpy(dtype=float)
    surv_mixture_val = compute_mixture_surv(pi_susceptible_val, surv_weibull_val)
    surv_mixture_val = np.clip(surv_mixture_val, 0.0, 1.0)
    surv_val_wide = pd.DataFrame(surv_mixture_val, index=time_grid.astype(int), columns=pd.Index(user_ids_val))
    surv_val_wide.index.name = "week"
    surv_idx_val = surv_val_wide.index.astype(float)
    h_val = min(max(ctx.benchmark_horizons), int(surv_idx_val.max()))
    if h_val not in surv_val_wide.index: h_val = int(surv_idx_val.max())
    val_risk = 1.0 - surv_val_wide.loc[h_val, user_ids_val].to_numpy(dtype=float)
    val_pred_df = pd.DataFrame({"UserID": user_ids_val, "lp_d17": val_risk})
    val_pred_path = ctx.models_dir / f"d17_val_pred{_SPLIT}.parquet"
    val_pred_df.to_parquet(val_pred_path, index=False)
    print_artifact(f"d17_val_pred{_SPLIT}", str(val_pred_path))

    cure_model = {"logit": logit_final, "weibull": weibull_final}
    model_path = ctx.models_dir / f"{MODEL_ID}_cure_model.joblib"
    preproc_path = ctx.models_dir / f"{MODEL_ID}_preprocessor.joblib"
    joblib.dump(cure_model, model_path); joblib.dump(preprocessor, preproc_path)
    print_artifact("cure_model", str(model_path)); print_artifact("preprocessor", str(preproc_path))

    meta = {"stage": STAGE_ID, "script": SCRIPT_NAME, "run_timestamp": _ts(), "seed": ctx.seed,
            "model_family": "parametric_cure_mixture",
            "description": "Logistic cure fraction + Weibull AFT for susceptibles. S(t|x) = (1-pi) + pi*S_weibull(t|x).",
            "duration_col": DURATION_COL, "event_col": EVENT_COL,
            "best_penalizer": float(best["penalizer"]), "best_logit_C": float(best["logit_C"]),
            "best_val_ci": float(best["val_ci"]),
            "n_features_encoded": len(feature_names_enc), "n_features_out": len(feature_names_out),
            "train_users": int(train_df[ID_COL].nunique()), "test_users": int(test_df[ID_COL].nunique()),
            "c_index": c_index, "ibs": ibs, "benchmark_horizons": ctx.benchmark_horizons}
    save_json(meta, ctx.metadata_dir / "ev_d17_config.json")
    print_artifact("metadata", str(ctx.metadata_dir / "ev_d17_config.json"))
    log_progress("3", f"D17 complete — C-index={c_index:.4f}  IBS={ibs:.4f}")
    log_end("3")


def main() -> None:
    log_block("0", f"{STAGE_ID} — Parametric Cure Mixture (Família B)")
    ctx = initialise_context()
    train_df, test_df = load_splits(ctx)
    tune_fit_evaluate(ctx, train_df, test_df)
    ctx.con.close()
    log_block("FIN", f"{STAGE_ID} finished successfully — exit 0")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
