from __future__ import annotations

"""Stage D13 — XGBoost AFT (Família B — Tree).

XGBoost with objective='survival:aft' on enrollment-level features.
Predicts log(T) location parameter per user; survival S(t) computed
via logistic or normal distribution: S(t) = P(T > t).

OOF column  : lp_d13  (1 - S(52) risk score)
Artefacts   : ev_d13_model.joblib, ev_d13_preprocessor.joblib,
              d13_oof.parquet, ev_d13_config.json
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
import xgboost as xgb
from pycox.evaluation import EvalSurv
from scipy.stats import logistic as scipy_logistic
from scipy.stats import norm as scipy_norm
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

STAGE_ID = "D13"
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
MODEL_ID = "ev_d13"

XGB_AFT_TUNING_GRID: tuple[dict[str, Any], ...] = (
    {"candidate_id":  1, "n_estimators": 200, "learning_rate": 0.10, "max_depth": 4,
     "aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 1.0},
    {"candidate_id":  2, "n_estimators": 300, "learning_rate": 0.05, "max_depth": 4,
     "aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 1.5},
    {"candidate_id":  3, "n_estimators": 200, "learning_rate": 0.10, "max_depth": 4,
     "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.0},
    {"candidate_id":  4, "n_estimators": 300, "learning_rate": 0.05, "max_depth": 3,
     "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.5},
    {"candidate_id":  5, "n_estimators": 100, "learning_rate": 0.10, "max_depth": 3,
     "aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 1.0},
    {"candidate_id":  6, "n_estimators": 200, "learning_rate": 0.05, "max_depth": 3,
     "aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 1.5},
    {"candidate_id":  7, "n_estimators": 300, "learning_rate": 0.10, "max_depth": 4,
     "aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 2.0},
    {"candidate_id":  8, "n_estimators": 100, "learning_rate": 0.05, "max_depth": 4,
     "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.0},
    {"candidate_id":  9, "n_estimators": 200, "learning_rate": 0.10, "max_depth": 3,
     "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.5},
    {"candidate_id": 10, "n_estimators": 500, "learning_rate": 0.05, "max_depth": 4,
     "aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 1.0},
    {"candidate_id": 11, "n_estimators": 300, "learning_rate": 0.10, "max_depth": 3,
     "aft_loss_distribution": "normal", "aft_loss_distribution_scale": 1.0},
    {"candidate_id": 12, "n_estimators": 100, "learning_rate": 0.05, "max_depth": 3,
     "aft_loss_distribution": "logistic", "aft_loss_distribution_scale": 2.0},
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


def aft_survival(log_t: np.ndarray, mu: np.ndarray, sigma: float, distribution: str) -> np.ndarray:
    """S(t) = P(T > t) under AFT model with given distribution."""
    z = (log_t - mu) / sigma  # shape: (n_times, n_users)
    if distribution == "logistic":
        return scipy_logistic.sf(z)
    elif distribution == "normal":
        return scipy_norm.sf(z)
    elif distribution == "extreme":
        # Weibull: S(t) = exp(-exp(z))
        return np.exp(-np.exp(z))
    else:
        raise ValueError(f"Unknown AFT distribution: {distribution}")


def build_aft_dmatrix(X: np.ndarray, durations: np.ndarray, events: np.ndarray) -> xgb.DMatrix:
    """DMatrix with survival AFT labeling: label_lower_bound, label_upper_bound."""
    dmatrix = xgb.DMatrix(np.asarray(X, dtype=np.float32))
    label_lower = durations.astype(float)
    label_upper = np.where(events == 1, durations, np.inf)  # censored: upper = +inf
    dmatrix.set_float_info("label_lower_bound", label_lower.astype(np.float32))
    dmatrix.set_float_info("label_upper_bound", np.where(np.isinf(label_upper), 1e15, label_upper).astype(np.float32))
    return dmatrix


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
    log_progress("1", f"DuckDB: {duckdb_path}  seed={seed}  n_candidates={len(XGB_AFT_TUNING_GRID)}")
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
    audit_df = pd.DataFrame({"key": ["stage", "train_rows", "train_events", "test_rows", "test_events"],
                              "value": [STAGE_ID, str(len(train_df)), str(int(train_df[EVENT_COL].sum())),
                                        str(len(test_df)), str(int(test_df[EVENT_COL].sum()))]})
    materialize_table(ctx.con, audit_df, "ev_d13_treatment_audit")
    feature_manifest_df = pd.DataFrame({"feature_name": ALL_FEATURES, "role": ["categorical" if f in CATEGORICAL_FEATURES else "numeric" for f in ALL_FEATURES]})
    materialize_table(ctx.con, feature_manifest_df, "ev_d13_feature_manifest")
    log_end("2")
    return train_df, test_df


def tune_fit_evaluate(ctx, train_df, test_df) -> None:
    log_block("3", "Tune, fit, and evaluate XGBoost AFT (Família B)")
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), NUMERIC_FEATURES),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES),
    ], remainder="drop", verbose_feature_names_out=True)
    X_train_enc = np.asarray(preprocessor.fit_transform(train_df[ALL_FEATURES]), dtype=np.float64)
    X_test_enc = np.asarray(preprocessor.transform(test_df[ALL_FEATURES]), dtype=np.float64)
    feature_names_enc = preprocessor.get_feature_names_out().tolist()
    X_train, X_test, feature_names_out, dropped = apply_low_variance_filter(X_train_enc, X_test_enc, feature_names_enc)
    log_progress("3", f"Features: {len(feature_names_enc)} → {len(feature_names_out)}")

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

    dtrain_sub = build_aft_dmatrix(X_train[sub_idx], durations_train[sub_idx], events_train[sub_idx])
    dval = build_aft_dmatrix(X_train[val_idx], durations_train[val_idx], events_train[val_idx])

    log_progress("3", f"Tuning {len(XGB_AFT_TUNING_GRID)} candidates")
    tuning_rows = []
    for c in XGB_AFT_TUNING_GRID:
        try:
            params = {
                "objective": "survival:aft",
                "aft_loss_distribution": c["aft_loss_distribution"],
                "aft_loss_distribution_scale": c["aft_loss_distribution_scale"],
                "max_depth": c["max_depth"],
                "learning_rate": c["learning_rate"],
                "eval_metric": "aft-nloglik",
                "tree_method": "hist",
                "nthread": ctx.cpu_cores,
                "seed": ctx.seed,
            }
            bst = xgb.train(params, dtrain_sub, num_boost_round=c["n_estimators"],
                            evals=[(dval, "val")], verbose_eval=False)
            # Use negative log-lik on val as tuning criterion (lower = better); store as negative for max()
            val_nloglik = float(bst.eval(dval).split(":")[1])
            val_score = -val_nloglik  # maximize negative nloglik = minimize nloglik
        except Exception as exc:
            val_score = float("nan"); log_progress("3", f"  cid={c['candidate_id']} failed: {exc}")
            bst = None
            val_nloglik = float("nan")
        tuning_rows.append({"candidate_id": c["candidate_id"], "n_estimators": c["n_estimators"],
                            "learning_rate": c["learning_rate"], "max_depth": c["max_depth"],
                            "aft_distribution": c["aft_loss_distribution"],
                            "aft_scale": c["aft_loss_distribution_scale"],
                            "val_nloglik": val_nloglik, "val_score": val_score})
        log_progress("3", f"  cid={c['candidate_id']}  dist={c['aft_loss_distribution']}  nloglik={val_nloglik:.4f}")

    valid_rows = [r for r in tuning_rows if np.isfinite(r["val_score"])]
    if not valid_rows: raise RuntimeError("All XGBoost AFT tuning candidates failed.")
    best = max(valid_rows, key=lambda r: (r["val_score"], -r["candidate_id"]))
    materialize_table(ctx.con, pd.DataFrame(tuning_rows).sort_values("val_nloglik", ascending=True).reset_index(drop=True), "ev_d13_tuning_results")
    log_progress("3", f"Best: cid={best['candidate_id']}  dist={best['aft_distribution']}  scale={best['aft_scale']}  nloglik={best['val_nloglik']:.4f}")

    log_progress("3", "Fitting final XGBoost AFT on full training set")
    dtrain_full = build_aft_dmatrix(X_train, durations_train, events_train)
    params_best = {
        "objective": "survival:aft",
        "aft_loss_distribution": best["aft_distribution"],
        "aft_loss_distribution_scale": float(best["aft_scale"]),
        "max_depth": int(best["max_depth"]),
        "learning_rate": float(best["learning_rate"]),
        "eval_metric": "aft-nloglik",
        "tree_method": "hist",
        "nthread": ctx.cpu_cores,
        "seed": ctx.seed,
    }
    best_bst = xgb.train(params_best, dtrain_full, num_boost_round=int(best["n_estimators"]), verbose_eval=False)

    log_progress("3", "Generating survival surface on test set")
    dtest = xgb.DMatrix(np.asarray(X_test, dtype=np.float32))
    mu_test = best_bst.predict(dtest)  # predicted log(T) location per user (n_users,)

    max_week = max(int(np.ceil(durations_train.max())), int(np.ceil(durations_test.max())), max(ctx.benchmark_horizons))
    time_grid = np.arange(1, max_week + 1, dtype=float)
    log_t_grid = np.log(np.clip(time_grid, 1e-9, None))  # (n_times,)

    # Compute survival surface: S(t_i, u_j) = P(T > t_i | X_j)
    # log_t_grid: (n_times,), mu_test: (n_users,) → broadcast to (n_times, n_users)
    log_t_expanded = log_t_grid[:, np.newaxis]  # (n_times, 1)
    mu_expanded = mu_test[np.newaxis, :]         # (1, n_users)
    sigma = float(best["aft_scale"])
    surv_mat = aft_survival(log_t_expanded, mu_expanded, sigma, best["aft_distribution"])  # (n_times, n_users)
    surv_mat = np.clip(surv_mat, 0.0, 1.0)

    surv_wide = pd.DataFrame(surv_mat, index=time_grid.astype(int), columns=user_ids_test)
    surv_wide.index.name = "week"

    eval_surv = EvalSurv(surv=surv_wide, durations=durations_test, events=events_test, censor_surv="km")
    c_index = float(eval_surv.concordance_td())

    max_brier_week = int(durations_test.max()) - 1
    brier_grid = np.arange(1, min(max(ctx.benchmark_horizons), max_brier_week) + 1, dtype=int)
    surv_brier_mat = surv_wide.loc[brier_grid, user_ids_test].to_numpy(dtype=float).T
    brier_times, brier_scores = sksurv_brier_score(y_train_surv, y_test_surv, surv_brier_mat, brier_grid.astype(float))
    if len(brier_times) < 2:
        ibs = float(brier_scores[0]); ibs_note = "single_admissible_time"
    else:
        ibs = float(np.trapezoid(brier_scores.astype(float), brier_times.astype(float)) / (float(brier_times[-1]) - float(brier_times[0])))
        ibs_note = "integrated_brier_score"
    log_progress("3", f"C-index={c_index:.4f}  IBS={ibs:.4f}")

    materialize_table(ctx.con, pd.DataFrame([{"metric_name": "c_index", "metric_value": c_index, "notes": "pycox_concordance_td"},
                                              {"metric_name": "ibs", "metric_value": ibs, "notes": ibs_note}]), "ev_d13_primary_metrics")
    brier_df = (pd.DataFrame({"horizon_week": brier_times.astype(int), "brier_score": brier_scores.astype(float)})
                .loc[lambda df: df["horizon_week"].isin(ctx.benchmark_horizons)].reset_index(drop=True))
    materialize_table(ctx.con, brier_df, "ev_d13_brier_by_horizon")

    log_progress("3", "Computing per-horizon secondary metrics")
    support_rows, sec_rows, cal_bin_rows = [], [], []
    pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test})
    max_ipcw_time = durations_train[events_train == 0].max() if (events_train == 0).any() else durations_train.max()
    from sklearn.metrics import roc_auc_score
    for h in ctx.benchmark_horizons:
        h_week = min(h, int(surv_wide.index.max()))
        pred_risk_h = 1.0 - surv_wide.loc[h_week, user_ids_test].to_numpy(dtype=float)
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

    materialize_table(ctx.con, pd.DataFrame(support_rows), "ev_d13_support_by_horizon")
    materialize_table(ctx.con, pd.DataFrame(sec_rows), "ev_d13_secondary_metrics")
    materialize_table(ctx.con, pd.DataFrame(cal_bin_rows), "ev_d13_calibration_bins")
    cal_summary = (pd.DataFrame(cal_bin_rows).assign(abs_err=lambda df: (df["mean_pred_risk"] - df["observed_rate"]).abs())
                   .groupby("horizon_week", as_index=False).agg(mean_ace=("abs_err", "mean"), n_bins=("bin_index", "count")))
    materialize_table(ctx.con, cal_summary, "ev_d13_calibration_summary")

    test_pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test})
    for h in ctx.benchmark_horizons:
        h_week = min(h, int(surv_wide.index.max()))
        test_pred_df[f"pred_survival_{h}w"] = surv_wide.loc[h_week, user_ids_test].to_numpy(dtype=float)
        test_pred_df[f"pred_risk_{h}w"] = 1.0 - test_pred_df[f"pred_survival_{h}w"]
    materialize_table(ctx.con, test_pred_df, "ev_d13_test_predictions")

    # ── Val-set predictions ────────────────────────────────────────────
    log_progress("3", "Generating val-set predictions (lp_d13)")
    val_df = ctx.con.execute(f"SELECT * FROM ev_enrollment_static_val{_SPLIT}").fetchdf()
    user_ids_val = val_df[ID_COL].astype(str).to_numpy()
    X_val_enc = np.asarray(preprocessor.transform(val_df[ALL_FEATURES]), dtype=np.float64)
    keep_mask = np.var(X_train_enc, axis=0) > LOW_VARIANCE_THRESHOLD
    X_val = X_val_enc[:, keep_mask]
    dval = xgb.DMatrix(np.asarray(X_val, dtype=np.float32))
    mu_val = best_bst.predict(dval)
    mu_expanded_val = mu_val[np.newaxis, :]
    surv_mat_val = aft_survival(log_t_grid[:, np.newaxis], mu_expanded_val, sigma, best["aft_distribution"])
    surv_mat_val = np.clip(surv_mat_val, 0.0, 1.0)
    surv_val_wide = pd.DataFrame(surv_mat_val, index=time_grid.astype(int), columns=user_ids_val)
    surv_val_wide.index.name = "week"
    h_val = min(max(ctx.benchmark_horizons), int(surv_val_wide.index.max()))
    val_risk = 1.0 - surv_val_wide.loc[h_val, user_ids_val].to_numpy(dtype=float)
    val_pred_df = pd.DataFrame({"UserID": user_ids_val, "lp_d13": val_risk})
    val_pred_path = ctx.models_dir / f"d13_val_pred{_SPLIT}.parquet"
    val_pred_df.to_parquet(val_pred_path, index=False)
    print_artifact(f"d13_val_pred{_SPLIT}", str(val_pred_path))

    model_path = ctx.models_dir / f"{MODEL_ID}_model.joblib"
    preproc_path = ctx.models_dir / f"{MODEL_ID}_preprocessor.joblib"
    joblib.dump(best_bst, model_path); joblib.dump(preprocessor, preproc_path)
    print_artifact("model", str(model_path)); print_artifact("preprocessor", str(preproc_path))

    meta = {"stage": STAGE_ID, "script": SCRIPT_NAME, "run_timestamp": _ts(), "seed": ctx.seed,
            "model_family": "xgboost_aft", "duration_col": DURATION_COL, "event_col": EVENT_COL,
            "categorical_features": CATEGORICAL_FEATURES, "numeric_features": NUMERIC_FEATURES,
            "n_features_encoded": len(feature_names_enc), "n_features_out": len(feature_names_out),
            "best_aft_distribution": str(best["aft_distribution"]), "best_aft_scale": float(best["aft_scale"]),
            "best_n_estimators": int(best["n_estimators"]), "best_learning_rate": float(best["learning_rate"]),
            "best_max_depth": int(best["max_depth"]), "best_val_nloglik": float(best["val_nloglik"]),
            "train_users": int(train_df[ID_COL].nunique()), "test_users": int(test_df[ID_COL].nunique()),
            "c_index": c_index, "ibs": ibs, "benchmark_horizons": ctx.benchmark_horizons}
    save_json(meta, ctx.metadata_dir / "ev_d13_config.json")
    print_artifact("metadata", str(ctx.metadata_dir / "ev_d13_config.json"))
    log_progress("3", f"D13 complete — C-index={c_index:.4f}  IBS={ibs:.4f}")
    log_end("3")


def main() -> None:
    log_block("0", f"{STAGE_ID} — XGBoost AFT (Família B — Tree)")
    ctx = initialise_context()
    train_df, test_df = load_splits(ctx)
    tune_fit_evaluate(ctx, train_df, test_df)
    ctx.con.close()
    log_block("FIN", f"{STAGE_ID} finished successfully — exit 0")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
