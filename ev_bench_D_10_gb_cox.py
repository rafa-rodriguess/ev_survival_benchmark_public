from __future__ import annotations

"""Stage D10 — Gradient Boosted Cox PH (Família B — Tree).

sksurv.ensemble.GradientBoostingSurvivalAnalysis on enrollment-level features.

OOF column  : lp_d10  (1 - S(52) risk score)
Artefacts   : ev_d10_model.joblib, ev_d10_preprocessor.joblib,
              d10_oof.parquet, ev_d10_config.json
"""

import json
import sys
from joblib import Parallel, delayed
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
from sksurv.ensemble import GradientBoostingSurvivalAnalysis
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

STAGE_ID = "D10"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"
CONTRACT_FILE = "benchmark_modeling_contract_ev.toml"
TRAIN_TABLE = f"ev_enrollment_static_train{_SPLIT}"
TEST_TABLE = f"ev_enrollment_static_test{_SPLIT}"
VAL_TABLE = f"ev_enrollment_static_val{_SPLIT}"
REQUIRED_UPSTREAM_TABLES = [TRAIN_TABLE, TEST_TABLE, VAL_TABLE]
DURATION_COL = "event_time_weeks"
EVENT_COL = "delta"
ID_COL = "UserID"
CATEGORICAL_FEATURES = ["location_group"]
NUMERIC_FEATURES = ["kwh_first_4_weeks", "sessions_first_4_weeks", "avg_temp_first_4_weeks",
                    "fault_rate_first_4_weeks", "is_user_stop_rate_first_4_weeks", "first_session_month"]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
VALIDATION_FRACTION = 0.10
LOW_VARIANCE_THRESHOLD = 1e-12
MODEL_ID = "ev_d10"

def _fit_candidate_d10(c, X_sub, y_sub, X_val, y_val, seed):
    """Função de nível de módulo — pickle-safe para joblib loky."""
    try:
        m = GradientBoostingSurvivalAnalysis(
            n_estimators=c["n_estimators"], learning_rate=c["learning_rate"],
            max_depth=c["max_depth"], min_samples_leaf=c["min_samples_leaf"],
            random_state=seed,
        )
        m.fit(X_sub, y_sub)
        val_ci = float(m.score(X_val, y_val))
    except Exception as exc:  # noqa: BLE001
        val_ci = float("nan")
    return {"candidate_id": c["candidate_id"], "n_estimators": c["n_estimators"],
            "learning_rate": c["learning_rate"], "max_depth": c["max_depth"],
            "min_samples_leaf": c["min_samples_leaf"], "val_cindex": val_ci}


GB_COX_TUNING_GRID: tuple[dict[str, Any], ...] = (
    {"candidate_id":  1, "n_estimators": 100, "learning_rate": 0.10, "max_depth": 2, "min_samples_leaf":  5},
    {"candidate_id":  2, "n_estimators": 200, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf":  5},
    {"candidate_id":  3, "n_estimators": 100, "learning_rate": 0.10, "max_depth": 3, "min_samples_leaf": 10},
    {"candidate_id":  4, "n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 10},
    {"candidate_id":  5, "n_estimators": 300, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf":  5},
    {"candidate_id":  6, "n_estimators": 100, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 10},
    {"candidate_id":  7, "n_estimators": 200, "learning_rate": 0.10, "max_depth": 3, "min_samples_leaf":  5},
    {"candidate_id":  8, "n_estimators": 300, "learning_rate": 0.10, "max_depth": 2, "min_samples_leaf": 10},
    {"candidate_id":  9, "n_estimators": 500, "learning_rate": 0.01, "max_depth": 3, "min_samples_leaf":  5},
    {"candidate_id": 10, "n_estimators": 300, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf":  5},
    {"candidate_id": 11, "n_estimators": 100, "learning_rate": 0.01, "max_depth": 3, "min_samples_leaf":  5},
    {"candidate_id": 12, "n_estimators": 200, "learning_rate": 0.02, "max_depth": 4, "min_samples_leaf":  5},
)


@dataclass
class PipelineContext:
    project_root: Path; output_dir: Path; metadata_dir: Path; models_dir: Path
    duckdb_path: Path; shared_config: dict[str, Any]; modeling_contract: dict[str, Any]
    seed: int; cpu_cores: int; benchmark_horizons: list[int]; calibration_bins: int
    con: duckdb.DuckDBPyConnection


def _ts() -> str: return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
def log_block(b: str, t: str): print(f"\n[START] {STAGE_ID}.{b} — {_ts()}\n# {'='*62}\n# {b} — {t}\n# {'='*62}", flush=True)
def log_end(b: str): print(f"[END]   {STAGE_ID}.{b} — {_ts()}", flush=True)
def log_progress(b: str, msg: str): print(f"  [{b}] {msg}", flush=True)
def print_artifact(label: str, location: str): print(f"  ARTIFACT | {label:45s} | {location}", flush=True)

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

def build_surv_wide(surv_funcs, time_grid, user_ids):
    mat = np.zeros((len(time_grid), len(user_ids)))
    for i, sf in enumerate(surv_funcs):
        t_lo, t_hi = float(sf.domain[0]), float(sf.domain[1])
        t_clipped = np.clip(time_grid, t_lo, t_hi)
        mat[:, i] = sf(t_clipped)
    df = pd.DataFrame(mat, index=time_grid.astype(int), columns=user_ids)
    df.index.name = "week"
    return df.clip(0.0, 1.0)


def initialise_context() -> PipelineContext:
    log_block("1", "Bootstrap")
    shared_cfg_path = PROJECT_ROOT / SHARED_CONFIG_FILE
    contract_path = PROJECT_ROOT / CONTRACT_FILE
    with open(shared_cfg_path, "rb") as f: shared_cfg = toml_reader.load(f)
    with open(contract_path, "rb") as f: mc = toml_reader.load(f)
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
    log_progress("1", f"DuckDB: {duckdb_path}  seed={seed}  horizons={horizons}  n_candidates={len(GB_COX_TUNING_GRID)}")
    log_end("1")
    return PipelineContext(PROJECT_ROOT, output_dir, metadata_dir, models_dir, duckdb_path, shared_cfg, mc, seed, cpu_cores, horizons, cal_bins, con)


def load_splits(ctx) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    log_block("2", "Load enrollment-level splits")
    require_tables(ctx.con, REQUIRED_UPSTREAM_TABLES)
    train_df = ctx.con.execute(f"SELECT * FROM {TRAIN_TABLE}").fetchdf()
    test_df = ctx.con.execute(f"SELECT * FROM {TEST_TABLE}").fetchdf()
    val_df = ctx.con.execute(f"SELECT * FROM {VAL_TABLE}").fetchdf()
    for name, df in [("train", train_df), ("test", test_df), ("val", val_df)]:
        df[DURATION_COL] = pd.to_numeric(df[DURATION_COL]).astype(float)
        df[EVENT_COL] = pd.to_numeric(df[EVENT_COL]).astype(int)
        df[ID_COL] = df[ID_COL].astype(str)
        n_zero = (df[DURATION_COL] <= 0).sum()
        if n_zero > 0:
            log_progress("2", f"WARNING: {name} {n_zero} rows duration<=0; clamping to 0.5")
            df.loc[df[DURATION_COL] <= 0, DURATION_COL] = 0.5
    log_progress("2", f"train: {train_df.shape}  users={train_df[ID_COL].nunique():,}  events={int(train_df[EVENT_COL].sum())}")
    log_progress("2", f"test:  {test_df.shape}    users={test_df[ID_COL].nunique():,}  events={int(test_df[EVENT_COL].sum())}")
    log_progress("2", f"val:   {val_df.shape}    users={val_df[ID_COL].nunique():,}  events={int(val_df[EVENT_COL].sum())}")
    audit_df = pd.DataFrame({"key": ["stage", "train_rows", "train_events", "test_rows", "test_events"],
                              "value": [STAGE_ID, str(len(train_df)), str(int(train_df[EVENT_COL].sum())), str(len(test_df)), str(int(test_df[EVENT_COL].sum()))]})
    materialize_table(ctx.con, audit_df, "ev_d10_treatment_audit")
    feature_manifest_df = pd.DataFrame({"feature_name": ALL_FEATURES, "role": ["categorical" if f in CATEGORICAL_FEATURES else "numeric" for f in ALL_FEATURES]})
    materialize_table(ctx.con, feature_manifest_df, "ev_d10_feature_manifest")
    log_end("2")
    return train_df, test_df, val_df


def tune_fit_evaluate(ctx, train_df, test_df, val_df) -> None:
    log_block("3", "Tune, fit, and evaluate GB-Cox (Família B)")
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), NUMERIC_FEATURES),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL_FEATURES),
    ], remainder="drop", verbose_feature_names_out=True)
    X_train_enc = np.asarray(preprocessor.fit_transform(train_df[ALL_FEATURES]), dtype=np.float64)
    X_test_enc = np.asarray(preprocessor.transform(test_df[ALL_FEATURES]), dtype=np.float64)
    X_val_enc = np.asarray(preprocessor.transform(val_df[ALL_FEATURES]), dtype=np.float64)
    feature_names_enc = preprocessor.get_feature_names_out().tolist()
    X_train, X_test, feature_names_out, dropped = apply_low_variance_filter(X_train_enc, X_test_enc, feature_names_enc)
    variances = np.var(X_train_enc, axis=0); keep_mask = variances > LOW_VARIANCE_THRESHOLD
    X_val = X_val_enc[:, keep_mask]
    log_progress("3", f"Features: {len(feature_names_enc)} → {len(feature_names_out)}  dropped={dropped}")

    durations_train = train_df[DURATION_COL].astype(float).to_numpy()
    events_train = train_df[EVENT_COL].astype(int).to_numpy()
    durations_test = test_df[DURATION_COL].astype(float).to_numpy()
    events_test = test_df[EVENT_COL].astype(int).to_numpy()
    user_ids_train = train_df[ID_COL].astype(str).to_numpy()
    user_ids_test = test_df[ID_COL].astype(str).to_numpy()
    user_ids_val = val_df[ID_COL].astype(int).to_numpy()  # int64 para compatibilidade com D19A
    y_train_surv = Surv.from_arrays(event=events_train.astype(bool), time=durations_train)
    y_test_surv = Surv.from_arrays(event=events_test.astype(bool), time=durations_test)

    splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=ctx.seed)
    sub_idx, val_idx = next(splitter.split(X_train, events_train, groups=user_ids_train))
    X_sub, X_val = X_train[sub_idx], X_train[val_idx]
    y_sub = Surv.from_arrays(event=events_train[sub_idx].astype(bool), time=durations_train[sub_idx])
    y_val = Surv.from_arrays(event=events_train[val_idx].astype(bool), time=durations_train[val_idx])

    log_progress("3", f"Tuning {len(GB_COX_TUNING_GRID)} candidates  sub={len(sub_idx):,}  val={len(val_idx):,}  n_jobs={ctx.cpu_cores}")

    tuning_rows = Parallel(n_jobs=ctx.cpu_cores, backend="multiprocessing", verbose=1)(
        delayed(_fit_candidate_d10)(c, X_sub, y_sub, X_val, y_val, ctx.seed)
        for c in GB_COX_TUNING_GRID
    )
    for r in sorted(tuning_rows, key=lambda r: r["candidate_id"]):
        log_progress("3", f"  cid={r['candidate_id']}  n_est={r['n_estimators']}  lr={r['learning_rate']}  val_ci={r['val_cindex']:.4f}")

    valid_rows = [r for r in tuning_rows if np.isfinite(r["val_cindex"])]
    if not valid_rows: raise RuntimeError("All GB-Cox tuning candidates failed.")
    best = max(valid_rows, key=lambda r: (r["val_cindex"], -r["candidate_id"]))
    materialize_table(ctx.con, pd.DataFrame(tuning_rows).sort_values("val_cindex", ascending=False).reset_index(drop=True), "ev_d10_tuning_results")
    log_progress("3", f"Best: cid={best['candidate_id']}  n_est={best['n_estimators']}  lr={best['learning_rate']}  val_ci={best['val_cindex']:.4f}")

    log_progress("3", "Fitting final GB-Cox on full training set")
    best_model = GradientBoostingSurvivalAnalysis(n_estimators=int(best["n_estimators"]), learning_rate=float(best["learning_rate"]),
                                                  max_depth=int(best["max_depth"]), min_samples_leaf=int(best["min_samples_leaf"]),
                                                  random_state=ctx.seed)
    best_model.fit(X_train, y_train_surv)

    log_progress("3", "Generating test survival functions")
    max_week = max(int(np.ceil(durations_train.max())), int(np.ceil(durations_test.max())), max(ctx.benchmark_horizons))
    time_grid = np.arange(1, max_week + 1, dtype=float)
    surv_funcs_test = best_model.predict_survival_function(X_test)
    surv_wide = build_surv_wide(surv_funcs_test, time_grid, user_ids_test)

    eval_surv = EvalSurv(surv=surv_wide, durations=durations_test, events=events_test, censor_surv="km")
    c_index = float(eval_surv.concordance_td())

    max_brier_week = int(durations_test.max()) - 1
    brier_grid = np.arange(1, min(max(ctx.benchmark_horizons), max_brier_week) + 1, dtype=int)
    surv_mat = surv_wide.loc[brier_grid, user_ids_test].to_numpy(dtype=float).T
    brier_times, brier_scores = sksurv_brier_score(y_train_surv, y_test_surv, surv_mat, brier_grid.astype(float))
    if len(brier_times) < 2:
        ibs = float(brier_scores[0]); ibs_note = "single_admissible_time"
    else:
        ibs = float(np.trapezoid(brier_scores.astype(float), brier_times.astype(float)) / (float(brier_times[-1]) - float(brier_times[0])))
        ibs_note = "integrated_brier_score"
    log_progress("3", f"C-index={c_index:.4f}  IBS={ibs:.4f}")

    materialize_table(ctx.con, pd.DataFrame([{"metric_name": "c_index", "metric_value": c_index, "notes": "pycox_concordance_td"},
                                              {"metric_name": "ibs", "metric_value": ibs, "notes": ibs_note}]), "ev_d10_primary_metrics")
    brier_df = (pd.DataFrame({"horizon_week": brier_times.astype(int), "brier_score": brier_scores.astype(float)})
                .loc[lambda df: df["horizon_week"].isin(ctx.benchmark_horizons)].reset_index(drop=True))
    materialize_table(ctx.con, brier_df, "ev_d10_brier_by_horizon")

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

    materialize_table(ctx.con, pd.DataFrame(support_rows), "ev_d10_support_by_horizon")
    materialize_table(ctx.con, pd.DataFrame(sec_rows), "ev_d10_secondary_metrics")
    materialize_table(ctx.con, pd.DataFrame(cal_bin_rows), "ev_d10_calibration_bins")
    cal_summary = (pd.DataFrame(cal_bin_rows).assign(abs_err=lambda df: (df["mean_pred_risk"] - df["observed_rate"]).abs())
                   .groupby("horizon_week", as_index=False).agg(mean_ace=("abs_err", "mean"), n_bins=("bin_index", "count")))
    materialize_table(ctx.con, cal_summary, "ev_d10_calibration_summary")

    test_pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test})
    for h in ctx.benchmark_horizons:
        h_week = min(h, int(surv_wide.index.max()))
        test_pred_df[f"pred_survival_{h}w"] = surv_wide.loc[h_week, user_ids_test].to_numpy(dtype=float)
        test_pred_df[f"pred_risk_{h}w"] = 1.0 - test_pred_df[f"pred_survival_{h}w"]
    materialize_table(ctx.con, test_pred_df, "ev_d10_test_predictions")

    h_oof = min(max(ctx.benchmark_horizons), int(surv_wide.index.max()))
    oof_risk = 1.0 - surv_wide.loc[h_oof, user_ids_test].to_numpy(dtype=float)
    oof_df = pd.DataFrame({"UserID": user_ids_test, "lp_d10": oof_risk})
    oof_path = ctx.models_dir / "d10_oof.parquet"
    oof_df.to_parquet(oof_path, index=False)
    print_artifact("d10_oof", str(oof_path))

    # Generate val_pred for ensemble evaluation (D19A)
    log_progress("3", "Generating val survival functions")
    surv_funcs_val = best_model.predict_survival_function(X_val)
    surv_wide_val = build_surv_wide(surv_funcs_val, time_grid, user_ids_val.astype(str))
    h_val = min(max(ctx.benchmark_horizons), int(surv_wide_val.index.max()))
    val_risk = 1.0 - surv_wide_val.loc[h_val, user_ids_val.astype(str)].to_numpy(dtype=float)
    val_pred_df = pd.DataFrame({"UserID": user_ids_val, "lp_d10": val_risk})
    val_pred_path = ctx.models_dir / f"d10_val_pred{_SPLIT}.parquet"
    val_pred_df.to_parquet(val_pred_path, index=False)
    print_artifact(f"d10_val_pred{_SPLIT}", str(val_pred_path))

    model_path = ctx.models_dir / f"{MODEL_ID}_model.joblib"
    preproc_path = ctx.models_dir / f"{MODEL_ID}_preprocessor.joblib"
    joblib.dump(best_model, model_path); joblib.dump(preprocessor, preproc_path)
    print_artifact("model", str(model_path)); print_artifact("preprocessor", str(preproc_path))

    meta = {"stage": STAGE_ID, "script": SCRIPT_NAME, "run_timestamp": _ts(), "seed": ctx.seed,
            "model_family": "gradient_boosted_cox", "duration_col": DURATION_COL, "event_col": EVENT_COL,
            "categorical_features": CATEGORICAL_FEATURES, "numeric_features": NUMERIC_FEATURES,
            "n_features_encoded": len(feature_names_enc), "n_features_out": len(feature_names_out), "dropped_features": dropped,
            "best_n_estimators": int(best["n_estimators"]), "best_learning_rate": float(best["learning_rate"]),
            "best_max_depth": int(best["max_depth"]), "best_val_cindex": float(best["val_cindex"]),
            "train_users": int(train_df[ID_COL].nunique()), "test_users": int(test_df[ID_COL].nunique()),
            "c_index": c_index, "ibs": ibs, "benchmark_horizons": ctx.benchmark_horizons}
    save_json(meta, ctx.metadata_dir / "ev_d10_config.json")
    print_artifact("metadata", str(ctx.metadata_dir / "ev_d10_config.json"))
    log_progress("3", f"D10 complete — C-index={c_index:.4f}  IBS={ibs:.4f}")
    log_end("3")


def main() -> None:
    log_block("0", f"{STAGE_ID} — Gradient Boosted Cox (Família B — Tree)")
    ctx = initialise_context()
    train_df, test_df, val_df = load_splits(ctx)
    tune_fit_evaluate(ctx, train_df, test_df, val_df)
    ctx.con.close()
    log_block("FIN", f"{STAGE_ID} finished successfully — exit 0")


if __name__ == "__main__":
    main()
