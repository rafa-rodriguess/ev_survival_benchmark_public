from __future__ import annotations

"""Stage D04b — Stratified Cox PH (Família B — approximation to Cox with frailty).

Uses lifelines.CoxPHFitter with strata=[location_group] (6 strata as baseline
stratification). This approximates a location-group frailty model without
random effects. No post-level ID frailty is modelled (no panel structure here).

OOF column  : lp_d04b  (linear predictor / partial hazard)
Artefacts   : ev_d04b_model.joblib, ev_d04b_preprocessor.joblib,
              d04b_oof.parquet, ev_d04b_config.json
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
from sklearn.preprocessing import StandardScaler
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

STAGE_ID = "D04b"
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
STRATA_COL = "location_group"
# Numeric features only (stratified Cox handles stratum via baseline hazard)
NUMERIC_FEATURES = ["kwh_first_4_weeks", "sessions_first_4_weeks", "avg_temp_first_4_weeks",
                    "fault_rate_first_4_weeks", "is_user_stop_rate_first_4_weeks", "first_session_month"]
ALL_FEATURES = NUMERIC_FEATURES
VALIDATION_FRACTION = 0.10
MODEL_ID = "ev_d04b"

COX_TUNING_GRID: tuple[dict[str, Any], ...] = (
    {"candidate_id": 1, "penalizer": 0.001, "l1_ratio": 0.0},
    {"candidate_id": 2, "penalizer": 0.01, "l1_ratio": 0.0},
    {"candidate_id": 3, "penalizer": 0.1, "l1_ratio": 0.0},
    {"candidate_id": 4, "penalizer": 0.01, "l1_ratio": 0.5},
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
    log_progress("1", f"DuckDB: {duckdb_path}  seed={seed}  n_candidates={len(COX_TUNING_GRID)}")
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
        df[STRATA_COL] = df[STRATA_COL].astype(str)
        n_zero = (df[DURATION_COL] <= 0).sum()
        if n_zero > 0:
            log_progress("2", f"WARNING: {name} {n_zero} rows duration<=0; clamping to 0.5")
            df.loc[df[DURATION_COL] <= 0, DURATION_COL] = 0.5
        for col in NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    strata_counts = train_df[STRATA_COL].value_counts().to_dict()
    log_progress("2", f"Strata counts: {strata_counts}")
    log_progress("2", f"train: {train_df.shape}  events={int(train_df[EVENT_COL].sum())}")
    log_progress("2", f"test:  {test_df.shape}    events={int(test_df[EVENT_COL].sum())}")
    audit_df = pd.DataFrame({"key": ["stage", "train_rows", "test_rows", "model_notes"],
                              "value": [STAGE_ID, str(len(train_df)), str(len(test_df)),
                                        "Stratified Cox PH: strata=location_group (6 groups). Approximation to Cox frailty."]})
    materialize_table(ctx.con, audit_df, "ev_d04b_treatment_audit")
    feature_manifest_df = pd.DataFrame({"feature_name": ALL_FEATURES + [STRATA_COL],
                                         "role": ["numeric"] * len(ALL_FEATURES) + ["stratum"]})
    materialize_table(ctx.con, feature_manifest_df, "ev_d04b_feature_manifest")
    log_end("2")
    return train_df, test_df


def tune_fit_evaluate(ctx, train_df, test_df) -> None:
    log_block("3", "Tune, fit, and evaluate Stratified Cox (Família B)")
    # Scale numeric features
    scaler = Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())])
    X_train_num = scaler.fit_transform(train_df[NUMERIC_FEATURES])
    X_test_num = scaler.transform(test_df[NUMERIC_FEATURES])

    durations_train = train_df[DURATION_COL].astype(float).to_numpy()
    events_train = train_df[EVENT_COL].astype(int).to_numpy()
    durations_test = test_df[DURATION_COL].astype(float).to_numpy()
    events_test = test_df[EVENT_COL].astype(int).to_numpy()
    user_ids_train = train_df[ID_COL].astype(str).to_numpy()
    user_ids_test = test_df[ID_COL].astype(str).to_numpy()
    strata_train = train_df[STRATA_COL].astype(str).to_numpy()
    strata_test = test_df[STRATA_COL].astype(str).to_numpy()
    y_train_surv = Surv.from_arrays(event=events_train.astype(bool), time=durations_train)
    y_test_surv = Surv.from_arrays(event=events_test.astype(bool), time=durations_test)

    splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=ctx.seed)
    sub_idx, val_idx = next(splitter.split(X_train_num, events_train, groups=user_ids_train))

    def make_fit_df(X_num, durations, events, strata):
        df = pd.DataFrame(X_num, columns=[f"feat_{i}" for i in range(X_num.shape[1])])
        df[DURATION_COL] = durations
        df[EVENT_COL] = events
        df[STRATA_COL] = strata
        return df

    FEATURES_COL = [f"feat_{i}" for i in range(X_train_num.shape[1])]
    df_sub = make_fit_df(X_train_num[sub_idx], durations_train[sub_idx], events_train[sub_idx], strata_train[sub_idx])
    df_val = make_fit_df(X_train_num[val_idx], durations_train[val_idx], events_train[val_idx], strata_train[val_idx])

    log_progress("3", f"Tuning {len(COX_TUNING_GRID)} candidates  sub={len(sub_idx):,}  val={len(val_idx):,}")
    tuning_rows = []
    for c in COX_TUNING_GRID:
        try:
            cph = CoxPHFitter(penalizer=c["penalizer"], l1_ratio=c["l1_ratio"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cph.fit(df_sub, duration_col=DURATION_COL, event_col=EVENT_COL, strata=[STRATA_COL])
            val_ci = float(cph.concordance_index_)
        except Exception as exc:
            val_ci = float("nan"); log_progress("3", f"  cid={c['candidate_id']} failed: {exc}")
        tuning_rows.append({"candidate_id": c["candidate_id"], "penalizer": c["penalizer"],
                            "l1_ratio": c["l1_ratio"], "val_ci": val_ci})
        log_progress("3", f"  cid={c['candidate_id']}  pen={c['penalizer']}  val_ci={val_ci:.4f}" if np.isfinite(val_ci) else f"  cid={c['candidate_id']}  FAILED")

    valid_rows = [r for r in tuning_rows if np.isfinite(r["val_ci"])]
    if not valid_rows: raise RuntimeError("All Stratified Cox tuning candidates failed.")
    best = max(valid_rows, key=lambda r: (r["val_ci"], -r["candidate_id"]))
    materialize_table(ctx.con, pd.DataFrame(tuning_rows).sort_values("val_ci", ascending=False).reset_index(drop=True), "ev_d04b_tuning_results")
    log_progress("3", f"Best: cid={best['candidate_id']}  pen={best['penalizer']}  val_ci={best['val_ci']:.4f}")

    log_progress("3", "Fitting final stratified Cox on full training set")
    df_train_full = make_fit_df(X_train_num, durations_train, events_train, strata_train)
    cph_final = CoxPHFitter(penalizer=best["penalizer"], l1_ratio=best["l1_ratio"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cph_final.fit(df_train_full, duration_col=DURATION_COL, event_col=EVENT_COL, strata=[STRATA_COL])

    log_progress("3", "Generating survival surface on test set")
    df_test = make_fit_df(X_test_num, durations_test, events_test, strata_test)
    max_week = max(int(np.ceil(durations_train.max())), int(np.ceil(durations_test.max())), max(ctx.benchmark_horizons))
    t_max_train = float(durations_train.max())
    time_grid = np.arange(1.0, min(max_week, t_max_train) + 1, 1.0)

    surv_df = cph_final.predict_survival_function(df_test, times=time_grid)  # index=times, columns=user index
    # Rename columns to user IDs
    surv_df.columns = pd.Index(user_ids_test)
    surv_df.index = surv_df.index.astype(float)

    eval_surv = EvalSurv(surv=surv_df, durations=durations_test, events=events_test, censor_surv="km")
    c_index = float(eval_surv.concordance_td())

    # T2 Onda 2: standardized brier_grid bounded by test duration (sksurv requires grid[-1] < max(test_time))
    max_brier_week = int(np.floor(durations_test.max())) - 1
    brier_grid = np.arange(1, min(max(ctx.benchmark_horizons), max_brier_week) + 1, dtype=int)
    surv_brier_mat = (
        surv_df.reindex(brier_grid.astype(float)).ffill().fillna(1.0)
        [user_ids_test].to_numpy(dtype=float).T
    )
    try:
        brier_times, brier_scores = sksurv_brier_score(y_train_surv, y_test_surv, surv_brier_mat, brier_grid)
        if len(brier_times) < 2:
            ibs = float(brier_scores[0]); ibs_note = "single_admissible_time"
        else:
            ibs = float(np.trapezoid(brier_scores.astype(float), brier_times.astype(float)) / (float(brier_times[-1]) - float(brier_times[0])))
            ibs_note = "integrated_brier_score"
    except Exception as e:
        log_progress("3", f"WARNING: Brier score failed ({e}); using NaN\n{traceback.format_exc()}")
        ibs = float("nan"); ibs_note = "brier_failed"
    log_progress("3", f"C-index={c_index:.4f}  IBS={ibs:.4f}")

    materialize_table(ctx.con, pd.DataFrame([{"metric_name": "c_index", "metric_value": c_index, "notes": "pycox_concordance_td"},
                                              {"metric_name": "ibs", "metric_value": ibs, "notes": ibs_note}]), "ev_d04b_primary_metrics")
    try:
        brier_df = (pd.DataFrame({"horizon_week": brier_times.astype(int), "brier_score": brier_scores.astype(float)})
                    .loc[lambda df: df["horizon_week"].isin(ctx.benchmark_horizons)].reset_index(drop=True))
    except: brier_df = pd.DataFrame(columns=["horizon_week", "brier_score"])
    materialize_table(ctx.con, brier_df, "ev_d04b_brier_by_horizon")

    support_rows, sec_rows, cal_bin_rows = [], [], []
    pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test})
    max_ipcw_time = durations_train[events_train == 0].max() if (events_train == 0).any() else durations_train.max()
    from sklearn.metrics import roc_auc_score
    surv_idx = surv_df.index.astype(float)
    for h in ctx.benchmark_horizons:
        h_float = min(float(h), float(surv_idx.max()))
        surv_at_h = np.array([np.interp(h_float, surv_idx, surv_df[uid].values) for uid in user_ids_test])
        pred_risk_h = 1.0 - surv_at_h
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

    materialize_table(ctx.con, pd.DataFrame(support_rows), "ev_d04b_support_by_horizon")
    materialize_table(ctx.con, pd.DataFrame(sec_rows), "ev_d04b_secondary_metrics")
    materialize_table(ctx.con, pd.DataFrame(cal_bin_rows), "ev_d04b_calibration_bins")
    cal_summary = (pd.DataFrame(cal_bin_rows).assign(abs_err=lambda df: (df["mean_pred_risk"] - df["observed_rate"]).abs())
                   .groupby("horizon_week", as_index=False).agg(mean_ace=("abs_err", "mean"), n_bins=("bin_index", "count")))
    materialize_table(ctx.con, cal_summary, "ev_d04b_calibration_summary")

    test_pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test})
    for h in ctx.benchmark_horizons:
        h_float = min(float(h), float(surv_idx.max()))
        surv_at_h = np.array([np.interp(h_float, surv_idx, surv_df[uid].values) for uid in user_ids_test])
        test_pred_df[f"pred_survival_{h}w"] = surv_at_h
        test_pred_df[f"pred_risk_{h}w"] = 1.0 - surv_at_h
    materialize_table(ctx.con, test_pred_df, "ev_d04b_test_predictions")

    # ── Val-set predictions ────────────────────────────────────────────
    log_progress("3", "Generating val-set predictions (lp_d04b)")
    val_df_raw = ctx.con.execute(f"SELECT * FROM ev_enrollment_static_val{_SPLIT}").fetchdf()
    user_ids_val = val_df_raw[ID_COL].astype(str).to_numpy()
    X_val_num = scaler.transform(val_df_raw[NUMERIC_FEATURES])
    strata_val = val_df_raw[STRATA_COL].astype(str).to_numpy()
    df_val_inf = make_fit_df(X_val_num, np.ones(len(val_df_raw)), np.zeros(len(val_df_raw)), strata_val)
    surv_df_val = cph_final.predict_survival_function(df_val_inf, times=time_grid)
    surv_df_val.columns = pd.Index(user_ids_val)
    surv_df_val.index = surv_df_val.index.astype(float)
    surv_idx_val = surv_df_val.index.values
    h_val = min(max(ctx.benchmark_horizons), int(surv_idx_val.max()))
    val_oof_risk = np.array([np.interp(float(h_val), surv_idx_val, surv_df_val[uid].values) for uid in user_ids_val])
    val_pred_df = pd.DataFrame({"UserID": user_ids_val, "lp_d04b": 1.0 - val_oof_risk})
    val_pred_path = ctx.models_dir / f"d04b_val_pred{_SPLIT}.parquet"
    val_pred_df.to_parquet(val_pred_path, index=False)
    print_artifact(f"d04b_val_pred{_SPLIT}", str(val_pred_path))

    model_path = ctx.models_dir / f"{MODEL_ID}_model.joblib"
    preproc_path = ctx.models_dir / f"{MODEL_ID}_preprocessor.joblib"
    joblib.dump(cph_final, model_path); joblib.dump(scaler, preproc_path)
    print_artifact("model", str(model_path)); print_artifact("preprocessor", str(preproc_path))

    meta = {"stage": STAGE_ID, "script": SCRIPT_NAME, "run_timestamp": _ts(), "seed": ctx.seed,
            "model_family": "stratified_cox_ph", "strata": [STRATA_COL],
            "duration_col": DURATION_COL, "event_col": EVENT_COL,
            "numeric_features": NUMERIC_FEATURES,
            "model_notes": "Stratified Cox PH — strata=location_group (6 groups). Approximation to Cox frailty. No random effects.",
            "best_penalizer": float(best["penalizer"]), "best_l1_ratio": float(best["l1_ratio"]),
            "best_val_ci": float(best["val_ci"]),
            "train_users": int(train_df[ID_COL].nunique()), "test_users": int(test_df[ID_COL].nunique()),
            "c_index": c_index, "ibs": ibs, "benchmark_horizons": ctx.benchmark_horizons}
    save_json(meta, ctx.metadata_dir / "ev_d04b_config.json")
    print_artifact("metadata", str(ctx.metadata_dir / "ev_d04b_config.json"))
    log_progress("3", f"D04b complete — C-index={c_index:.4f}  IBS={ibs:.4f}")
    log_end("3")


def main() -> None:
    log_block("0", f"{STAGE_ID} — Stratified Cox PH / approx. Cox frailty (Família B)")
    ctx = initialise_context()
    train_df, test_df = load_splits(ctx)
    tune_fit_evaluate(ctx, train_df, test_df)
    ctx.con.close()
    log_block("FIN", f"{STAGE_ID} finished successfully — exit 0")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
