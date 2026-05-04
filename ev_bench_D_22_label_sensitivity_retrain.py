#!/usr/bin/env python3
"""ev_bench_D_22_label_sensitivity_retrain.py — Stage D22: Label Sensitivity with Retraining.

Extends §5.9 (frozen-prediction label sensitivity) with full model retraining
under alternative churn-definition thresholds: 60D, 90D, 120D.

Approach
--------
For each threshold T ∈ {60, 90, 120} days (T_weeks = T/7):
  1. Relabel ev_enrollment_static: delta_T = 1 iff delta==1 AND event_time_weeks <= T_weeks
     duration_T = min(event_time_weeks, T_weeks)
  2. Relabel ev_panel_weekly: only keep rows with week <= T_weeks; set event_at_week=0 for
     users who are now censored (delta==1 but event_time_weeks > T_weeks).
  3. Retrain TV-Cox (D04c) using best penalizer/l1_ratio from ev_d04c_config.json
     (or DEFAULT_TV_COX_PENALIZER if config not found).
  4. Retrain static CoxPH (D04 style) using best penalizer from ev_d04_config.json
     (or default); a proxy for enrollment-feature models.
  5. Evaluate C-index on test set (same test user IDs as C1 split).
  6. Report: ev_d22_label_retrain_results — (threshold_days, model, c_index, n_events, churn_rate)
             ev_d22_label_retrain_audit   — metadata

Design notes
------------
- Hyperparams NOT re-tuned; same optimum as baseline (T=90D).
- Test set user identities are the same (C1 split unchanged, EV_SPLIT_VARIANT="").
- Purpose: "does the C-index RANKING change if supervision signal changes?"
- DeepSurv (D05) retraining is deferred (requires GPU/pycox environment);
  a placeholder row is emitted with c_index=null.
- E5 ensemble retraining is deferred to a future stage.

Outputs (DuckDB)
----------------
  ev_d22_label_retrain_results  — (threshold_days, model, c_index, n_train_events,
                                    train_churn_rate, n_test_events, test_churn_rate)
  ev_d22_label_retrain_audit    — JSON-encoded metadata row
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.metrics import concordance_index_censored
from ev_exec_log import log_exec

if sys.version_info >= (3, 11):
    import tomllib as toml_reader
else:
    import tomli as toml_reader

# ---------------------------------------------------------------------------
import os as _os
_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")  # "" = C1, "_c2" = C2, "_c3" = C3

STAGE_ID   = "D22"
SCRIPT_NAME = Path(__file__).name
ROOT       = Path(__file__).resolve().parent
SHARED_CFG = ROOT / "benchmark_shared_config_ev.toml"
CONTRACT   = ROOT / "benchmark_modeling_contract_ev.toml"

TRAIN_TABLE  = "ev_enrollment_static_train"
VAL_TABLE    = "ev_enrollment_static_val"
TEST_TABLE   = "ev_enrollment_static_test"
PANEL_TABLE  = "ev_panel_weekly"
TRAIN_IDS    = "ev_train_ids"
TEST_IDS     = "ev_test_ids"

THRESHOLDS_DAYS: list[int] = [60, 90, 120]

DURATION_COL = "event_time_weeks"
EVENT_COL    = "delta"
ID_COL       = "UserID"

# Static enrollment features (same as D04/D05)
CATEGORICAL_FEATURES = ["location_group"]
NUMERIC_FEATURES = [
    "kwh_first_4_weeks",
    "sessions_first_4_weeks",
    "avg_temp_first_4_weeks",
    "fault_rate_first_4_weeks",
    "is_user_stop_rate_first_4_weeks",
    "first_session_month",
]
ALL_STATIC_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Time-varying features (same as D04c)
TEMPORAL_FEATURES = [
    "n_sessions_week", "total_kwh_week", "avg_session_duration_min",
    "has_fault_week", "fault_rate_week", "recency", "streak", "cumulative_sessions",
    "avg_kwh_session", "is_user_stop_rate", "tou_peak_fraction", "tou_super_peak_fraction",
    "log_kwh", "avg_temp_week",
    "lag1_n_sessions", "lag1_total_kwh", "lag1_fault_rate", "lag1_recency",
    "lag1_avg_kwh_session", "lag1_user_stop_rate",
    "delta_n_sessions", "delta_total_kwh", "delta_fault_rate", "delta_recency",
    "roll4w_mean_n_sessions", "roll4w_mean_kwh", "roll4w_mean_fault_rate", "roll4w_std_n_sessions",
    "kwh_first_4_weeks", "sessions_first_4_weeks",
    "fault_rate_first_4_weeks", "is_user_stop_rate_first_4_weeks",
]
ALL_TV_FEATURES = CATEGORICAL_FEATURES + TEMPORAL_FEATURES

# Default hyperparams (used if config JSON not available)
DEFAULT_TV_COX_PENALIZER = 0.05
DEFAULT_TV_COX_L1_RATIO  = 0.0
DEFAULT_STATIC_COX_PENALIZER = 0.1

# ---------------------------------------------------------------------------
def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log(msg: str) -> None:
    print(f"  [D22] {msg}", flush=True)


def load_config() -> tuple[dict, dict]:
    with open(SHARED_CFG, "rb") as fh:
        shared = toml_reader.load(fh)
    with open(CONTRACT, "rb") as fh:
        contract = toml_reader.load(fh)
    return shared, contract


def open_db(shared_cfg: dict) -> duckdb.DuckDBPyConnection:
    paths = shared_cfg["paths"]
    db_path = ROOT / paths["output_dir"] / paths["duckdb_filename"]
    if not db_path.exists():
        print(f"ERROR: DuckDB not found at {db_path}.")
        sys.exit(1)
    return duckdb.connect(str(db_path))


def meta_dir_path(shared_cfg: dict) -> Path:
    paths = shared_cfg["paths"]
    return ROOT / paths["output_dir"] / paths["metadata_subdir"]


def load_best_tv_cox_hps(meta_dir: Path, split: str = _SPLIT) -> tuple[float, float]:
    """Load best TV-Cox HPs, preferring split-specific config (saved by D04c)."""
    candidates = ([f"ev_d04c_config{split}.json", "ev_d04c_config.json"] if split
                  else ["ev_d04c_config.json"])
    for fname in candidates:
        cfg_path = meta_dir / fname
        if cfg_path.exists():
            d = json.loads(cfg_path.read_text())
            penalizer = float(d.get("best_penalizer", DEFAULT_TV_COX_PENALIZER))
            l1_ratio  = float(d.get("best_l1_ratio",  DEFAULT_TV_COX_L1_RATIO))
            log(f"TV-Cox HPs loaded from {fname}: penalizer={penalizer}  l1_ratio={l1_ratio}")
            return penalizer, l1_ratio
    log(f"ev_d04c_config not found — using defaults (pen={DEFAULT_TV_COX_PENALIZER})")
    return DEFAULT_TV_COX_PENALIZER, DEFAULT_TV_COX_L1_RATIO


def load_best_static_cox_hps(meta_dir: Path, split: str = _SPLIT) -> float:
    """Load best static CoxPH penalizer, preferring split-specific config (saved by D04)."""
    candidates = ([f"ev_d04_config{split}.json", "ev_d04_config.json"] if split
                  else ["ev_d04_config.json"])
    for fname in candidates:
        cfg_path = meta_dir / fname
        if cfg_path.exists():
            d = json.loads(cfg_path.read_text())
            penalizer = float(d.get("best_penalizer", DEFAULT_STATIC_COX_PENALIZER))
            log(f"Static CoxPH HPs loaded from {fname}: penalizer={penalizer}")
            return penalizer
    log(f"ev_d04_config not found — using default penalizer={DEFAULT_STATIC_COX_PENALIZER}")
    return DEFAULT_STATIC_COX_PENALIZER


# ---------------------------------------------------------------------------
def relabel_static(df: pd.DataFrame, t_weeks: float) -> pd.DataFrame:
    """Apply threshold T to relabel the survival outcome."""
    df = df.copy()
    # delta_T = 1 iff original event occurred on or before the threshold
    df["delta"] = ((df[EVENT_COL].astype(int) == 1) & (df[DURATION_COL].astype(float) <= t_weeks)).astype(int)
    # Cap duration at threshold (landmark analysis)
    df[DURATION_COL] = np.minimum(df[DURATION_COL].astype(float), t_weeks)
    # Ensure minimum duration
    df.loc[df[DURATION_COL] <= 0, DURATION_COL] = 0.1
    return df


def relabel_panel(panel: pd.DataFrame, churned_users_new: set, t_weeks: float) -> pd.DataFrame:
    """Relabel panel for TV-Cox counting-process format under new threshold."""
    panel = panel.copy()
    # Truncate panel at T_weeks
    panel = panel[panel["week"].astype(float) <= t_weeks].copy()
    # Clear event_at_week for users who are now censored (no longer churned under T)
    panel.loc[~panel[ID_COL].astype(str).isin(churned_users_new), "event_at_week"] = 0
    return panel


# ---------------------------------------------------------------------------
def build_preprocessor(avail_feats: list[str], cat_feats: list[str]) -> ColumnTransformer:
    cat_avail = [f for f in cat_feats if f in avail_feats]
    num_avail = [f for f in avail_feats if f not in cat_feats]
    transformers = []
    if num_avail:
        transformers.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scl", StandardScaler()),
        ]), num_avail))
    if cat_avail:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_avail))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def build_counting_df(
    panel: pd.DataFrame,
    avail_feats: list[str],
    preprocessor: ColumnTransformer,
    fit: bool = False,
) -> pd.DataFrame:
    """Build lifelines counting-process DataFrame."""
    panel = panel.sort_values([ID_COL, "week"]).copy()
    for col in avail_feats:
        if col in TEMPORAL_FEATURES and col in panel.columns:
            panel[col] = pd.to_numeric(panel[col], errors="coerce")
        elif col in CATEGORICAL_FEATURES and col in panel.columns:
            panel[col] = panel[col].astype(str)

    feat_vals = (
        preprocessor.fit_transform(panel[avail_feats])
        if fit
        else preprocessor.transform(panel[avail_feats])
    )
    feat_vals = np.clip(np.asarray(feat_vals, dtype=float), -5.0, 5.0)
    feat_names = preprocessor.get_feature_names_out().tolist()
    cp_df = pd.DataFrame(feat_vals, columns=feat_names, index=panel.index)
    cp_df[ID_COL] = panel[ID_COL].values
    cp_df["start"] = (panel["week"] - 1).clip(lower=0).values
    cp_df["stop"]  = panel["week"].values
    cp_df["event"] = panel["event_at_week"].astype(int).values
    mask = cp_df["stop"] <= cp_df["start"]
    if mask.any():
        cp_df.loc[mask, "stop"] = cp_df.loc[mask, "start"] + 0.5
    return cp_df


# ---------------------------------------------------------------------------
def retrain_tv_cox(
    train_panel_r: pd.DataFrame,
    test_panel_r: pd.DataFrame,
    train_static_r: pd.DataFrame,
    test_static_r: pd.DataFrame,
    penalizer: float,
    l1_ratio: float,
    label: str,
) -> dict:
    """Retrain TV-Cox with relabeled data and return C-index."""
    log(f"  Retraining TV-Cox [{label}] ...")
    avail_feats = [f for f in ALL_TV_FEATURES if f in train_panel_r.columns]
    preprocessor = build_preprocessor(avail_feats, CATEGORICAL_FEATURES)
    train_cp = build_counting_df(train_panel_r, avail_feats, preprocessor, fit=True)
    feat_names = preprocessor.get_feature_names_out().tolist()

    train_user = (
        train_static_r[[ID_COL, DURATION_COL, EVENT_COL]]
        .copy()
        .set_index(ID_COL)
    )
    test_user = (
        test_static_r[[ID_COL, DURATION_COL, EVENT_COL]]
        .copy()
        .set_index(ID_COL)
    )

    penalizer_fallbacks = [penalizer, 0.1, 0.5, 1.0, 5.0]
    ctv_final = None
    for pen in penalizer_fallbacks:
        try:
            _ctv = CoxTimeVaryingFitter(penalizer=pen, l1_ratio=0.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _ctv.fit(
                    train_cp,
                    id_col=ID_COL, event_col="event",
                    start_col="start", stop_col="stop",
                )
            ctv_final = _ctv
            log(f"    TV-Cox [{label}] converged: penalizer={pen}")
            break
        except Exception as exc:
            log(f"    TV-Cox [{label}] pen={pen} failed: {exc}")

    if ctv_final is None:
        log(f"  ⚠ TV-Cox [{label}] all fits failed — returning nan")
        return {"c_index": float("nan"), "error": "all_penalizer_fallbacks_failed"}

    test_cp = build_counting_df(test_panel_r, avail_feats, preprocessor, fit=False)
    test_last = (
        test_cp.sort_values([ID_COL, "stop"])
        .groupby(ID_COL, sort=False).last()
        .reset_index()
    )
    # Use original index type (avoid str/int mismatch in reindex and .loc[])
    user_ids_test = test_user.index.to_numpy()
    test_last_aligned = test_last.set_index(ID_COL).reindex(user_ids_test)

    # feat_names match params_.index (no formula → lifelines uses raw column names)
    # Fill NaN (users absent from truncated panel) with 0 (post-normalization mean)
    feat_matrix = test_last_aligned[feat_names].fillna(0.0)
    ph_test = ctv_final.predict_partial_hazard(feat_matrix).to_numpy(dtype=float).flatten()

    durations_test = test_user.loc[user_ids_test, DURATION_COL].astype(float).to_numpy()
    events_test    = test_user.loc[user_ids_test, EVENT_COL].astype(bool).to_numpy()

    # Concordance requires at least one event and one non-event
    if events_test.sum() == 0 or (~events_test).sum() == 0:
        log(f"  ⚠ TV-Cox [{label}] test set has no variance in events — returning nan")
        return {"c_index": float("nan"), "error": "no_events_in_test"}

    ci, *_ = concordance_index_censored(events_test, durations_test, ph_test)
    c_index = float(ci)
    log(f"  TV-Cox [{label}] C-index = {c_index:.4f}")
    return {"c_index": c_index}


def retrain_static_cox(
    train_static_r: pd.DataFrame,
    test_static_r: pd.DataFrame,
    penalizer: float,
    label: str,
) -> dict:
    """Retrain static CoxPH with relabeled data and return C-index."""
    log(f"  Retraining Static CoxPH [{label}] ...")
    avail_feats = [f for f in ALL_STATIC_FEATURES if f in train_static_r.columns]
    preprocessor = build_preprocessor(avail_feats, CATEGORICAL_FEATURES)

    train_X = preprocessor.fit_transform(train_static_r[avail_feats])
    test_X  = preprocessor.transform(test_static_r[avail_feats])
    feat_names = preprocessor.get_feature_names_out().tolist()

    train_T = train_static_r[DURATION_COL].astype(float).to_numpy()
    train_E = train_static_r[EVENT_COL].astype(bool).to_numpy()
    test_T  = test_static_r[DURATION_COL].astype(float).to_numpy()
    test_E  = test_static_r[EVENT_COL].astype(bool).to_numpy()

    train_X = np.clip(np.asarray(train_X, dtype=float), -5.0, 5.0)
    test_X  = np.clip(np.asarray(test_X,  dtype=float), -5.0, 5.0)

    train_df = pd.DataFrame(train_X, columns=feat_names)
    train_df[DURATION_COL] = train_T
    train_df[EVENT_COL]    = train_E.astype(int)

    penalizer_fallbacks = [penalizer, 0.1, 0.5, 1.0, 5.0]
    cph_final = None
    for pen in penalizer_fallbacks:
        try:
            _cph = CoxPHFitter(penalizer=pen)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _cph.fit(train_df, duration_col=DURATION_COL, event_col=EVENT_COL)
            cph_final = _cph
            log(f"    Static CoxPH [{label}] converged: penalizer={pen}")
            break
        except Exception as exc:
            log(f"    Static CoxPH [{label}] pen={pen} failed: {exc}")

    if cph_final is None:
        log(f"  ⚠ Static CoxPH [{label}] all fits failed — returning nan")
        return {"c_index": float("nan"), "error": "all_penalizer_fallbacks_failed"}

    test_df = pd.DataFrame(test_X, columns=feat_names)
    lp_test = cph_final.predict_partial_hazard(test_df).to_numpy(dtype=float)

    if test_E.sum() == 0 or (~test_E).sum() == 0:
        log(f"  ⚠ Static CoxPH [{label}] test set has no variance in events — returning nan")
        return {"c_index": float("nan"), "error": "no_events_in_test"}

    ci, *_ = concordance_index_censored(test_E, test_T, lp_test)
    c_index = float(ci)
    log(f"  Static CoxPH [{label}] C-index = {c_index:.4f}")
    return {"c_index": c_index}


# ---------------------------------------------------------------------------
def materialise(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, tbl: str) -> None:
    con.execute(f"DROP TABLE IF EXISTS {tbl}")
    con.register("_tmp", df)
    con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM _tmp")
    con.unregister("_tmp")
    n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    log(f"  {tbl}: {n:,} rows")


# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 70)
    print(f"ev_bench_D_22_label_sensitivity_retrain.py — Stage D22 — {_ts()}")
    print("=" * 70)

    shared_cfg, contract_cfg = load_config()
    con = open_db(shared_cfg)
    mdir = meta_dir_path(shared_cfg)

    # Load C-index baselines from DuckDB (C1, T=90D)
    log(f"Loading enrollment tables  (split suffix='{_SPLIT}') ...")
    train_static = con.execute(f"SELECT * FROM {TRAIN_TABLE}{_SPLIT}").fetchdf()
    val_static   = con.execute(f"SELECT * FROM {VAL_TABLE}{_SPLIT}").fetchdf()
    test_static  = con.execute(f"SELECT * FROM {TEST_TABLE}{_SPLIT}").fetchdf()
    log(f"  train={len(train_static):,}  val={len(val_static):,}  test={len(test_static):,}")

    log("Loading panel (ev_panel_weekly) ...")
    train_panel = con.execute(
        f"SELECT p.* FROM {PANEL_TABLE}{_SPLIT} p "
        f"JOIN {TRAIN_IDS}{_SPLIT} t ON p.UserID = t.UserID"
    ).fetchdf()
    test_panel = con.execute(
        f"SELECT p.* FROM {PANEL_TABLE}{_SPLIT} p "
        f"JOIN {TEST_IDS}{_SPLIT} t ON p.UserID = t.UserID"
    ).fetchdf()
    log(f"  train panel={len(train_panel):,}  test panel={len(test_panel):,}")

    tv_pen, tv_l1 = load_best_tv_cox_hps(mdir, _SPLIT)
    static_pen    = load_best_static_cox_hps(mdir, _SPLIT)

    # Combine train+val for training (mirror D04c which uses all train data)
    trainval_static = pd.concat([train_static, val_static], ignore_index=True)
    # Build panel for train+val by filtering from full panel
    trainval_ids = set(trainval_static[ID_COL].astype(str))
    trainval_panel = train_panel[
        train_panel[ID_COL].astype(str).isin(trainval_ids)
    ].reset_index(drop=True)
    log(f"  trainval combined: {len(trainval_static):,} users  panel rows={len(trainval_panel):,}")

    results: list[dict] = []

    for t_days in THRESHOLDS_DAYS:
        t_weeks = t_days / 7.0
        label   = f"{t_days}D"
        print(f"\n{'─'*60}")
        print(f"[D22] Threshold = {t_days}D  ({t_weeks:.2f} weeks)")
        print(f"{'─'*60}")

        # Relabel enrollment tables
        trainval_r  = relabel_static(trainval_static, t_weeks)
        test_r      = relabel_static(test_static,     t_weeks)

        n_train_ev  = int(trainval_r[EVENT_COL].sum())
        n_test_ev   = int(test_r[EVENT_COL].sum())
        train_rate  = float(n_train_ev / max(len(trainval_r), 1))
        test_rate   = float(n_test_ev  / max(len(test_r),  1))
        log(f"  trainval events: {n_train_ev:,}  ({train_rate:.1%})")
        log(f"  test    events: {n_test_ev:,}  ({test_rate:.1%})")

        # Relabel panel
        churned_users_new = set(
            trainval_r.loc[trainval_r[EVENT_COL] == 1, ID_COL].astype(str)
        )
        churned_test_new = set(
            test_r.loc[test_r[EVENT_COL] == 1, ID_COL].astype(str)
        )
        trainval_panel_r = relabel_panel(trainval_panel, churned_users_new, t_weeks)
        test_panel_r     = relabel_panel(test_panel,     churned_test_new,  t_weeks)

        # --- TV-Cox ---
        try:
            res_tv = retrain_tv_cox(
                trainval_panel_r, test_panel_r,
                trainval_r, test_r,
                tv_pen, tv_l1, label,
            )
        except Exception as exc:
            log(f"  TV-Cox [{label}] raised exception: {exc}")
            res_tv = {"c_index": float("nan"), "error": str(exc)}

        results.append({
            "threshold_days":   t_days,
            "model":            "tv_cox_d04c",
            "c_index":          res_tv.get("c_index"),
            "n_train_events":   n_train_ev,
            "train_churn_rate": round(train_rate, 4),
            "n_test_events":    n_test_ev,
            "test_churn_rate":  round(test_rate, 4),
            "note":             res_tv.get("error", ""),
        })

        # --- Static CoxPH ---
        try:
            res_sc = retrain_static_cox(trainval_r, test_r, static_pen, label)
        except Exception as exc:
            log(f"  Static CoxPH [{label}] raised exception: {exc}")
            res_sc = {"c_index": float("nan"), "error": str(exc)}

        results.append({
            "threshold_days":   t_days,
            "model":            "static_cox_d04",
            "c_index":          res_sc.get("c_index"),
            "n_train_events":   n_train_ev,
            "train_churn_rate": round(train_rate, 4),
            "n_test_events":    n_test_ev,
            "test_churn_rate":  round(test_rate, 4),
            "note":             res_sc.get("error", ""),
        })

        # DeepSurv placeholder (deferred)
        results.append({
            "threshold_days":   t_days,
            "model":            "deepsurv_d05",
            "c_index":          None,
            "n_train_events":   n_train_ev,
            "train_churn_rate": round(train_rate, 4),
            "n_test_events":    n_test_ev,
            "test_churn_rate":  round(test_rate, 4),
            "note":             "deferred — requires pycox environment",
        })

    # Materialise results
    results_df = pd.DataFrame(results)
    materialise(con, results_df, f"ev_d22_label_retrain_results{_SPLIT}")

    audit_row = pd.DataFrame([{
        "stage":            STAGE_ID,
        "generated_at":     _ts(),
        "thresholds_days":  str(THRESHOLDS_DAYS),
        "models":           "tv_cox_d04c, static_cox_d04, deepsurv_d05(deferred)",
        "split_variant":    _SPLIT or "C1",
        "tv_cox_penalizer": tv_pen,
        "tv_cox_l1_ratio":  tv_l1,
        "static_cox_pen":   static_pen,
    }])
    materialise(con, audit_row, f"ev_d22_label_retrain_audit{_SPLIT}")

    con.close()

    print()
    print("=" * 70)
    print("[D22] Stage D22 complete.")
    print()
    print(results_df.to_string(index=False))
    print()
    print(f"     DuckDB tables: ev_d22_label_retrain_results{_SPLIT}, ev_d22_label_retrain_audit{_SPLIT}")
    print("=" * 70)


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
