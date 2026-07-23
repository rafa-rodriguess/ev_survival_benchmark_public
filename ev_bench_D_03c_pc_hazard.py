from __future__ import annotations

"""Stage D03c — PC-Hazard (Kvamme & Borgan 2019) via pycox (Família A).

Bridges D03A (neural discrete-time hazard) ↔ D06 (Poisson piecewise-exponential).
Uses the same dynamic temporal features as D03A (ev_panel_weekly), aggregated
to the last observed week per user (most recent covariates before event/censoring).

pycox.models.PCHazard with LabTransPCHazard:
  - user-level model: x = last-week features, duration, event
  - piecewise constant hazard over num_durations=50 intervals

OOF column  : lp_d03c  (1 - S(52) risk score)
Artefacts   : ev_d03c_net.pt, ev_d03c_preprocessor.joblib,
              d03c_oof.parquet, ev_d03c_config.json
"""

import json
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchtuples as tt
from pycox.evaluation import EvalSurv
from pycox.models import PCHazard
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

STAGE_ID = "D03c"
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
# v2: temporal snapshot + lag/delta/rolling + enrollment anchor
TEMPORAL_FEATURES = [
    # snapshot (v1)
    "week", "n_sessions_week", "total_kwh_week", "avg_session_duration_min",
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
# R2.6 leakage fix: exclude terminal-state / duration-proxy features that
# leak the outcome when the panel is collapsed to a single row per user.
# `week` on the terminal row equals the duration; recency/streak/cumulative_*
# and their lag/delta variants encode how long the user survived.
LEAKY_TERMINAL_FEATURES = [
    "week", "recency", "streak", "cumulative_sessions",
    "lag1_recency", "delta_recency",
]
TEMPORAL_FEATURES = [f for f in TEMPORAL_FEATURES if f not in LEAKY_TERMINAL_FEATURES]
ALL_FEATURES = CATEGORICAL_FEATURES + TEMPORAL_FEATURES
VALIDATION_FRACTION = 0.10
LOW_VARIANCE_THRESHOLD = 1e-12
MODEL_ID = "ev_d03c"
NUM_DURATIONS = 50  # Number of piecewise intervals for PCHazard
# R2.6: landmark week for the enrollment-window snapshot. Features are taken
# as of this week (information available by week LANDMARK_WEEK), and only users
# still at risk at the landmark (observed duration >= LANDMARK_WEEK) are kept.
LANDMARK_WEEK = 4

PCHAZARD_TUNING_GRID: tuple[dict[str, Any], ...] = (
    {"candidate_id":  1, "hidden_layers": [64,  32      ], "dropout": 0.2, "lr": 1e-3, "batch_size":  256, "epochs":  50},
    {"candidate_id":  2, "hidden_layers": [64,  64      ], "dropout": 0.3, "lr": 5e-4, "batch_size":  256, "epochs":  50},
    {"candidate_id":  3, "hidden_layers": [128, 64      ], "dropout": 0.2, "lr": 1e-3, "batch_size":  512, "epochs":  50},
    {"candidate_id":  4, "hidden_layers": [64,  32      ], "dropout": 0.1, "lr": 1e-3, "batch_size":  512, "epochs":  80},
    {"candidate_id":  5, "hidden_layers": [128, 128     ], "dropout": 0.2, "lr": 1e-3, "batch_size":  512, "epochs":  50},
    {"candidate_id":  6, "hidden_layers": [128, 64      ], "dropout": 0.3, "lr": 5e-4, "batch_size":  512, "epochs":  80},
    {"candidate_id":  7, "hidden_layers": [256, 128     ], "dropout": 0.2, "lr": 1e-3, "batch_size":  512, "epochs":  50},
    {"candidate_id":  8, "hidden_layers": [64,  64      ], "dropout": 0.1, "lr": 1e-3, "batch_size": 1024, "epochs":  80},
    {"candidate_id":  9, "hidden_layers": [128, 64      ], "dropout": 0.1, "lr": 5e-4, "batch_size": 1024, "epochs":  80},
    {"candidate_id": 10, "hidden_layers": [256, 128,  64], "dropout": 0.3, "lr": 5e-4, "batch_size":  256, "epochs":  80},
    {"candidate_id": 11, "hidden_layers": [64,  32      ], "dropout": 0.3, "lr": 5e-4, "batch_size": 1024, "epochs": 100},
    {"candidate_id": 12, "hidden_layers": [128, 128,  64], "dropout": 0.2, "lr": 1e-3, "batch_size":  512, "epochs":  80},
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


def build_net(in_features: int, hidden_layers: list[int], out_features: int, dropout: float) -> nn.Module:
    layers: list[nn.Module] = []
    prev = in_features
    for h in hidden_layers:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, out_features))
    return nn.Sequential(*layers)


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
    torch.manual_seed(seed); np.random.seed(seed)
    log_progress("1", f"DuckDB: {duckdb_path}  seed={seed}  n_candidates={len(PCHAZARD_TUNING_GRID)}")
    log_end("1")
    return PipelineContext(PROJECT_ROOT, output_dir, metadata_dir, models_dir, duckdb_path, shared_cfg, mc, seed, cpu_cores, horizons, cal_bins, con)


def load_panel_splits(ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ev_panel_weekly, aggregate to user-level (last-week features)."""
    log_block("2", "Load Família A panel splits → aggregate to user-level")
    require_tables(ctx.con, REQUIRED_UPSTREAM_TABLES)
    train_panel = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p JOIN {TRAIN_IDS_TABLE} t ON p.UserID = t.UserID"
    ).fetchdf()
    test_panel = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p JOIN {TEST_IDS_TABLE} t ON p.UserID = t.UserID"
    ).fetchdf()
    log_progress("2", f"train panel: {train_panel.shape}  test panel: {test_panel.shape}")

    def panel_to_user_level(panel_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], int]:
        """Landmark snapshot at week LANDMARK_WEEK (R2.6 leakage fix).

        The previous implementation collapsed each user to their *last* panel
        row (the event/censoring week), which leaks the outcome: `week` equals
        the duration and recency/streak/cumulative_* encode survival length,
        yielding artefactual near-unity AUC. We instead take the feature
        snapshot as of a fixed landmark (week LANDMARK_WEEK) and restrict the
        cohort to users still at risk at the landmark (observed duration
        >= LANDMARK_WEEK). Leaky terminal-state features are also dropped from
        the feature set (see LEAKY_TERMINAL_FEATURES).
        """
        panel_df = panel_df.sort_values([ID_COL, "week"])
        available_features = [f for f in ALL_FEATURES if f in panel_df.columns]
        # Duration and event per user (constant per user in the panel)
        user_summary = panel_df.groupby(ID_COL, sort=False).agg(
            duration=(DURATION_COL, "first"),
            event=(EVENT_COL, "first"),
        ).reset_index()
        n_total = len(user_summary)
        # Landmark restriction: keep users still at risk at the landmark week
        at_risk = user_summary["duration"] >= float(LANDMARK_WEEK)
        n_excluded = int((~at_risk).sum())
        user_summary = user_summary[at_risk].copy()
        # Feature snapshot as of the landmark: last panel row with week <= LANDMARK_WEEK
        lm_panel = panel_df[panel_df["week"] <= LANDMARK_WEEK]
        landmark_rows = lm_panel.groupby(ID_COL, sort=False).last().reset_index()
        # Clamping
        user_summary.loc[user_summary["duration"] <= 0, "duration"] = 0.5
        result = user_summary.merge(landmark_rows[[ID_COL] + available_features], on=ID_COL, how="left")
        log_progress("2", f"landmark week={LANDMARK_WEEK}: excluded {n_excluded}/{n_total} "
                            f"({100.0*n_excluded/max(n_total,1):.1f}%) early-exit users not at risk at landmark")
        return result, available_features, n_excluded

    train_df, avail_feats, n_excl_train = panel_to_user_level(train_panel)
    test_df, _, n_excl_test = panel_to_user_level(test_panel)

    log_progress("2", f"train users: {len(train_df):,}  events={int(train_df['event'].sum())}")
    log_progress("2", f"test users:  {len(test_df):,}   events={int(test_df['event'].sum())}")
    log_progress("2", f"Available features ({len(avail_feats)}): {avail_feats}")

    audit_df = pd.DataFrame({"key": ["stage", "train_users", "test_users", "n_features", "feature_source",
                                      "landmark_week", "early_exit_excluded_train", "early_exit_excluded_test"],
                              "value": [STAGE_ID, str(len(train_df)), str(len(test_df)),
                                        str(len(avail_feats)),
                                        f"ev_panel_weekly landmark week-{LANDMARK_WEEK} snapshot (leakage-guarded)",
                                        str(LANDMARK_WEEK), str(n_excl_train), str(n_excl_test)]})
    materialize_table(ctx.con, audit_df, "ev_d03c_treatment_audit")
    feature_manifest_df = pd.DataFrame({"feature_name": avail_feats,
                                         "role": ["categorical" if f in CATEGORICAL_FEATURES else "temporal" for f in avail_feats]})
    materialize_table(ctx.con, feature_manifest_df, "ev_d03c_feature_manifest")
    log_end("2")
    return train_df, test_df, avail_feats


def tune_fit_evaluate(ctx, train_df, test_df, avail_feats) -> None:
    log_block("3", "Tune, fit, and evaluate PCHazard (Família A)")
    cat_feats_avail = [f for f in CATEGORICAL_FEATURES if f in avail_feats]
    num_feats_avail = [f for f in avail_feats if f not in CATEGORICAL_FEATURES]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), num_feats_avail),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_feats_avail),
    ] if cat_feats_avail else [
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), num_feats_avail),
    ], remainder="drop", verbose_feature_names_out=True)
    X_train_enc = np.asarray(preprocessor.fit_transform(train_df[avail_feats]), dtype=np.float32)
    X_test_enc = np.asarray(preprocessor.transform(test_df[avail_feats]), dtype=np.float32)
    feature_names_enc = preprocessor.get_feature_names_out().tolist()
    X_train, X_test, feature_names_out, dropped = apply_low_variance_filter(X_train_enc, X_test_enc, feature_names_enc)
    X_train = X_train.astype(np.float32); X_test = X_test.astype(np.float32)

    durations_train = train_df["duration"].astype(float).to_numpy()
    events_train = train_df["event"].astype(int).to_numpy()
    durations_test = test_df["duration"].astype(float).to_numpy()
    events_test = test_df["event"].astype(int).to_numpy()
    user_ids_train = train_df[ID_COL].astype(str).to_numpy()
    user_ids_test = test_df[ID_COL].astype(str).to_numpy()
    y_train_surv = Surv.from_arrays(event=events_train.astype(bool), time=durations_train)
    y_test_surv = Surv.from_arrays(event=events_test.astype(bool), time=durations_test)

    # Discretize time labels for PCHazard (returns 3-tuple: idx, events, interval_frac)
    labtrans = PCHazard.label_transform(NUM_DURATIONS, scheme="quantiles")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        target_train = labtrans.fit_transform(durations_train.astype(np.float32), events_train.astype(np.float32))
    dur_disc, events_disc, interval_disc = target_train

    splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=ctx.seed)
    sub_idx, val_idx = next(splitter.split(X_train, events_train, groups=user_ids_train))

    x_sub = X_train[sub_idx]; y_sub = (dur_disc[sub_idx], events_disc[sub_idx], interval_disc[sub_idx])
    x_val = X_train[val_idx]; val_durations = durations_train[val_idx]; val_events = events_train[val_idx]

    log_progress("3", f"Tuning {len(PCHAZARD_TUNING_GRID)} candidates  in_features={X_train.shape[1]}  num_durations={NUM_DURATIONS}")
    tuning_rows = []
    for c in PCHAZARD_TUNING_GRID:
        try:
            net = build_net(X_train.shape[1], c["hidden_layers"], labtrans.out_features, c["dropout"])
            model = PCHazard(net, tt.optim.Adam(c["lr"]), duration_index=labtrans.cuts)
            model.fit(x_sub, y_sub, batch_size=c["batch_size"], epochs=c["epochs"], verbose=False)
            surv_val = model.predict_surv_df(x_val)
            ev = EvalSurv(surv=surv_val, durations=val_durations, events=val_events, censor_surv="km")
            ci = float(ev.concordance_td())
        except Exception as exc:
            ci = float("nan"); log_progress("3", f"  cid={c['candidate_id']} failed: {exc}")
        tuning_rows.append({"candidate_id": c["candidate_id"], "hidden_layers": str(c["hidden_layers"]),
                            "dropout": c["dropout"], "lr": c["lr"], "batch_size": c["batch_size"],
                            "epochs": c["epochs"], "val_ci": ci})
        log_progress("3", f"  cid={c['candidate_id']}  layers={c['hidden_layers']}  val_ci={ci:.4f}" if np.isfinite(ci) else f"  cid={c['candidate_id']}  FAILED")

    valid_rows = [r for r in tuning_rows if np.isfinite(r["val_ci"])]
    if not valid_rows: raise RuntimeError("All PCHazard candidates failed.")
    best = max(valid_rows, key=lambda r: (r["val_ci"], -r["candidate_id"]))
    materialize_table(ctx.con, pd.DataFrame(tuning_rows).sort_values("val_ci", ascending=False).reset_index(drop=True), "ev_d03c_tuning_results")
    log_progress("3", f"Best: cid={best['candidate_id']}  layers={best['hidden_layers']}  ci={best['val_ci']:.4f}")

    log_progress("3", "Fitting final PCHazard on full training set")
    best_c = PCHAZARD_TUNING_GRID[int(best["candidate_id"]) - 1]
    net_final = build_net(X_train.shape[1], best_c["hidden_layers"], labtrans.out_features, best_c["dropout"])
    model_final = PCHazard(net_final, tt.optim.Adam(best_c["lr"]), duration_index=labtrans.cuts)
    model_final.fit(X_train, (dur_disc, events_disc, interval_disc), batch_size=best_c["batch_size"], epochs=best_c["epochs"], verbose=False)

    log_progress("3", "Generating survival surface on test set")
    surv_wide = model_final.predict_surv_df(X_test)
    surv_wide.columns = pd.Index(user_ids_test)
    surv_wide.index = surv_wide.index.astype(float)

    eval_surv = EvalSurv(surv=surv_wide, durations=durations_test, events=events_test, censor_surv="km")
    c_index = float(eval_surv.concordance_td())

    max_t_surv = float(surv_wide.index.max())
    # T2 Onda 2: standardized brier_grid bounded by test duration (inclusive upper bound)
    # R2.6: with the week-LANDMARK_WEEK snapshot, the minimum observed duration is
    # >= LANDMARK_WEEK, so the Brier grid must start strictly within the test
    # follow-up window (sksurv requires all times to lie inside [t_min, t_max)).
    _min_brier_week = max(1, int(np.ceil(float(durations_test.min()))) + 1)
    _max_brier_week = int(min(max(ctx.benchmark_horizons), int(np.floor(durations_test.max())) - 1, int(np.floor(max_t_surv))))
    brier_grid = np.arange(_min_brier_week, _max_brier_week + 1, dtype=int)
    if len(brier_grid) < 2: brier_grid = np.arange(_min_brier_week, max(_min_brier_week + 2, int(np.floor(max_t_surv))), dtype=int)
    surv_brier_mat = np.column_stack([
        np.interp(brier_grid.astype(float), surv_wide.index.values, surv_wide[uid].values) for uid in user_ids_test
    ]).T
    try:
        brier_times, brier_scores = sksurv_brier_score(y_train_surv, y_test_surv, surv_brier_mat, brier_grid.astype(float))
        if len(brier_times) < 2: ibs = float(brier_scores[0]); ibs_note = "single_time"
        else:
            ibs = float(np.trapezoid(brier_scores.astype(float), brier_times.astype(float)) / (float(brier_times[-1]) - float(brier_times[0])))
            ibs_note = "integrated_brier_score"
    except Exception as e:
        log_progress("3", f"WARNING: Brier failed ({e}); NaN"); ibs = float("nan"); ibs_note = "brier_failed"
    log_progress("3", f"C-index={c_index:.4f}  IBS={ibs:.4f}")

    # ── CRT-013: Independent IBS cross-verification ───────────────────────────
    # Primary IBS uses sksurv IPCW + trapezoid integration (above).
    # Cross-check with pycox EvalSurv KM-censoring correction and grid sensitivity.
    ibs_pycox = float("nan")
    ibs_grid_sensitivity: dict[str, float] = {}
    try:
        _bs_series = eval_surv.brier_score(brier_grid.astype(float))
        _bs_times = _bs_series.index.values.astype(float)
        _bs_scores = _bs_series.values.astype(float)
        ibs_pycox = float(np.trapezoid(_bs_scores, _bs_times) / (_bs_times[-1] - _bs_times[0]))
        log_progress("3", f"[VERIFY] PC-Hazard pycox-EvalSurv IBS (KM cens): {ibs_pycox:.4f}")
        log_progress("3", f"[VERIFY] PC-Hazard sksurv-IPCW IBS (primary):   {ibs:.4f}")
        diff = abs(ibs - ibs_pycox)
        if diff > 0.005:
            log_progress("3", f"[VERIFY] WARNING: IBS discrepancy > 0.005 (diff={diff:.4f}) — investigate censoring correction")
        else:
            log_progress("3", f"[VERIFY] IBS methods agree within tolerance (diff={diff:.4f})")
    except Exception as _e:
        log_progress("3", f"[VERIFY] pycox EvalSurv IBS failed: {_e}")

    # Grid sensitivity: coarse / medium (current) / fine
    for _label, _n in [("coarse_20", 20), ("medium_current", len(brier_grid)), ("fine_100", 100)]:
        try:
            _t = np.linspace(float(brier_grid[0]), float(brier_grid[-1]), _n)
            _s = np.column_stack([
                np.interp(_t, surv_wide.index.values, surv_wide[uid].values) for uid in user_ids_test
            ]).T
            _bt, _bs = sksurv_brier_score(y_train_surv, y_test_surv, _s, _t)
            _ibs_g = float(np.trapezoid(_bs.astype(float), _bt.astype(float)) / (float(_bt[-1]) - float(_bt[0]))) if len(_bt) >= 2 else float(_bs[0])
            ibs_grid_sensitivity[_label] = _ibs_g
            log_progress("3", f"[VERIFY] IBS grid-sensitivity {_label}: {_ibs_g:.4f}")
        except Exception as _ge:
            ibs_grid_sensitivity[_label] = float("nan")
            log_progress("3", f"[VERIFY] IBS grid-sensitivity {_label} failed: {_ge}")
    # ─────────────────────────────────────────────────────────────────────────

    materialize_table(ctx.con, pd.DataFrame([{"metric_name": "c_index", "metric_value": c_index, "notes": "pycox_concordance_td"},
                                              {"metric_name": "ibs", "metric_value": ibs, "notes": ibs_note},
                                              {"metric_name": "ibs_pycox_evalsurv", "metric_value": ibs_pycox, "notes": "km_censoring_cross_check"}]), "ev_d03c_primary_metrics")
    try:
        brier_df = (pd.DataFrame({"horizon_week": brier_times.astype(int), "brier_score": brier_scores.astype(float)})
                    .loc[lambda df: df["horizon_week"].isin(ctx.benchmark_horizons)].reset_index(drop=True))
    except: brier_df = pd.DataFrame(columns=["horizon_week", "brier_score"])
    materialize_table(ctx.con, brier_df, "ev_d03c_brier_by_horizon")

    support_rows, sec_rows, cal_bin_rows = [], [], []
    pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test})
    max_ipcw_time = durations_train[events_train == 0].max() if (events_train == 0).any() else durations_train.max()
    from sklearn.metrics import roc_auc_score
    for h in ctx.benchmark_horizons:
        h_float = min(float(h), max_t_surv)
        surv_at_h = np.array([np.interp(float(h_float), surv_wide.index.values, surv_wide[uid].values) for uid in user_ids_test])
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

    materialize_table(ctx.con, pd.DataFrame(support_rows), "ev_d03c_support_by_horizon")
    materialize_table(ctx.con, pd.DataFrame(sec_rows), "ev_d03c_secondary_metrics")
    materialize_table(ctx.con, pd.DataFrame(cal_bin_rows), "ev_d03c_calibration_bins")
    cal_summary = (pd.DataFrame(cal_bin_rows).assign(abs_err=lambda df: (df["mean_pred_risk"] - df["observed_rate"]).abs())
                   .groupby("horizon_week", as_index=False).agg(mean_ace=("abs_err", "mean"), n_bins=("bin_index", "count")))
    materialize_table(ctx.con, cal_summary, "ev_d03c_calibration_summary")

    test_pred_df = pd.DataFrame({"UserID": user_ids_test, "duration": durations_test, "event": events_test})
    for h in ctx.benchmark_horizons:
        h_float = min(float(h), max_t_surv)
        surv_at_h = np.array([np.interp(float(h_float), surv_wide.index.values, surv_wide[uid].values) for uid in user_ids_test])
        test_pred_df[f"pred_survival_{h}w"] = surv_at_h
        test_pred_df[f"pred_risk_{h}w"] = 1.0 - surv_at_h
    materialize_table(ctx.con, test_pred_df, "ev_d03c_test_predictions")


    # ── Val-set predictions ───────────────────────────────────────────────────
    log_progress("3", "Generating val-set predictions (lp_d03c)")
    val_panel_raw = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p JOIN ev_val_ids v ON p.UserID = v.UserID"
    ).fetchdf().sort_values([ID_COL, "week"])
    # R2.6: use the same leakage-guarded landmark snapshot as train/test
    val_summary = val_panel_raw.groupby(ID_COL, sort=False).agg(
        duration=(DURATION_COL, "first"), event=(EVENT_COL, "first")
    ).reset_index()
    val_summary = val_summary[val_summary["duration"] >= float(LANDMARK_WEEK)].copy()
    val_landmark = (val_panel_raw[val_panel_raw["week"] <= LANDMARK_WEEK]
                    .groupby(ID_COL, sort=False).last().reset_index())
    val_summary.loc[val_summary["duration"] <= 0, "duration"] = 0.5
    val_df_user = val_summary.merge(val_landmark[[ID_COL] + avail_feats], on=ID_COL, how="left")
    X_val_enc = np.asarray(preprocessor.transform(val_df_user[avail_feats]), dtype=np.float32)
    keep_mask = np.var(X_train_enc, axis=0) > LOW_VARIANCE_THRESHOLD
    X_val = X_val_enc[:, keep_mask].astype(np.float32)
    user_ids_val = val_df_user[ID_COL].astype(str).to_numpy()
    surv_val = model_final.predict_surv_df(X_val)
    surv_val.columns = pd.Index(user_ids_val)
    surv_val.index = surv_val.index.astype(float)
    max_t_val = float(surv_val.index.max())
    h_val = min(max(ctx.benchmark_horizons), int(max_t_val))
    oof_risk_val = np.array([np.interp(float(h_val), surv_val.index.values, surv_val[uid].values) for uid in user_ids_val])
    val_pred_df = pd.DataFrame({"UserID": user_ids_val, "lp_d03c": 1.0 - oof_risk_val})
    val_pred_path = ctx.models_dir / f"d03c_val_pred{_SPLIT}.parquet"
    val_pred_df.to_parquet(val_pred_path, index=False)
    print_artifact(f"d03c_val_pred{_SPLIT}", str(val_pred_path))

    net_path = ctx.models_dir / f"{MODEL_ID}_net.pt"
    torch.save(model_final.net.state_dict(), str(net_path))
    joblib.dump(preprocessor, ctx.models_dir / f"{MODEL_ID}_preprocessor.joblib")
    print_artifact("net_state_dict", str(net_path))

    meta = {"stage": STAGE_ID, "script": SCRIPT_NAME, "run_timestamp": _ts(), "seed": ctx.seed,
            "model_family": "pchazard_neural", "data_source": "ev_panel_weekly (last-week features)",
            "num_durations": NUM_DURATIONS, "best_hidden_layers": str(best["hidden_layers"]),
            "best_dropout": float(best["dropout"]), "best_lr": float(best["lr"]),
            "best_val_ci": float(best["val_ci"]),
            "n_features": len(avail_feats), "n_features_encoded": len(feature_names_enc),
            "train_users": int(len(train_df)), "test_users": int(len(test_df)),
            "c_index": c_index, "ibs": ibs, "benchmark_horizons": ctx.benchmark_horizons,
            "ibs_sksurv_verification": ibs,
            "ibs_pycox_evalsurv": ibs_pycox,
            "ibs_grid_sensitivity": ibs_grid_sensitivity}
    save_json(meta, ctx.metadata_dir / "ev_d03c_config.json")
    print_artifact("metadata", str(ctx.metadata_dir / "ev_d03c_config.json"))
    log_progress("3", f"D03c complete — C-index={c_index:.4f}  IBS={ibs:.4f}")
    log_end("3")


def main() -> None:
    log_block("0", f"{STAGE_ID} — PC-Hazard (Família A panel → last-week features)")
    ctx = initialise_context()
    train_df, test_df, avail_feats = load_panel_splits(ctx)
    tune_fit_evaluate(ctx, train_df, test_df, avail_feats)
    ctx.con.close()
    log_block("FIN", f"{STAGE_ID} finished successfully — exit 0")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
