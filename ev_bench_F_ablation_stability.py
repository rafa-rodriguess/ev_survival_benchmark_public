from __future__ import annotations

"""Stage F — Ablation & Stability

Three ablation axes (see next_paper.md §14.4):

  F1 — Feature ablation on D04c (TV-Cox) and D03c (PCHazard):
       Assesses the value of v2 trajectory features (lag-1, delta, rolling)
       across two architecturally distinct Família A models with identical
       feature sets. If BOTH degrade, the claim is architecture-invariant.

  F2 — Feature ablation on D05 (DeepSurv):
       Assesses the value of weather (avg_temp_first_4_weeks) and seasonality
       (first_session_month) in Família B comparable models.

  F3 — Leave-one-out ensemble (zero model retraining):
       Re-fits Ridge-Cox meta-learner on 9-of-10 OOF columns; ΔC-index
       measures marginal contribution of each ensemble member.

HPs are fixed to best values from original runs (read from saved JSON configs).
Only the input feature set varies — standard ablation protocol.

DuckDB outputs:
  ev_f1_ablation_d04c    — D04c C-index per variant
  ev_f1_ablation_d03c    — D03c C-index per variant
  ev_f2_ablation_d05     — D05 C-index per variant
  ev_f3_loo_ensemble     — LOO ΔC-index per ensemble member
  ev_f_ablation_summary  — combined summary (all models × all variants)
  ev_f_ablation_metadata — run provenance
"""

import json
import random
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchtuples as tt
from lifelines import CoxTimeVaryingFitter
from pycox.evaluation import EvalSurv
from pycox.models import CoxPH, PCHazard
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, integrated_brier_score
from sksurv.util import Surv
from ev_exec_log import log_exec
import os as _os

if sys.version_info >= (3, 11):
    import tomllib as toml_reader
else:
    import tomli as toml_reader

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STAGE_ID = "F"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"
CONTRACT_FILE = "benchmark_modeling_contract_ev.toml"

_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")  # "" = C1 user-stratified; "_c2" = chronological
PANEL_TABLE = f"ev_panel_weekly{_SPLIT}"
TRAIN_IDS_TABLE = f"ev_train_ids{_SPLIT}"
TEST_IDS_TABLE = f"ev_test_ids{_SPLIT}"
ENROLL_TRAIN_TABLE = f"ev_enrollment_static_train{_SPLIT}"
ENROLL_TEST_TABLE = f"ev_enrollment_static_test{_SPLIT}"

DURATION_COL = "event_time_weeks"
EVENT_COL = "delta"
ID_COL = "UserID"

# Feature contracts (matching D04c / D03c exactly)
CATEGORICAL_FEATURES = ["location_group"]
TEMPORAL_FEATURES_D04C = [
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
# D03c adds "week" at position 0 (it's a feature in PCHazard, not the time axis)
# R2.6 leakage fix: under the corrected, leakage-guarded PC-Hazard specification
# (see ev_bench_D_03c_pc_hazard.py) the terminal-state / duration-proxy features
# are excluded because, when the panel is collapsed to a single row per user,
# `week` equals the duration and recency/streak/cumulative_* (and their lag/delta
# variants) encode how long the user survived. The ablation must use the SAME
# leakage-guarded contract so Table~\ref{tab:ablation-pchazard} is consistent
# with the reported PC-Hazard model.
LEAKY_TERMINAL_FEATURES_D03C = [
    "week", "recency", "streak", "cumulative_sessions",
    "lag1_recency", "delta_recency",
]
# Landmark week for the D03c enrollment-window snapshot (features taken as of
# week LANDMARK_WEEK_D03C; only users still at risk at the landmark are kept).
LANDMARK_WEEK_D03C = 4
TEMPORAL_FEATURES_D03C = [
    f for f in (["week"] + TEMPORAL_FEATURES_D04C) if f not in LEAKY_TERMINAL_FEATURES_D03C
]

ALL_FEATURES_D04C = CATEGORICAL_FEATURES + TEMPORAL_FEATURES_D04C
ALL_FEATURES_D03C = CATEGORICAL_FEATURES + TEMPORAL_FEATURES_D03C

# D05 enrollment-level features
D05_CATEGORICAL = ["location_group"]
D05_NUMERIC = [
    "kwh_first_4_weeks", "sessions_first_4_weeks", "avg_temp_first_4_weeks",
    "fault_rate_first_4_weeks", "is_user_stop_rate_first_4_weeks", "first_session_month",
]
ALL_FEATURES_D05 = D05_CATEGORICAL + D05_NUMERIC

# ---------------------------------------------------------------------------
# Ablation variant definitions
# ---------------------------------------------------------------------------
# Features to drop per variant (applied to D04c and D03c full feature lists)
_TRAJ = [
    "lag1_n_sessions", "lag1_total_kwh", "lag1_fault_rate", "lag1_recency",
    "lag1_avg_kwh_session", "lag1_user_stop_rate",
    "delta_n_sessions", "delta_total_kwh", "delta_fault_rate", "delta_recency",
    "roll4w_mean_n_sessions", "roll4w_mean_kwh", "roll4w_mean_fault_rate", "roll4w_std_n_sessions",
]
_RECENCY_STATE = ["recency", "streak", "cumulative_sessions"]
_RECENCY_ONLY        = ["recency", "lag1_recency", "delta_recency"]  # CRT-011: isolated recency ablation
_RECENCY_REGULARITY  = ["recency", "lag1_recency", "delta_recency", "streak", "cumulative_sessions"]  # CRT-010/012: GRP-3
_WEEKLY_SNAPSHOT = [
    "n_sessions_week", "total_kwh_week", "avg_session_duration_min",
    "has_fault_week", "fault_rate_week", "recency", "streak", "cumulative_sessions",
    "avg_kwh_session", "is_user_stop_rate", "tou_peak_fraction", "tou_super_peak_fraction",
    "log_kwh", "avg_temp_week",
]

# For D04c: no_trajectory, no_recency_time, no_recency_only, static_only
# For D03c: same + also removes "week" in static_only
VARIANTS_DYNAMIC = {
    "full_v2":          [],
    "no_trajectory":    _TRAJ,
    "no_recency_time":  _TRAJ + _RECENCY_STATE,
    "no_recency_only":       _RECENCY_ONLY,                         # isolated: remove 3 recency features only
    "no_recency_regularity": _RECENCY_REGULARITY,                  # CRT-010/012 GRP-3: all engagement-proximity
    "static_only":           _WEEKLY_SNAPSHOT + _TRAJ + ["week"],  # keeps only enrollment anchors
}

# For D03c under the leakage-guarded contract: the recency/time features are
# excluded from the full model (they were the leakage source), so the recency
# ablation variants are no longer applicable. Only the trajectory and static
# ablations remain meaningful. `week` is already excluded, so static_only just
# drops the weekly snapshot + trajectory blocks, keeping enrollment anchors.
VARIANTS_D03C = {
    "full_v2":       [],
    "no_trajectory": _TRAJ,
    "static_only":   _WEEKLY_SNAPSHOT + _TRAJ,
}

# For D05
VARIANTS_D05 = {
    "full":             [],
    "no_temp":          ["avg_temp_first_4_weeks"],
    "no_month":         ["first_session_month"],
    "no_temp_no_month": ["avg_temp_first_4_weeks", "first_session_month"],
}

# LOO Ridge-Cox hyperparameters (same as D19C candidate 4 — the only valid config since l1_ratio=0.0 is
# unsupported by CoxnetSurvivalAnalysis; must use l1_ratio>0)
RIDGE_LOO_ALPHA = 0.1  # matches D19C
RIDGE_LOO_L1_RATIO = 0.1  # matches D19C (mild ElasticNet; effectively Ridge at this alpha)

NUM_DURATIONS_D03C = 50  # piecewise intervals, same as D03c original

LOW_VARIANCE_THRESHOLD = 1e-12
PCHAZARD_IBS_HORIZONS = np.array([4.0, 8.0, 12.0, 24.0, 52.0], dtype=float)


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------
@dataclass
class PipelineContext:
    project_root: Path; output_dir: Path; metadata_dir: Path; models_dir: Path
    duckdb_path: Path; shared_config: dict[str, Any]
    seed: int; benchmark_horizons: list[int]
    # Fixed HPs loaded from original run configs
    d04c_penalizer: float
    d03c_hidden_layers: list[int]; d03c_dropout: float; d03c_lr: float; d03c_epochs: int
    d05_hidden_dims: list[int]; d05_dropout: float; d05_lr: float
    d05_weight_decay: float; d05_epochs: int
    con: duckdb.DuckDBPyConnection


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log_block(b: str, t: str) -> None:
    print(f"\n[START] {STAGE_ID}.{b} — {_ts()}\n# {'='*62}\n# {b} — {t}\n# {'='*62}", flush=True)


def log_end(b: str) -> None:
    print(f"[END]   {STAGE_ID}.{b} — {_ts()}", flush=True)


def log_progress(b: str, msg: str) -> None:
    print(f"  [{b}] {msg}", flush=True)


def materialize_table(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, name: str) -> None:
    con.execute(f"DROP TABLE IF EXISTS {name}")
    con.register("_tmp_f", df)
    con.execute(f"CREATE TABLE {name} AS SELECT * FROM _tmp_f")
    con.unregister("_tmp_f")
    n = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
    print(f"    → {name}: {n:,} rows", flush=True)


N_BOOT_DELTA = 200


def _bootstrap_delta_ci(
    events: np.ndarray,
    durations: np.ndarray,
    risk_full: np.ndarray,
    risk_var: np.ndarray,
    seed: int,
    n_boot: int = N_BOOT_DELTA,
) -> tuple[float, float]:
    """Bootstrap 95% CI for ΔC = C_full − C_variant (user-level resampling with replacement)."""
    rng = np.random.default_rng(seed)
    n = len(events)
    deltas: list[float] = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        try:
            c_f = concordance_index_censored(
                events[idx].astype(bool), durations[idx], risk_full[idx]
            )[0]
            c_v = concordance_index_censored(
                events[idx].astype(bool), durations[idx], risk_var[idx]
            )[0]
            deltas.append(c_f - c_v)
        except Exception:
            pass
    if len(deltas) < 10:
        return float("nan"), float("nan")
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def _bootstrap_delta_ci_td(
    surv_full: pd.DataFrame,
    surv_var: pd.DataFrame,
    durations: np.ndarray,
    events: np.ndarray,
    seed: int,
    n_boot: int = N_BOOT_DELTA,
) -> tuple[float, float]:
    """Bootstrap 95% CI for ΔC = C_variant − C_full using the SAME time-dependent
    (Antolini) concordance estimator as the reported point estimate.

    R1.8: the previous D03c CI bootstrapped Harrell's C on a 1−S(t_max) risk
    proxy while the point ΔC used ``concordance_td`` — two different estimators,
    so the point estimate could fall outside its own CI. Here we resample users
    (columns) and recompute ``EvalSurv(...).concordance_td()`` for both models,
    so the interval is on ΔC directly and sign-consistent with the point value.
    """
    rng = np.random.default_rng(seed)
    n = surv_full.shape[1]
    full_arr = surv_full.to_numpy()
    var_arr = surv_var.to_numpy()
    idx_grid = surv_full.index
    deltas: list[float] = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        try:
            dur_b = durations[idx]
            ev_b = events[idx].astype(bool)
            sf = pd.DataFrame(full_arr[:, idx], index=idx_grid, columns=np.arange(n))
            sv = pd.DataFrame(var_arr[:, idx], index=idx_grid, columns=np.arange(n))
            c_f = EvalSurv(surv=sf, durations=dur_b, events=ev_b, censor_surv="km").concordance_td()
            c_v = EvalSurv(surv=sv, durations=dur_b, events=ev_b, censor_surv="km").concordance_td()
            deltas.append(float(c_v) - float(c_f))
        except Exception:
            pass
    if len(deltas) < 10:
        return float("nan"), float("nan")
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_model_config(metadata_dir: Path, filename: str, stage: str) -> dict:
    path = metadata_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Stage F requires {stage} config at {path}. Run {stage} first.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def patch_adamw() -> None:
    """Forward-compat patch for torchtuples DecoupledWeightDecay."""
    def before_step(self: Any) -> bool:
        wd = self._normalized_weight_decay() if self.normalized else self.weight_decay
        for group in self.model.optimizer.param_groups:
            lr = group["lr"]; alpha = group.get("initial_lr", lr)
            eta = lr / alpha if alpha != 0.0 else 1.0
            for param in group["params"]:
                if param.grad is not None:
                    param.data = param.data.add(param.data, alpha=-wd * eta)
        return False
    tt.callbacks.DecoupledWeightDecay.before_step = before_step


# ---------------------------------------------------------------------------
# 1. Bootstrap
# ---------------------------------------------------------------------------
def initialise_context() -> PipelineContext:
    log_block("1", "Bootstrap — load configs and best HPs from original runs")
    with open(PROJECT_ROOT / SHARED_CONFIG_FILE, "rb") as f:
        shared_cfg = toml_reader.load(f)
    paths = shared_cfg["paths"]
    output_dir = PROJECT_ROOT / paths["output_dir"]
    metadata_dir = output_dir / paths["metadata_subdir"]
    models_dir = output_dir / paths.get("models_subdir", "models")
    duckdb_path = output_dir / paths["duckdb_filename"]
    models_dir.mkdir(parents=True, exist_ok=True); metadata_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(duckdb_path))
    with open(PROJECT_ROOT / CONTRACT_FILE, "rb") as f:
        mc = toml_reader.load(f)
    bench = mc["benchmark"]
    seed = int(bench["seed"]); horizons = [int(h) for h in bench["benchmark_horizons"]]

    # Read best HPs from original runs
    d04c_cfg = _load_model_config(metadata_dir, "ev_d04c_config.json", "D04c")
    d03c_cfg = _load_model_config(metadata_dir, "ev_d03c_config.json", "D03c")
    d05_cfg  = _load_model_config(metadata_dir, "ev_d05_config.json",  "D05")

    # Prefer live tuning results over potentially stale config JSON: the final
    # production fit uses the best val_ci penalizer (with l1_ratio=0.0), so we
    # replicate that here to keep the ablation baseline consistent with D04c.
    try:
        _tun = con.execute(
            "SELECT penalizer FROM ev_d04c_tuning_results ORDER BY val_ci DESC LIMIT 1"
        ).fetchdf()
        d04c_pen = float(_tun["penalizer"].iloc[0]) if len(_tun) > 0 else float(d04c_cfg.get("best_penalizer", 0.01))
        log_progress("1", f"D04c penalizer read from ev_d04c_tuning_results: {d04c_pen}")
    except Exception as _e:
        d04c_pen = float(d04c_cfg.get("best_penalizer", 0.01))
        log_progress("1", f"D04c penalizer fallback to config ({d04c_pen}): {_e}")
    d03c_layers = d03c_cfg.get("best_hidden_layers", "[64, 32]")
    if isinstance(d03c_layers, str):
        d03c_layers = [int(x) for x in d03c_layers.strip("[]").split(",")]
    d03c_dropout = float(d03c_cfg.get("best_dropout", 0.2))
    d03c_lr = float(d03c_cfg.get("best_lr", 1e-3))
    d03c_epochs = 50  # fixed to original NUM_EPOCHS (not stored in config)

    d05_best = d05_cfg.get("best_candidate", {})
    d05_dims = d05_best.get("hidden_dims", [64, 32])
    d05_dropout = float(d05_best.get("dropout", 0.2))
    d05_lr = float(d05_best.get("learning_rate", 1e-3))
    d05_wd = float(d05_best.get("weight_decay", 1e-5))
    d05_epochs = int(d05_best.get("best_epoch", 50))

    log_progress("1", f"D04c penalizer={d04c_pen}")
    log_progress("1", f"D03c arch={d03c_layers} drop={d03c_dropout} lr={d03c_lr} epochs={d03c_epochs}")
    log_progress("1", f"D05  arch={d05_dims} drop={d05_dropout} lr={d05_lr:.0e} epochs={d05_epochs}")
    log_end("1")
    return PipelineContext(
        project_root=PROJECT_ROOT, output_dir=output_dir,
        metadata_dir=metadata_dir, models_dir=models_dir,
        duckdb_path=duckdb_path, shared_config=shared_cfg,
        seed=seed, benchmark_horizons=horizons,
        d04c_penalizer=d04c_pen,
        d03c_hidden_layers=d03c_layers, d03c_dropout=d03c_dropout,
        d03c_lr=d03c_lr, d03c_epochs=d03c_epochs,
        d05_hidden_dims=d05_dims, d05_dropout=d05_dropout,
        d05_lr=d05_lr, d05_weight_decay=d05_wd, d05_epochs=d05_epochs,
        con=con,
    )


# ---------------------------------------------------------------------------
# 2. Data loading
# ---------------------------------------------------------------------------
def load_panel(ctx: PipelineContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ev_panel_weekly → train/test panels (for D04c and D03c)."""
    log_block("2a", "Load panel splits (D04c / D03c)")
    train_panel = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p JOIN {TRAIN_IDS_TABLE} t ON p.UserID = t.UserID"
    ).fetchdf()
    test_panel = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p JOIN {TEST_IDS_TABLE} t ON p.UserID = t.UserID"
    ).fetchdf()
    for p in [train_panel, test_panel]:
        p[ID_COL] = p[ID_COL].astype(str)
        for col in TEMPORAL_FEATURES_D04C + ["week"]:
            if col in p.columns:
                p[col] = pd.to_numeric(p[col], errors="coerce")
        p["location_group"] = p["location_group"].astype(str)
    log_progress("2a", f"train panel: {train_panel.shape}  test panel: {test_panel.shape}")
    log_end("2a")
    return train_panel, test_panel


def load_enrollment(ctx: PipelineContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load enrollment-level splits (for D05)."""
    log_block("2b", "Load enrollment splits (D05)")
    train_df = ctx.con.execute(f"SELECT * FROM {ENROLL_TRAIN_TABLE}").fetchdf()
    test_df  = ctx.con.execute(f"SELECT * FROM {ENROLL_TEST_TABLE}").fetchdf()
    for df in [train_df, test_df]:
        df[ID_COL] = df[ID_COL].astype(str)
        df[DURATION_COL] = pd.to_numeric(df[DURATION_COL], errors="coerce").astype(float)
        df[EVENT_COL] = pd.to_numeric(df[EVENT_COL], errors="coerce").astype(int)
        df.loc[df[DURATION_COL] <= 0, DURATION_COL] = 0.1
    log_progress("2b", f"train: {train_df.shape}  test: {test_df.shape}")
    log_end("2b")
    return train_df, test_df


def panel_to_user_level(
    panel: pd.DataFrame,
    avail_feats: list[str],
    landmark_week: int | None = None,
) -> pd.DataFrame:
    """Aggregate panel to per-user features (for D03c).

    R2.6 leakage fix: when ``landmark_week`` is given, features are snapshotted
    as of that landmark (last panel row with ``week <= landmark_week``) instead
    of the terminal row, and only users still at risk at the landmark
    (observed ``duration >= landmark_week``) are retained. This removes the
    duration-proxy / terminal-state leakage present in the naive last-row
    aggregation.
    """
    panel = panel.sort_values([ID_COL, "week"])
    user_summary = panel.groupby(ID_COL, sort=False).agg(
        duration=(DURATION_COL, "first"),
        event=(EVENT_COL, "first"),
    ).reset_index()
    if landmark_week is not None:
        # Restrict to users still at risk at the landmark.
        at_risk = user_summary["duration"] >= float(landmark_week)
        user_summary = user_summary[at_risk].reset_index(drop=True)
        snap_panel = panel[panel["week"] <= landmark_week]
        feat_rows = snap_panel.groupby(ID_COL, sort=False).last().reset_index()
    else:
        feat_rows = panel.groupby(ID_COL, sort=False).last().reset_index()
    user_summary.loc[user_summary["duration"] <= 0, "duration"] = 0.5
    feat_cols = [f for f in avail_feats if f in feat_rows.columns]
    return user_summary.merge(feat_rows[[ID_COL] + feat_cols], on=ID_COL, how="left")


def build_preprocessor(cat_feats: list[str], num_feats: list[str]) -> ColumnTransformer:
    transformers = []
    if num_feats:
        transformers.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scl", StandardScaler()),
        ]), num_feats))
    if cat_feats:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_feats))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


# ---------------------------------------------------------------------------
# F1 — D04c (TV-Cox) ablation
# ---------------------------------------------------------------------------
def _build_counting_df(
    panel: pd.DataFrame,
    feat_cols: list[str],
    preprocessor: ColumnTransformer,
    fit: bool = False,
) -> pd.DataFrame:
    panel = panel.sort_values([ID_COL, "week"]).copy()
    avail = [f for f in feat_cols if f in panel.columns]
    vals = np.asarray(
        preprocessor.fit_transform(panel[avail]) if fit else preprocessor.transform(panel[avail]),
        dtype=np.float64
    )
    vals = np.clip(vals, -5.0, 5.0)
    col_names = preprocessor.get_feature_names_out().tolist()
    cp_df = pd.DataFrame(vals, columns=col_names, index=panel.index)
    cp_df[ID_COL] = panel[ID_COL].values
    cp_df["start"] = (panel["week"] - 1).clip(lower=0).values
    cp_df["stop"] = panel["week"].values
    cp_df["event"] = panel["event_at_week"].astype(int).values
    mask_zero = cp_df["stop"] <= cp_df["start"]
    if mask_zero.any():
        cp_df.loc[mask_zero, "stop"] = cp_df.loc[mask_zero, "start"] + 0.5
    return cp_df


def run_f1_d04c(
    ctx: PipelineContext,
    train_panel: pd.DataFrame,
    test_panel: pd.DataFrame,
) -> pd.DataFrame:
    log_block("F1.D04c", "Feature ablation — TV-Cox (D04c)")

    def user_level_summary(panel: pd.DataFrame) -> pd.DataFrame:
        out = panel.groupby(ID_COL, sort=False).agg(
            duration=(DURATION_COL, "first"),
            event=(EVENT_COL, "first"),
        ).reset_index()
        out.loc[out["duration"] <= 0, "duration"] = 0.5
        return out

    train_user = user_level_summary(train_panel)
    test_user = user_level_summary(test_panel)
    durations_test = test_user["duration"].astype(float).to_numpy()
    events_test = test_user["event"].astype(bool).to_numpy()
    user_ids_test = test_user[ID_COL].astype(str).to_numpy()

    rows = []
    risk_store: dict[str, np.ndarray] = {}
    for variant, drop_feats in VARIANTS_DYNAMIC.items():
        log_progress("F1.D04c", f"variant={variant}  dropping {len(drop_feats)} features")
        # Build reduced feature list (drop features not in D04c's list)
        avail_temp = [f for f in TEMPORAL_FEATURES_D04C if f not in drop_feats]
        avail_feats = [f for f in (CATEGORICAL_FEATURES + avail_temp) if f in train_panel.columns]
        cat_avail = [f for f in CATEGORICAL_FEATURES if f in avail_feats]
        num_avail = [f for f in avail_feats if f not in CATEGORICAL_FEATURES]
        log_progress("F1.D04c", f"  features remaining: {len(avail_feats)}")

        try:
            preprocessor = build_preprocessor(cat_avail, num_avail)
            train_cp = _build_counting_df(train_panel, avail_feats, preprocessor, fit=True)
            feat_col_names = preprocessor.get_feature_names_out().tolist()

            penalizer_fallbacks = [ctx.d04c_penalizer, 0.1, 0.5, 1.0]
            ctv = None
            for pen in penalizer_fallbacks:
                try:
                    _ctv = CoxTimeVaryingFitter(penalizer=pen, l1_ratio=0.0)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        _ctv.fit(train_cp, id_col=ID_COL, event_col="event",
                                 start_col="start", stop_col="stop",
                                 formula=" + ".join(feat_col_names))
                    ctv = _ctv
                    break
                except Exception as e:
                    log_progress("F1.D04c", f"    pen={pen} failed: {e}")
            if ctv is None:
                raise RuntimeError(f"D04c variant '{variant}' failed for all penalizers.")

            test_cp = _build_counting_df(test_panel, avail_feats, preprocessor, fit=False)
            test_last = test_cp.sort_values([ID_COL, "stop"]).groupby(ID_COL, sort=False).last().reset_index()
            test_last_aligned = test_last.set_index(ID_COL).reindex(user_ids_test)
            ph = ctv.predict_partial_hazard(test_last_aligned[feat_col_names]).to_numpy(dtype=float).flatten()
            ci, *_ = concordance_index_censored(events_test, durations_test, ph)
            c_index = float(ci)
            risk_store[variant] = ph
        except Exception as exc:
            log_progress("F1.D04c", f"  FAILED: {exc}")
            c_index = float("nan")

        log_progress("F1.D04c", f"  variant={variant}  C-index={c_index:.4f}  n_feats={len(avail_feats)}")
        rows.append({
            "model": "D04c", "variant": variant,
            "n_features": len(avail_feats),
            "features_dropped": len(drop_feats),
            "c_index": c_index,
        })

    # Bootstrap 95% CI for ΔC = C_full − C_variant
    full_risk_d04c = risk_store.get("full_v2")
    for row in rows:
        if row["variant"] == "full_v2" or full_risk_d04c is None:
            row["delta_c_ci_lo"] = float("nan")
            row["delta_c_ci_hi"] = float("nan")
        else:
            var_risk = risk_store.get(row["variant"])
            if var_risk is not None:
                lo, hi = _bootstrap_delta_ci(events_test, durations_test,
                                              full_risk_d04c, var_risk, ctx.seed)
            else:
                lo, hi = float("nan"), float("nan")
            row["delta_c_ci_lo"] = lo
            row["delta_c_ci_hi"] = hi

    result_df = pd.DataFrame(rows)
    materialize_table(ctx.con, result_df, f"ev_f1_ablation_d04c{_SPLIT}")
    log_end("F1.D04c")
    return result_df


# ---------------------------------------------------------------------------
# F1b — D03c (PCHazard) ablation
# ---------------------------------------------------------------------------
def _build_pchazard_net(in_features: int, hidden_layers: list[int], out_features: int, dropout: float) -> nn.Module:
    layers: list[nn.Module] = []
    prev = in_features
    for h in hidden_layers:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, out_features))
    return nn.Sequential(*layers)


def _compute_ibs_from_surv_df(
    durations_train: np.ndarray,
    events_train: np.ndarray,
    durations_test: np.ndarray,
    events_test: np.ndarray,
    surv_df: pd.DataFrame,
) -> float:
    # R2.6: with the landmark snapshot, the minimum observed duration is >= the
    # landmark week, so eval_times must lie strictly inside the test follow-up.
    _upper = min(durations_train.max(), durations_test.max())
    _lower = max(float(durations_train.min()), float(durations_test.min()))
    eval_times = PCHAZARD_IBS_HORIZONS[
        (PCHAZARD_IBS_HORIZONS < _upper) & (PCHAZARD_IBS_HORIZONS > _lower)
    ]
    if len(eval_times) < 2:
        raise ValueError("Insufficient follow-up to compute IBS on predefined horizons.")

    surv_interp = (
        surv_df.reindex(surv_df.index.union(eval_times))
        .sort_index()
        .interpolate(method="index")
        .loc[eval_times]
    )
    estimate = surv_interp.to_numpy(dtype=float).T
    y_train = Surv.from_arrays(event=events_train.astype(bool), time=durations_train.astype(float))
    y_test = Surv.from_arrays(event=events_test.astype(bool), time=durations_test.astype(float))
    return float(integrated_brier_score(y_train, y_test, estimate, eval_times))


def run_f1_d03c(
    ctx: PipelineContext,
    train_panel: pd.DataFrame,
    test_panel: pd.DataFrame,
) -> pd.DataFrame:
    log_block("F1.D03c", "Feature ablation — PCHazard (D03c)")
    set_seed(ctx.seed)

    rows = []
    surv_store_d03c: dict[str, pd.DataFrame] = {}
    durations_test_d03c: np.ndarray | None = None
    events_test_d03c: np.ndarray | None = None
    for variant, drop_feats in VARIANTS_D03C.items():
        log_progress("F1.D03c", f"variant={variant}  dropping {len(drop_feats)} features")
        # R2.6: leakage-guarded contract — terminal-state features already excluded
        avail_temp = [f for f in TEMPORAL_FEATURES_D03C if f not in drop_feats]
        avail_feats = [f for f in (CATEGORICAL_FEATURES + avail_temp) if f in train_panel.columns]
        cat_avail = [f for f in CATEGORICAL_FEATURES if f in avail_feats]
        num_avail = [f for f in avail_feats if f not in CATEGORICAL_FEATURES]
        log_progress("F1.D03c", f"  features remaining: {len(avail_feats)}")

        try:
            train_df = panel_to_user_level(train_panel, avail_feats, landmark_week=LANDMARK_WEEK_D03C)
            test_df  = panel_to_user_level(test_panel,  avail_feats, landmark_week=LANDMARK_WEEK_D03C)
            preprocessor = build_preprocessor(cat_avail, num_avail)

            X_train = np.asarray(
                preprocessor.fit_transform(train_df[[f for f in avail_feats if f in train_df.columns]]),
                dtype=np.float32
            )
            X_test = np.asarray(
                preprocessor.transform(test_df[[f for f in avail_feats if f in test_df.columns]]),
                dtype=np.float32
            )
            # Low-variance filter
            variances = np.var(X_train, axis=0)
            keep = variances > LOW_VARIANCE_THRESHOLD
            if not keep.any():
                raise ValueError("All features dropped by low-variance filter.")
            X_train = X_train[:, keep].astype(np.float32)
            X_test  = X_test[:, keep].astype(np.float32)

            durations_train = train_df["duration"].to_numpy(dtype=np.float32)
            events_train    = train_df["event"].to_numpy(dtype=np.float32)
            durations_test  = test_df["duration"].to_numpy(dtype=float)
            events_test     = test_df["event"].to_numpy(dtype=int)

            labtrans = PCHazard.label_transform(NUM_DURATIONS_D03C, scheme="quantiles")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dur_disc, events_disc, interval_disc = labtrans.fit_transform(durations_train, events_train)

            set_seed(ctx.seed)
            net = _build_pchazard_net(X_train.shape[1], ctx.d03c_hidden_layers,
                                      labtrans.out_features, ctx.d03c_dropout)
            model = PCHazard(net, tt.optim.Adam(ctx.d03c_lr), duration_index=labtrans.cuts)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_train, (dur_disc, events_disc, interval_disc),
                          batch_size=256, epochs=ctx.d03c_epochs, verbose=False)

            surv_df = model.predict_surv_df(X_test)
            ev = EvalSurv(surv=surv_df, durations=durations_test,
                          events=events_test.astype(bool), censor_surv="km")
            c_index = float(ev.concordance_td())
            ibs = _compute_ibs_from_surv_df(
                durations_train=durations_train,
                events_train=events_train,
                durations_test=durations_test,
                events_test=events_test,
                surv_df=surv_df,
            )
            # R1.8: store the full survival curve so the ΔC CI can be
            # bootstrapped with the SAME concordance_td estimator as the point.
            surv_store_d03c[variant] = surv_df
            if durations_test_d03c is None:
                durations_test_d03c = durations_test
                events_test_d03c = events_test
        except Exception as exc:
            log_progress("F1.D03c", f"  FAILED: {exc}")
            c_index = float("nan")
            ibs = float("nan")

        log_progress(
            "F1.D03c",
            f"  variant={variant}  C-index={c_index:.4f}  IBS={ibs:.4f}  n_feats={len(avail_feats)}",
        )
        rows.append({
            "model": "D03c", "variant": variant,
            "n_features": len(avail_feats),
            "features_dropped": len(drop_feats),
            "c_index": c_index,
            "ibs": ibs,
        })

    # R1.8: Bootstrap 95% CI for ΔC = C_variant − C_full using concordance_td
    # (the same estimator as the reported point c_index), so the interval is
    # sign-consistent with ΔC.
    full_surv_d03c = surv_store_d03c.get("full_v2")
    for row in rows:
        if row["variant"] == "full_v2" or full_surv_d03c is None or durations_test_d03c is None:
            row["delta_c_ci_lo"] = float("nan")
            row["delta_c_ci_hi"] = float("nan")
        else:
            var_surv = surv_store_d03c.get(row["variant"])
            if var_surv is not None:
                lo, hi = _bootstrap_delta_ci_td(
                    full_surv_d03c, var_surv,
                    durations_test_d03c, events_test_d03c, ctx.seed,
                )
            else:
                lo, hi = float("nan"), float("nan")
            row["delta_c_ci_lo"] = lo
            row["delta_c_ci_hi"] = hi

    result_df = pd.DataFrame(rows)
    materialize_table(ctx.con, result_df, f"ev_f1_ablation_d03c{_SPLIT}")
    log_end("F1.D03c")
    return result_df


# ---------------------------------------------------------------------------
# F2 — D05 (DeepSurv) ablation
# ---------------------------------------------------------------------------
def run_f2_d05(
    ctx: PipelineContext,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    log_block("F2.D05", "Feature ablation — DeepSurv (D05)")
    patch_adamw()
    set_seed(ctx.seed)

    rows = []
    risk_store_d05: dict[str, np.ndarray] = {}
    durations_test_d05: np.ndarray | None = None
    events_test_d05: np.ndarray | None = None
    for variant, drop_feats in VARIANTS_D05.items():
        log_progress("F2.D05", f"variant={variant}  dropping {len(drop_feats)} features")
        avail_numeric = [f for f in D05_NUMERIC if f not in drop_feats and f in train_df.columns]
        avail_cat = [f for f in D05_CATEGORICAL if f in train_df.columns]
        avail_feats = avail_cat + avail_numeric
        log_progress("F2.D05", f"  features remaining: {len(avail_feats)}")

        try:
            preprocessor = build_preprocessor(avail_cat, avail_numeric)
            X_train = np.asarray(
                preprocessor.fit_transform(train_df[avail_feats]),
                dtype=np.float32
            )
            X_test = np.asarray(
                preprocessor.transform(test_df[avail_feats]),
                dtype=np.float32
            )
            if not (np.isfinite(X_train).all() and np.isfinite(X_test).all()):
                raise ValueError("Non-finite values after preprocessing.")

            durations_train = train_df[DURATION_COL].to_numpy(dtype=np.float32)
            events_train    = train_df[EVENT_COL].to_numpy(dtype=np.float32)
            durations_test  = test_df[DURATION_COL].to_numpy(dtype=float)
            events_test     = test_df[EVENT_COL].to_numpy(dtype=int)

            in_dim = X_train.shape[1]
            set_seed(ctx.seed)
            net = tt.practical.MLPVanilla(
                in_features=in_dim,
                num_nodes=list(ctx.d05_hidden_dims),
                out_features=1,
                batch_norm=True,
                dropout=float(ctx.d05_dropout),
                output_bias=False,
            )
            opt = tt.optim.AdamW(
                lr=float(ctx.d05_lr),
                decoupled_weight_decay=float(ctx.d05_weight_decay),
            )
            model = CoxPH(net, opt)
            target = (durations_train, events_train)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_train, target, batch_size=256,
                          epochs=ctx.d05_epochs, verbose=False)

            # C-index from log partial hazard (no baseline hazard needed)
            risk = model.predict(X_test).flatten()
            ci, *_ = concordance_index_censored(events_test.astype(bool), durations_test, risk)
            c_index = float(ci)
            risk_store_d05[variant] = risk
            if durations_test_d05 is None:
                durations_test_d05 = durations_test
                events_test_d05 = events_test.astype(int)
        except Exception as exc:
            log_progress("F2.D05", f"  FAILED: {exc}")
            c_index = float("nan")

        log_progress("F2.D05", f"  variant={variant}  C-index={c_index:.4f}  n_feats={len(avail_feats)}")
        rows.append({
            "model": "D05", "variant": variant,
            "n_features": len(avail_feats),
            "features_dropped": len(drop_feats),
            "c_index": c_index,
        })

    # Bootstrap 95% CI for ΔC = C_full − C_variant
    full_risk_d05 = risk_store_d05.get("full")
    for row in rows:
        if row["variant"] == "full" or full_risk_d05 is None or durations_test_d05 is None:
            row["delta_c_ci_lo"] = float("nan")
            row["delta_c_ci_hi"] = float("nan")
        else:
            var_risk = risk_store_d05.get(row["variant"])
            if var_risk is not None:
                lo, hi = _bootstrap_delta_ci(
                    events_test_d05, durations_test_d05,
                    full_risk_d05, var_risk, ctx.seed,
                )
            else:
                lo, hi = float("nan"), float("nan")
            row["delta_c_ci_lo"] = lo
            row["delta_c_ci_hi"] = hi

    result_df = pd.DataFrame(rows)
    materialize_table(ctx.con, result_df, f"ev_f2_ablation_d05{_SPLIT}")
    log_end("F2.D05")
    return result_df


# ---------------------------------------------------------------------------
# F3 — Leave-one-out ensemble (honest: fit on training OOF, evaluate on test)
# ---------------------------------------------------------------------------
def _honest_ridge_cox_c(
    X_train: np.ndarray, dur_train: np.ndarray, evt_train: np.ndarray,
    X_test: np.ndarray, dur_test: np.ndarray, evt_test: np.ndarray,
    alpha: float,
) -> float:
    """Fit Ridge-Cox on (X_train, train GT) and evaluate on (X_test, test GT). Honest estimate."""
    X_tr = X_train.copy().astype(float)
    X_te = X_test.copy().astype(float)
    col_medians = np.nanmedian(X_tr, axis=0)
    for j in range(X_tr.shape[1]):
        mask = ~np.isfinite(X_tr[:, j])
        if mask.any():
            X_tr[mask, j] = col_medians[j] if np.isfinite(col_medians[j]) else 0.0
    for j in range(X_te.shape[1]):
        mask = ~np.isfinite(X_te[:, j])
        if mask.any():
            X_te[mask, j] = col_medians[j] if np.isfinite(col_medians[j]) else 0.0
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)
    y_surv = Surv.from_arrays(event=evt_train.astype(bool), time=dur_train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mdl = CoxnetSurvivalAnalysis(
            alphas=(alpha,), l1_ratio=RIDGE_LOO_L1_RATIO, max_iter=1000, fit_baseline_model=True,
        )
        mdl.fit(X_tr_sc, y_surv)
    lp = mdl.predict(X_te_sc).flatten()
    ci, *_ = concordance_index_censored(evt_test.astype(bool), dur_test, lp)
    return float(ci)


def run_f3_loo_ensemble(ctx: PipelineContext) -> pd.DataFrame:
    """F3 LOO ensemble: val-LP-wide as meta-training set, test predictions as test inputs.

    D19C never persisted per-user OOF files, so we use the same approach as D19F:
    fit the ElasticNet-Cox meta-learner on the val set LP columns and evaluate
    LOO models on the test set.  This is honest because val and test are disjoint splits.
    """
    log_block("F3.LOO", "Leave-one-out ensemble (val-fit / test-eval; E4 Ridge-Cox)")

    # E4 members — S04, k=3, from D19B selection; champion s04_k03_e4 (2026-04-23)
    E5_MODELS = ["d04c", "d07a", "d13"]

    # ── 1. Load val LP wide (meta-training set) ──────────────────────────────
    ensemble_dir = ctx.output_dir / "ensemble"
    split_suffix = _SPLIT.lstrip("_") if _SPLIT else ""
    val_lp_fname = f"d19a_val_lp_wide{'_' + split_suffix if split_suffix else ''}.parquet"
    val_lp_path = ensemble_dir / val_lp_fname
    if not val_lp_path.exists():
        raise FileNotFoundError(f"F3 requires {val_lp_path}. Run D19A first.")
    val_lp = pd.read_parquet(val_lp_path)
    val_lp["UserID"] = val_lp["UserID"].astype(str)

    avail_models = [m for m in E5_MODELS if m in val_lp.columns]
    log_progress("F3.LOO", f"E5 models in val LP wide ({val_lp_fname}): {avail_models}")

    # ── 2. Val labels ────────────────────────────────────────────────────────
    val_labels = ctx.con.execute(
        "SELECT CAST(UserID AS VARCHAR) AS UserID, "
        "event_time_weeks AS duration, delta AS event "
        f"FROM ev_enrollment_static_val{_SPLIT}"
    ).fetchdf()
    val_merged = val_labels.merge(val_lp[["UserID"] + avail_models], on="UserID", how="inner")
    val_merged = val_merged.dropna(subset=avail_models)
    val_merged["duration"] = val_merged["duration"].astype(float)
    val_merged["event"] = val_merged["event"].astype(int)
    log_progress("F3.LOO", f"val_merged: {len(val_merged):,} users")

    dur_val = val_merged["duration"].to_numpy(dtype=float)
    evt_val = val_merged["event"].to_numpy(dtype=int)

    # ── 3. Test LP matrix (same priority logic as D19F) ──────────────────────
    test_users = ctx.con.execute(
        "SELECT CAST(UserID AS VARCHAR) AS UserID "
        f"FROM ev_enrollment_static_test{_SPLIT}"
    ).fetchdf()
    test_lp = test_users.copy()
    tables_db = {r[0] for r in ctx.con.execute("SHOW TABLES").fetchall()}

    for mid in avail_models:
        table = f"ev_{mid}_test_predictions{_SPLIT}"
        if table not in tables_db:
            log_progress("F3.LOO", f"WARN: {table} not found — filling NaN for {mid}")
            test_lp[mid] = float("nan")
            continue
        cols_db = {r[0] for r in ctx.con.execute(
            f"SELECT column_name FROM information_schema.columns WHERE table_name='{table}'"
        ).fetchall()}
        if "pred_risk_52w" in cols_db:
            df_tmp = ctx.con.execute(
                f"SELECT CAST(UserID AS VARCHAR) AS UserID, pred_risk_52w AS {mid} FROM {table}"
            ).fetchdf()
        elif "pred_risk_overall_52w" in cols_db:
            df_tmp = ctx.con.execute(
                f"SELECT CAST(UserID AS VARCHAR) AS UserID, pred_risk_overall_52w AS {mid} FROM {table}"
            ).fetchdf()
        elif "partial_hazard" in cols_db:
            df_tmp = ctx.con.execute(
                f"SELECT CAST(UserID AS VARCHAR) AS UserID, partial_hazard AS {mid} FROM {table}"
            ).fetchdf()
        elif "pred_risk" in cols_db and "week" in cols_db:
            # Weekly discrete-hazard model (e.g. d07a): use pred_risk at week=52
            df_tmp = ctx.con.execute(
                f"SELECT CAST(UserID AS VARCHAR) AS UserID, pred_risk AS {mid} "
                f"FROM {table} WHERE week = 52"
            ).fetchdf()
        else:
            log_progress("F3.LOO", f"WARN: no usable risk col in {table} — filling NaN for {mid}")
            test_lp[mid] = float("nan")
            continue
        test_lp = test_lp.merge(df_tmp, on="UserID", how="left")
        log_progress("F3.LOO", f"  {mid}: {df_tmp[mid].notna().sum():,} test users loaded")

    # ── 4. Test labels + impute NaN ──────────────────────────────────────────
    gt_test = ctx.con.execute(
        "SELECT CAST(UserID AS VARCHAR) AS UserID, "
        "event_time_weeks AS duration, delta AS event "
        f"FROM ev_enrollment_static_test{_SPLIT}"
    ).fetchdf()
    test_lp = test_lp.merge(gt_test[["UserID", "duration", "event"]], on="UserID", how="inner")
    for mid in avail_models:
        col_mean = float(np.nanmean(test_lp[mid].to_numpy(dtype=float)))
        test_lp[mid] = test_lp[mid].fillna(col_mean if np.isfinite(col_mean) else 0.0)
    test_lp["duration"] = test_lp["duration"].astype(float)
    test_lp["event"] = test_lp["event"].astype(int)
    log_progress("F3.LOO", f"test_lp: {len(test_lp):,} users × {len(avail_models)} models")

    dur_te = test_lp["duration"].to_numpy(dtype=float)
    evt_te = test_lp["event"].to_numpy(dtype=int)

    # ── 5. Helper: fit E5-style meta-learner and return C-index ──────────────
    def _e5_cindex(members):
        X_tr = val_merged[members].to_numpy(dtype=float)
        X_te = test_lp[members].to_numpy(dtype=float)
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        y_surv = Surv.from_arrays(event=evt_val.astype(bool), time=dur_val)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mdl = CoxnetSurvivalAnalysis(l1_ratio=1e-4, n_alphas=20, fit_baseline_model=True)
            mdl.fit(X_tr_s, y_surv)
        lp = mdl.predict(X_te_s).flatten()
        ci, *_ = concordance_index_censored(evt_te.astype(bool), dur_te, lp)
        return float(ci)

    # ── 6. Baseline (all E5 members) ─────────────────────────────────────────
    c_baseline = _e5_cindex(avail_models)
    log_progress("F3.LOO", f"Baseline (all {len(avail_models)} members): C={c_baseline:.4f}")

    rows = [{
        "removed_member": "none (baseline)",
        "n_members": len(avail_models),
        "c_index": c_baseline,
        "delta_c": 0.0,
        "pct_delta": 0.0,
    }]

    # ── 7. LOO: remove one member at a time ───────────────────────────────────
    for mid in avail_models:
        remaining = [m for m in avail_models if m != mid]
        c_loo = _e5_cindex(remaining)
        delta = c_baseline - c_loo
        pct = 100.0 * delta / max(abs(c_baseline), 1e-9)
        log_progress("F3.LOO", f"  LOO -{mid:10s}  C={c_loo:.4f}  ΔC={delta:+.4f}")
        rows.append({
            "removed_member": mid,
            "n_members": len(remaining),
            "c_index": c_loo,
            "delta_c": delta,
            "pct_delta": round(pct, 3),
        })

    result_df = pd.DataFrame(rows).sort_values("delta_c", ascending=False).reset_index(drop=True)
    materialize_table(ctx.con, result_df, f"ev_f3_loo_ensemble{_SPLIT}")
    log_end("F3.LOO")
    return result_df


# ---------------------------------------------------------------------------
# 7. Consolidation
# ---------------------------------------------------------------------------
def consolidate(
    ctx: PipelineContext,
    f1_d04c: pd.DataFrame,
    f1_d03c: pd.DataFrame,
    f2_d05: pd.DataFrame,
    f3_loo: pd.DataFrame,
) -> None:
    log_block("7", "Consolidate results")

    # Combined summary — all ablation rows
    summary = pd.concat([f1_d04c, f1_d03c, f2_d05], ignore_index=True)
    # Add delta vs full baseline for each model
    baselines = (summary[summary["variant"].isin(["full_v2", "full"])]
                 .set_index("model")["c_index"].to_dict())
    summary["c_index_baseline"] = summary["model"].map(baselines)
    summary["delta_c"] = summary["c_index"] - summary["c_index_baseline"]
    if "ibs" in summary.columns:
        ibs_baselines = (summary[summary["variant"].isin(["full_v2", "full"])]
                         .set_index("model")["ibs"].to_dict())
        summary["ibs_baseline"] = summary["model"].map(ibs_baselines)
        summary["delta_ibs"] = summary["ibs"] - summary["ibs_baseline"]
    materialize_table(ctx.con, summary, f"ev_f_ablation_summary{_SPLIT}")

    # Print summary table
    print("\n" + "="*72)
    print("STAGE F — ABLATION RESULTS SUMMARY")
    print("="*72)
    for model in ["D04c", "D03c", "D05"]:
        sub = summary[summary["model"] == model].sort_values("delta_c")
        print(f"\n  {model}:")
        for _, row in sub.iterrows():
            bar = "▼" if row["delta_c"] < -0.005 else ("▲" if row["delta_c"] > 0.001 else "—")
            ibs_msg = ""
            if pd.notna(row.get("ibs", np.nan)):
                delta_ibs = row.get("delta_ibs", np.nan)
                if pd.notna(delta_ibs):
                    ibs_msg = f"  IBS={row['ibs']:.4f}  ΔIBS={delta_ibs:+.4f}"
                else:
                    ibs_msg = f"  IBS={row['ibs']:.4f}"
            print(f"    {row['variant']:25s}  C={row['c_index']:.4f}  ΔC={row['delta_c']:+.4f}{ibs_msg}  {bar}")

    print(f"\n  F3 LOO Ensemble (baseline={f3_loo.iloc[0]['c_index']:.4f}):")
    for _, row in f3_loo.iloc[1:].iterrows():
        bar = "▼" if row["delta_c"] > 0.001 else ("≈" if abs(row["delta_c"]) <= 0.001 else "⊕")
        print(f"    -{row['removed_member']:30s}  C={row['c_index']:.4f}  ΔC={row['delta_c']:+.4f}  {bar}")
    print("="*72 + "\n")

    # CSV export
    csv_path = ctx.output_dir / "ablation" / "ev_f_ablation_summary.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(csv_path, index=False)
    loo_csv = ctx.output_dir / "ablation" / "ev_f3_loo_ensemble.csv"
    f3_loo.to_csv(loo_csv, index=False)
    print(f"  ARTIFACT | ablation_summary CSV  | {csv_path}")
    print(f"  ARTIFACT | loo_ensemble CSV       | {loo_csv}")

    # Metadata
    meta = {
        "stage": STAGE_ID, "script": SCRIPT_NAME, "run_timestamp": _ts(),
        "seed": ctx.seed,
        "ablation_models": ["D04c", "D03c", "D05"],
        "f1_variants": list(VARIANTS_DYNAMIC.keys()),
        "f2_variants": list(VARIANTS_D05.keys()),
        "f3_loo_members": list(f3_loo["removed_member"].tolist()),
        "ridge_loo_alpha": RIDGE_LOO_ALPHA,
        "results_d04c": f1_d04c.to_dict("records"),
        "results_d03c": f1_d03c.to_dict("records"),
        "results_d05": f2_d05.to_dict("records"),
        "results_f3_loo": f3_loo.to_dict("records"),
    }
    save_json(meta, ctx.metadata_dir / "ev_f_ablation_config.json")
    print(f"  ARTIFACT | metadata JSON          | {ctx.metadata_dir / 'ev_f_ablation_config.json'}")

    materialize_table(ctx.con, pd.DataFrame([{
        "stage": STAGE_ID, "run_timestamp": meta["run_timestamp"],
        "n_variants_f1": len(VARIANTS_DYNAMIC) * 2,
        "n_variants_f2": len(VARIANTS_D05),
        "n_loo_members": len(f3_loo) - 1,
    }]), f"ev_f_ablation_metadata{_SPLIT}")
    log_end("7")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    return bool(con.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?", [name]
    ).fetchone()[0])


def _has_variant(con: duckdb.DuckDBPyConnection, table: str, variant: str) -> bool:
    """Return True if the given variant row already exists in the ablation table."""
    try:
        n = con.execute(f"SELECT COUNT(*) FROM {table} WHERE variant = ?", [variant]).fetchone()[0]
        return n > 0
    except Exception:
        return False


def main() -> None:
    log_block("0", f"{STAGE_ID} — Ablation & Stability (D04c + D03c + D05 + LOO Ensemble)")
    ctx = initialise_context()

    # Resume logic: skip stages whose results are already persisted in DuckDB
    # and already contain the GRP-3 variant 'no_recency_regularity'; otherwise re-run.
    _NRR = "no_recency_regularity"
    _panel_loaded = False

    if _table_exists(ctx.con, "ev_f1_ablation_d04c") and _has_variant(ctx.con, "ev_f1_ablation_d04c", _NRR):
        print("  [SKIP] F1.D04c — table already exists in DuckDB", flush=True)
        f1_d04c = ctx.con.execute("SELECT * FROM ev_f1_ablation_d04c").fetchdf()
    else:
        if _table_exists(ctx.con, "ev_f1_ablation_d04c"):
            ctx.con.execute("DROP TABLE ev_f1_ablation_d04c")
        train_panel, test_panel = load_panel(ctx)
        _panel_loaded = True
        f1_d04c = run_f1_d04c(ctx, train_panel, test_panel)

    if _table_exists(ctx.con, "ev_f1_ablation_d03c") and _has_variant(ctx.con, "ev_f1_ablation_d03c", _NRR):
        print("  [SKIP] F1.D03c — table already exists in DuckDB", flush=True)
        f1_d03c = ctx.con.execute("SELECT * FROM ev_f1_ablation_d03c").fetchdf()
    else:
        if _table_exists(ctx.con, "ev_f1_ablation_d03c"):
            ctx.con.execute("DROP TABLE ev_f1_ablation_d03c")
        if not _panel_loaded:
            train_panel, test_panel = load_panel(ctx)
            _panel_loaded = True
        f1_d03c = run_f1_d03c(ctx, train_panel, test_panel)

    if _table_exists(ctx.con, "ev_f2_ablation_d05"):
        print("  [SKIP] F2.D05 — table already exists in DuckDB", flush=True)
        f2_d05 = ctx.con.execute("SELECT * FROM ev_f2_ablation_d05").fetchdf()
    else:
        train_enroll, test_enroll = load_enrollment(ctx)
        f2_d05 = run_f2_d05(ctx, train_enroll, test_enroll)

    f3_loo  = run_f3_loo_ensemble(ctx)
    consolidate(ctx, f1_d04c, f1_d03c, f2_d05, f3_loo)
    ctx.con.close()
    log_block("FIN", f"{STAGE_ID} finished successfully — exit 0")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
