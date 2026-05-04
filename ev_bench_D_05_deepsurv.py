from __future__ import annotations

"""Stage D05 — DeepSurv neural Cox PH (Família B — comparable static).

Uses the same enrollment-level early-window features as D04 (4-week static
snapshot) but replaces the linear Cox partial hazard with a multi-layer
perceptron that learns a non-linear log partial hazard via the Cox
partial-likelihood loss (pycox.models.CoxPH).

Architecture overview
---------------------
  Input → [Linear → BatchNorm → ReLU → Dropout] * L → Linear(h_L → 1)
  Loss  : CoxPH negative partial log-likelihood (pycox)
  Opt   : AdamW (torchtuples)
  Grid  : 24 candidates — 3 arch × 2 dropout × 2 lr × 2 wd

Feature contract (same as D04)
-------------------------------
  Categorical : location_group  → OHE
  Numeric     : kwh_first_4_weeks, sessions_first_4_weeks,
                avg_temp_first_4_weeks, fault_rate_first_4_weeks,
                is_user_stop_rate_first_4_weeks, first_session_month
                → SimpleImputer(median) + StandardScaler

Duration / event columns: event_time_weeks / delta  (one row per user)
Duration clamp: rows with event_time_weeks ≤ 0 → 0.1 (same as D04)

Expected outputs
----------------
DuckDB tables   : ev_d05_treatment_audit, ev_d05_feature_manifest,
                  ev_d05_tuning_results, ev_d05_training_history,
                  ev_d05_test_predictions, ev_d05_primary_metrics,
                  ev_d05_brier_by_horizon, ev_d05_secondary_metrics,
                  ev_d05_support_by_horizon, ev_d05_calibration_bins,
                  ev_d05_calibration_summary, ev_d05_row_diagnostics
Artefacts       : ev_d05_model.pt, ev_d05_preprocessor.joblib,
                  d05_oof.parquet, ev_d05_config.json
OOF column      : lp_d05  (log partial hazard = risk score)
"""

import itertools
import json
import random
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
import torch
import torchtuples as tt
from pycox.evaluation import EvalSurv
from pycox.models import CoxPH
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.metrics import brier_score as sksurv_brier_score
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv, check_y_survival
from lifelines.utils import concordance_index as ci_fn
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

STAGE_ID = "D05"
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

VALIDATION_FRACTION = 0.20   # D05 uses 80/20 like OULAD reference
BATCH_SIZE = 256
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10
DATA_LOADER_WORKERS = 0
MODEL_ID = "ev_d05"

DEEPSURV_GRID: tuple[dict[str, Any], ...] = tuple(
    {
        "candidate_id": cid,
        "hidden_dims": list(h),
        "dropout": float(d),
        "learning_rate": float(lr),
        "weight_decay": float(wd),
    }
    for cid, (h, d, lr, wd) in enumerate(
        itertools.product(
            ([32, 16], [64, 32], [128, 64]),
            (0.10, 0.30),
            (5e-4, 1e-3),
            (1e-5, 1e-4),
        ),
        start=1,
    )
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
# Logging helpers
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
def require_keys(mapping: dict, keys: list[str], ctx: str) -> None:
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise KeyError(f"{ctx} missing required keys: {', '.join(missing)}")


def require_tables(con: duckdb.DuckDBPyConnection, tables: list[str]) -> None:
    existing = set(con.execute("SHOW TABLES").fetchdf()["name"].tolist())
    missing = [t for t in tables if t not in existing]
    if missing:
        raise FileNotFoundError(f"{STAGE_ID}: missing DuckDB table(s): {', '.join(missing)}")


def require_columns(df: pd.DataFrame, cols: list[str], table: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{table} missing columns: {', '.join(missing)}")


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def materialize_table(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, table_name: str) -> None:
    table_name = f"{table_name}{_SPLIT}"
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.register("_tmp_df", df)
    con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM _tmp_df")
    con.unregister("_tmp_df")
    n = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    print(f"    → {table_name}: {n:,} rows", flush=True)


def set_deterministic_state(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def patch_torchtuples_adamw() -> None:
    """Fix torchtuples AdamW DecoupledWeightDecay for newer PyTorch versions."""
    def before_step(self: Any) -> bool:
        if self.normalized:
            weight_decay = self._normalized_weight_decay()
        else:
            weight_decay = self.weight_decay
        for group in self.model.optimizer.param_groups:
            lr = group["lr"]
            alpha = group.get("initial_lr", lr)
            eta = lr / alpha if alpha != 0.0 else 1.0
            for parameter in group["params"]:
                if parameter.grad is not None:
                    parameter.data = parameter.data.add(parameter.data, alpha=-weight_decay * eta)
        return False

    tt.callbacks.DecoupledWeightDecay.before_step = before_step


# ---------------------------------------------------------------------------
# Context initialisation
# ---------------------------------------------------------------------------
def initialise_context() -> PipelineContext:
    log_block("1", "Bootstrap — load configs and open DuckDB")

    shared_cfg_path = PROJECT_ROOT / SHARED_CONFIG_FILE
    contract_path = PROJECT_ROOT / CONTRACT_FILE

    for p in [shared_cfg_path, contract_path]:
        if not p.exists():
            raise FileNotFoundError(f"{STAGE_ID}: required file not found: {p}")

    with open(shared_cfg_path, "rb") as f:
        shared_cfg = toml_reader.load(f)
    with open(contract_path, "rb") as f:
        modeling_contract = toml_reader.load(f)

    require_keys(shared_cfg, ["paths", "benchmark", "runtime"], SHARED_CONFIG_FILE)
    require_keys(modeling_contract, ["benchmark"], CONTRACT_FILE)

    paths = shared_cfg["paths"]
    output_dir = PROJECT_ROOT / paths["output_dir"]
    metadata_dir = output_dir / paths["metadata_subdir"]
    models_dir = output_dir / paths.get("models_subdir", "models")
    duckdb_path = output_dir / paths["duckdb_filename"]

    models_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    if not duckdb_path.exists():
        raise FileNotFoundError(f"{STAGE_ID}: DuckDB not found at {duckdb_path}")

    con = duckdb.connect(str(duckdb_path))
    log_progress("1", f"DuckDB opened: {duckdb_path}")

    bench = modeling_contract["benchmark"]
    require_keys(bench, ["seed", "benchmark_horizons", "calibration_bins"], "[benchmark]")
    seed = int(bench["seed"])
    horizons = [int(h) for h in bench["benchmark_horizons"]]
    cal_bins = int(bench["calibration_bins"])
    cpu_cores = int(shared_cfg.get("runtime", {}).get("cpu_cores", 1))

    set_deterministic_state(seed)
    patch_torchtuples_adamw()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log_progress("1", f"seed={seed}  horizons={horizons}  device={device}  candidates={len(DEEPSURV_GRID)}")
    log_progress("1", f"features: {ALL_FEATURES}")
    log_progress("1", f"max_epochs={MAX_EPOCHS}  patience={EARLY_STOPPING_PATIENCE}  batch_size={BATCH_SIZE}")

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
        require_columns(df, [ID_COL, DURATION_COL, EVENT_COL] + ALL_FEATURES, f"{name} table")
        if df.empty:
            raise ValueError(f"{STAGE_ID}: {name} table is empty.")

    for df in [train_df, test_df]:
        df[DURATION_COL] = pd.to_numeric(df[DURATION_COL], errors="raise").astype(float)
        df[EVENT_COL] = pd.to_numeric(df[EVENT_COL], errors="raise").astype(int)
        df[ID_COL] = df[ID_COL].astype(str)

    for name, df in [("train", train_df), ("test", test_df)]:
        n_zero = (df[DURATION_COL] <= 0).sum()
        if n_zero > 0:
            log_progress("2", f"{name}: clamping {n_zero} rows with duration <= 0 → 0.1")
            df.loc[df[DURATION_COL] <= 0, DURATION_COL] = 0.1

    log_progress("2", f"train: {train_df.shape}  users={train_df[ID_COL].nunique():,}  events={int(train_df[EVENT_COL].sum())}")
    log_progress("2", f"test:  {test_df.shape}    users={test_df[ID_COL].nunique():,}  events={int(test_df[EVENT_COL].sum())}")

    audit_df = pd.DataFrame({
        "key": ["stage", "train_users", "train_events", "test_users", "test_events",
                "model_family", "duration_col", "event_col"],
        "value": [
            STAGE_ID,
            str(train_df[ID_COL].nunique()), str(int(train_df[EVENT_COL].sum())),
            str(test_df[ID_COL].nunique()), str(int(test_df[EVENT_COL].sum())),
            "deepsurv_cox_ph_neural",
            DURATION_COL, EVENT_COL,
        ],
    })
    materialize_table(ctx.con, audit_df, "ev_d05_treatment_audit")

    feature_manifest_df = pd.DataFrame({
        "feature_name": ALL_FEATURES,
        "role": ["categorical" if f in CATEGORICAL_FEATURES else "numeric" for f in ALL_FEATURES],
    })
    materialize_table(ctx.con, feature_manifest_df, "ev_d05_feature_manifest")

    log_end("2")
    return train_df, test_df


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


# ---------------------------------------------------------------------------
# Candidate training
# ---------------------------------------------------------------------------
def fit_candidate(
    candidate: dict[str, Any],
    X_sub: np.ndarray,
    durations_sub: np.ndarray,
    events_sub: np.ndarray,
    X_val: np.ndarray,
    durations_val: np.ndarray,
    events_val: np.ndarray,
    input_dim: int,
    seed: int,
) -> tuple[dict[str, Any], pd.DataFrame, Any]:
    set_deterministic_state(seed)

    network = tt.practical.MLPVanilla(
        in_features=input_dim,
        num_nodes=list(candidate["hidden_dims"]),
        out_features=1,
        batch_norm=True,
        dropout=float(candidate["dropout"]),
        output_bias=False,
    )
    optimizer = tt.optim.AdamW(
        lr=float(candidate["learning_rate"]),
        decoupled_weight_decay=float(candidate["weight_decay"]),
    )
    model = CoxPH(network, optimizer)
    callbacks = [tt.callbacks.EarlyStopping(patience=EARLY_STOPPING_PATIENCE)]

    train_target = (durations_sub.astype(np.float32), events_sub.astype(np.float32))
    val_target = (durations_val.astype(np.float32), events_val.astype(np.float32))

    log = model.fit(
        X_sub.astype(np.float32),
        train_target,
        batch_size=BATCH_SIZE,
        epochs=MAX_EPOCHS,
        callbacks=callbacks,
        verbose=False,
        val_data=(X_val.astype(np.float32), val_target),
        num_workers=DATA_LOADER_WORKERS,
    )

    hist_df = log.to_pandas().reset_index().rename(columns={"index": "epoch"})
    if "val_loss" not in hist_df.columns:
        raise KeyError(f"No val_loss column for candidate {candidate['candidate_id']}. Cols: {hist_df.columns.tolist()}")
    hist_df["epoch"] = hist_df["epoch"].astype(int) + 1
    hist_df["candidate_id"] = int(candidate["candidate_id"])

    best_idx = int(hist_df["val_loss"].astype(float).idxmin())
    best_val_loss = float(hist_df.loc[best_idx, "val_loss"])
    best_epoch = int(hist_df.loc[best_idx, "epoch"])

    result = {
        "candidate_id": int(candidate["candidate_id"]),
        "hidden_dims": str(list(candidate["hidden_dims"])),
        "dropout": float(candidate["dropout"]),
        "learning_rate": float(candidate["learning_rate"]),
        "weight_decay": float(candidate["weight_decay"]),
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "n_epochs_trained": int(len(hist_df)),
    }
    return result, hist_df, model


# ---------------------------------------------------------------------------
# Survival + metric helpers
# ---------------------------------------------------------------------------
def calibration_bins_df(
    pred_risk: np.ndarray,
    observed: np.ndarray,
    n_bins: int,
    horizon: int,
) -> pd.DataFrame:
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
            "horizon_week": int(horizon), "bin_index": int(b),
            "n": int(mask.sum()),
            "mean_pred_risk": float(pred_risk[mask].mean()),
            "observed_rate": float(observed[mask].mean()),
        })
    return pd.DataFrame(rows)


def ipcw_auc(
    y_train_surv: Any,
    y_test_surv: Any,
    risk_scores: np.ndarray,
    horizon: float,
    tied_tol: float = 1e-8,
) -> float:
    test_event, test_time = check_y_survival(y_test_surv)
    risk_scores = np.asarray(risk_scores, dtype=float)
    if not np.isfinite(risk_scores).all():
        raise ValueError("risk_scores contains non-finite values.")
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
        raise ValueError(f"Insufficient support for IPCW AUC at horizon {horizon}.")
    diffs = np.concatenate(([np.inf], risk_scores[order]))
    tied = np.abs(np.diff(diffs)) <= tied_tol
    tp = np.cumsum(is_case * si) / w_total
    fp = np.cumsum(is_ctrl) / n_ctrl
    tied_idx = np.flatnonzero(tied) - 1
    tp = np.r_[0.0, np.delete(tp, tied_idx)]
    fp = np.r_[0.0, np.delete(fp, tied_idx)]
    return float(np.trapezoid(tp, fp))


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def tune_fit_evaluate(
    ctx: PipelineContext,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    log_block("3", "Tune, fit, and evaluate DeepSurv (Família B comparable)")

    preprocessor = build_preprocessor()
    X_train = np.asarray(preprocessor.fit_transform(train_df[ALL_FEATURES]), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(test_df[ALL_FEATURES]), dtype=np.float32)

    if not np.isfinite(X_train).all() or not np.isfinite(X_test).all():
        raise ValueError("Non-finite values in feature matrices after preprocessing.")

    input_dim = X_train.shape[1]
    log_progress("3", f"Preprocessed: {input_dim} features  train={X_train.shape[0]}  test={X_test.shape[0]}")

    durations_train = train_df[DURATION_COL].astype(float).to_numpy()
    events_train = train_df[EVENT_COL].astype(int).to_numpy()
    durations_test = test_df[DURATION_COL].astype(float).to_numpy()
    events_test = test_df[EVENT_COL].astype(int).to_numpy()
    user_ids_train = train_df[ID_COL].astype(str).to_numpy()
    user_ids_test = test_df[ID_COL].astype(str).to_numpy()

    # Validation split
    splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=ctx.seed)
    sub_idx, val_idx = next(splitter.split(X_train, events_train, groups=user_ids_train))
    X_sub, X_val = X_train[sub_idx], X_train[val_idx]
    d_sub, d_val = durations_train[sub_idx], durations_train[val_idx]
    e_sub, e_val = events_train[sub_idx], events_train[val_idx]
    log_progress("3", f"Subtrain={len(sub_idx)}  val={len(val_idx)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log_progress("3", f"device={device}  candidates={len(DEEPSURV_GRID)}  max_epochs={MAX_EPOCHS}  patience={EARLY_STOPPING_PATIENCE}")

    all_results: list[dict[str, Any]] = []
    all_histories: list[pd.DataFrame] = []
    best_val_loss: float | None = None
    best_cfg: dict[str, Any] | None = None
    best_model_state: dict | None = None

    for ci, candidate in enumerate(DEEPSURV_GRID, 1):
        log_progress("3", f"  candidate {ci:2d}/{len(DEEPSURV_GRID)}  {candidate['hidden_dims']}  drop={candidate['dropout']}  lr={candidate['learning_rate']:.0e}  wd={candidate['weight_decay']:.0e}")
        try:
            result, hist_df, model = fit_candidate(
                candidate=candidate,
                X_sub=X_sub, durations_sub=d_sub, events_sub=e_sub,
                X_val=X_val, durations_val=d_val, events_val=e_val,
                input_dim=input_dim, seed=ctx.seed,
            )
        except Exception as exc:
            log_progress("3", f"  candidate {ci} failed: {exc}")
            continue
        all_results.append(result)
        all_histories.append(hist_df)
        log_progress("3", f"    val_loss={result['best_val_loss']:.5f}  best_epoch={result['best_epoch']}  trained={result['n_epochs_trained']}")

        if best_val_loss is None or result["best_val_loss"] < best_val_loss:
            best_val_loss = result["best_val_loss"]
            best_cfg = dict(candidate)
            best_cfg.update({"best_val_loss": result["best_val_loss"], "best_epoch": result["best_epoch"]})
            best_model_state = {k: v.cpu().clone() for k, v in model.net.state_dict().items()}

    if not all_results or best_cfg is None or best_model_state is None:
        raise RuntimeError("All DeepSurv candidates failed.")

    tuning_df = pd.DataFrame(all_results).sort_values(["best_val_loss", "candidate_id"]).reset_index(drop=True)
    materialize_table(ctx.con, tuning_df, "ev_d05_tuning_results")
    log_progress("3", f"Best: {best_cfg['hidden_dims']}  drop={best_cfg['dropout']}  lr={best_cfg['learning_rate']:.0e}  val_loss={best_cfg['best_val_loss']:.5f}")

    history_df = pd.concat(all_histories, ignore_index=True)
    materialize_table(ctx.con, history_df, "ev_d05_training_history")

    # --- Final fit on full training set ---
    log_progress("3", "Fitting final model on full training set")
    set_deterministic_state(ctx.seed)
    final_network = tt.practical.MLPVanilla(
        in_features=input_dim,
        num_nodes=list(best_cfg["hidden_dims"]),
        out_features=1,
        batch_norm=True,
        dropout=float(best_cfg["dropout"]),
        output_bias=False,
    )
    final_optimizer = tt.optim.AdamW(
        lr=float(best_cfg["learning_rate"]),
        decoupled_weight_decay=float(best_cfg["weight_decay"]),
    )
    final_model = CoxPH(final_network, final_optimizer)
    final_target = (durations_train.astype(np.float32), events_train.astype(np.float32))
    final_model.fit(
        X_train.astype(np.float32),
        final_target,
        batch_size=BATCH_SIZE,
        epochs=int(best_cfg["best_epoch"]),
        verbose=False,
        num_workers=DATA_LOADER_WORKERS,
    )

    # --- Risk scores + survival surface ---
    log_progress("3", "Computing baseline hazard and survival surface")
    final_model.compute_baseline_hazards()

    log_risk = final_model.predict(X_test.astype(np.float32))
    if isinstance(log_risk, tuple):
        log_risk = log_risk[0]
    log_risk = np.asarray(log_risk, dtype=float).reshape(-1)
    if not np.isfinite(log_risk).all():
        raise ValueError("Non-finite log partial hazards from final DeepSurv model.")

    max_week = max(
        int(np.ceil(durations_train.max())),
        int(np.ceil(durations_test.max())),
        max(ctx.benchmark_horizons),
    )
    time_grid = np.arange(0, max_week + 1, dtype=float)

    raw_surv = final_model.predict_surv_df(X_test.astype(np.float32))
    # raw_surv: index = time-points, columns = sample indices (0-based)
    # Align to integer week grid
    source_times = np.asarray(raw_surv.index, dtype=float)
    aligned_rows: list[np.ndarray] = []
    for w in range(max_week + 1):
        pos = int(np.searchsorted(source_times, float(w), side="right") - 1)
        if pos < 0:
            row = np.ones(raw_surv.shape[1], dtype=float)
        else:
            row = raw_surv.iloc[pos].to_numpy(dtype=float)
        aligned_rows.append(np.clip(row, 1e-8, 1.0))

    surv_wide = pd.DataFrame(
        aligned_rows,
        index=pd.Index(np.arange(0, max_week + 1, dtype=int), name="week"),
        columns=user_ids_test,
    )
    if surv_wide.isna().any().any():
        raise ValueError("Survival surface contains NaN after alignment.")
    if not np.isfinite(surv_wide.to_numpy()).all():
        raise ValueError("Survival surface contains non-finite values after alignment.")

    # --- Primary metrics ---
    log_progress("3", "Computing C-index and IBS")
    y_train_surv = Surv.from_arrays(
        event=events_train.astype(bool),
        time=durations_train,
    )
    y_test_surv = Surv.from_arrays(
        event=events_test.astype(bool),
        time=durations_test,
    )

    eval_surv = EvalSurv(
        surv=surv_wide,
        durations=durations_test,
        events=events_test,
        censor_surv="km",
    )
    c_index = float(eval_surv.concordance_td())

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
    materialize_table(ctx.con, primary_df, "ev_d05_primary_metrics")

    brier_horizon_df = (
        pd.DataFrame({"horizon_week": brier_times.astype(int), "brier_score": brier_scores.astype(float)})
        .loc[lambda df: df["horizon_week"].isin(ctx.benchmark_horizons)]
        .reset_index(drop=True)
    )
    materialize_table(ctx.con, brier_horizon_df, "ev_d05_brier_by_horizon")

    # --- Per-horizon secondary metrics ---
    log_progress("3", "Computing per-horizon secondary metrics")
    support_rows, sec_rows, cal_bin_rows = [], [], []
    pred_base = pd.DataFrame({
        "UserID": user_ids_test,
        "log_risk": log_risk,
        "duration": durations_test,
        "event": events_test,
    })
    max_ipcw_time = float(pd.DataFrame({"dur": durations_train, "ev": events_train}).query("ev==0")["dur"].max())

    for h in ctx.benchmark_horizons:
        pred_risk_h = 1.0 - surv_wide.loc[min(h, surv_wide.index.max()), user_ids_test].to_numpy(dtype=float)
        ev_df = pred_base.copy()
        ev_df["pred_risk_h"] = pred_risk_h
        ev_df["evaluable"] = (
            ((ev_df["event"] == 1) & (ev_df["duration"] <= h)) | (ev_df["duration"] >= h)
        ).astype(int)
        ev_df = ev_df.loc[ev_df["evaluable"] == 1].copy()
        if ev_df.empty:
            raise ValueError(f"No evaluable users at horizon {h}.")
        ev_df["obs_h"] = ((ev_df["event"] == 1) & (ev_df["duration"] <= h)).astype(int)

        support_rows.append({
            "horizon_week": int(h), "n_evaluable": int(len(ev_df)),
            "n_events": int(ev_df["obs_h"].sum()), "event_rate": float(ev_df["obs_h"].mean()),
        })

        obs_nq = int(ev_df["obs_h"].nunique())
        roc_val = float(roc_auc_score(ev_df["obs_h"], ev_df["pred_risk_h"])) if obs_nq >= 2 else float("nan")
        sec_rows.append({"horizon_week": int(h), "metric_name": "risk_auc", "metric_value": roc_val})

        supported_mask = (pred_base["duration"] < max_ipcw_time) & np.isfinite(pred_risk_h)
        sup_df = pred_base.loc[supported_mask].copy()
        sup_df["pred_risk_h"] = pred_risk_h[supported_mask.to_numpy()]
        if not sup_df.empty and sup_df["event"].nunique() >= 2:
            y_t = Surv.from_arrays(
                event=sup_df["event"].astype(bool).to_numpy(),
                time=sup_df["duration"].astype(float).to_numpy(),
            )
            try:
                td_auc = ipcw_auc(y_train_surv, y_t, sup_df["pred_risk_h"].to_numpy(), float(h))
            except Exception:
                td_auc = float("nan")
        else:
            td_auc = float("nan")
        sec_rows.append({"horizon_week": int(h), "metric_name": "td_auc_ipcw", "metric_value": td_auc})

        cal_bin_rows.extend(
            calibration_bins_df(ev_df["pred_risk_h"].to_numpy(), ev_df["obs_h"].to_numpy(), ctx.calibration_bins, h).to_dict("records")
        )

    materialize_table(ctx.con, pd.DataFrame(support_rows), "ev_d05_support_by_horizon")
    materialize_table(ctx.con, pd.DataFrame(sec_rows), "ev_d05_secondary_metrics")
    materialize_table(ctx.con, pd.DataFrame(cal_bin_rows), "ev_d05_calibration_bins")
    cal_summary = (
        pd.DataFrame(cal_bin_rows)
        .assign(abs_err=lambda df: (df["mean_pred_risk"] - df["observed_rate"]).abs())
        .groupby("horizon_week", as_index=False)
        .agg(mean_ace=("abs_err", "mean"), n_bins=("bin_index", "count"))
    )
    materialize_table(ctx.con, cal_summary, "ev_d05_calibration_summary")

    # --- Test predictions table ---
    test_pred_df = pd.DataFrame({"UserID": user_ids_test, "log_risk": log_risk,
                                  "duration": durations_test, "event": events_test})
    for h in ctx.benchmark_horizons:
        test_pred_df[f"pred_survival_{h}w"] = surv_wide.loc[min(h, surv_wide.index.max()), user_ids_test].to_numpy(dtype=float)
        test_pred_df[f"pred_risk_{h}w"] = 1.0 - test_pred_df[f"pred_survival_{h}w"]
    materialize_table(ctx.con, test_pred_df, "ev_d05_test_predictions")

    # --- Row diagnostics ---
    risk_for_brier = 1.0 - surv_wide.loc[min(max(ctx.benchmark_horizons), surv_wide.index.max()), user_ids_test].to_numpy(dtype=float)
    row_diag_df = pd.DataFrame([{
        "mean_log_risk": float(np.mean(log_risk)),
        "std_log_risk": float(np.std(log_risk)),
        "min_log_risk": float(np.min(log_risk)),
        "max_log_risk": float(np.max(log_risk)),
        "row_roc_auc_vs_event": float(roc_auc_score(events_test, risk_for_brier)),
        "row_pr_auc_vs_event": float(average_precision_score(events_test, risk_for_brier)),
    }])
    materialize_table(ctx.con, row_diag_df, "ev_d05_row_diagnostics")

    # ── Val-set predictions ────────────────────────────────────────────
    log_progress("3", "Generating val-set predictions (lp_d05)")
    val_df_raw = ctx.con.execute(f"SELECT * FROM ev_enrollment_static_val{_SPLIT}").fetchdf()
    user_ids_val = val_df_raw[ID_COL].astype(str).to_numpy()
    X_val = np.asarray(preprocessor.transform(val_df_raw[ALL_FEATURES]), dtype=np.float32)
    log_risk_val = final_model.predict(X_val)
    if isinstance(log_risk_val, tuple):
        log_risk_val = log_risk_val[0]
    log_risk_val = np.asarray(log_risk_val, dtype=float).reshape(-1)
    val_pred_df = pd.DataFrame({"UserID": user_ids_val, "lp_d05": log_risk_val})
    val_pred_path = ctx.models_dir / f"d05_val_pred{_SPLIT}.parquet"
    val_pred_df.to_parquet(val_pred_path, index=False)
    print_artifact(f"d05_val_pred{_SPLIT}", str(val_pred_path))

    # --- Save artefacts ---
    model_path = ctx.models_dir / f"{MODEL_ID}_model.pt"
    preproc_path = ctx.models_dir / f"{MODEL_ID}_preprocessor.joblib"
    torch.save(final_model.net.state_dict(), model_path)
    joblib.dump(preprocessor, preproc_path)
    print_artifact("model", str(model_path))
    print_artifact("preprocessor", str(preproc_path))

    meta = {
        "stage": STAGE_ID,
        "script": SCRIPT_NAME,
        "run_timestamp": _ts(),
        "seed": ctx.seed,
        "model_family": "deepsurv_cox_ph_neural",
        "duration_col": DURATION_COL,
        "event_col": EVENT_COL,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "all_features": ALL_FEATURES,
        "input_dim": int(input_dim),
        "best_candidate": {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in best_cfg.items()},
        "train_users": int(train_df[ID_COL].nunique()),
        "test_users": int(test_df[ID_COL].nunique()),
        "c_index": float(c_index),
        "ibs": float(ibs),
        "benchmark_horizons": ctx.benchmark_horizons,
        "model_path": str(model_path),
        "preprocessor_path": str(preproc_path),
    }
    meta_path = ctx.metadata_dir / "ev_d05_config.json"
    save_json(meta, meta_path)
    print_artifact("metadata", str(meta_path))

    log_progress("3", f"D05 complete — C-index={c_index:.4f}  IBS={ibs:.4f}")
    log_end("3")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    log_block("0", f"{STAGE_ID} — DeepSurv neural Cox PH (Família B comparable)")
    ctx = initialise_context()
    train_df, test_df = load_splits(ctx)
    tune_fit_evaluate(ctx, train_df, test_df)
    ctx.con.close()
    log_block("FIN", f"{STAGE_ID} finished successfully — exit 0")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
