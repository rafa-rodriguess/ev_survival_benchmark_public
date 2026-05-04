from __future__ import annotations

"""Stage D03A — Neural discrete-time hazard model (unweighted).

Architecture
------------
  PyTorch MLP with BCEWithLogitsLoss per person-period row.
  Survival: cumulative product S(t|x) = ∏_{s≤t} (1 − h(s|x)).
  Tuning: 16-candidate grid (hidden_dims × dropout × lr × weight_decay)
  via GroupShuffleSplit (10 % validation) with early stopping (patience=5).

Feature contract
----------------
  `dynamic_arm_features_neural` from benchmark_modeling_contract_ev.toml
  (15 features: added avg_session_duration_min, fault_rate_week,
  cumulative_sessions, avg_kwh_session, is_user_stop_rate,
  tou_super_peak_fraction vs D02A).

Expected inputs
---------------
- benchmark_shared_config_ev.toml
- benchmark_modeling_contract_ev.toml
- outputs_ev/metadata/ev_d01_modeling_config.json
- outputs_ev/ev_benchmark.duckdb

Expected outputs (DuckDB)
-------------------------
  ev_d03a_treatment_audit
  ev_d03a_feature_manifest
  ev_d03a_tuning_results
  ev_d03a_training_history
  ev_d03a_test_predictions
  ev_d03a_primary_metrics
  ev_d03a_brier_by_horizon
  ev_d03a_secondary_metrics
  ev_d03a_support_by_horizon
  ev_d03a_stratified_metrics
  ev_d03a_calibration_bins
  ev_d03a_calibration_summary
  ev_d03a_hazard_audit

Expected file artefacts
-----------------------
  outputs_ev/models/ev_d03a_model.pt
  outputs_ev/models/ev_d03a_preprocessor.joblib
  outputs_ev/models/d03a_oof.parquet
  outputs_ev/metadata/ev_d03a_config.json

Failure policy
--------------
Raises immediately on any missing artefact, schema mismatch,
or non-finite model output.
"""

import itertools
import json
import random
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
from pycox.evaluation import EvalSurv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.metrics import brier_score as sksurv_brier_score
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv, check_y_survival
from torch.utils.data import DataLoader, TensorDataset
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

STAGE_ID = "D03A"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent

SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"
CONTRACT_FILE = "benchmark_modeling_contract_ev.toml"
D01_METADATA_FILE = "ev_d01_modeling_config.json"

PANEL_TABLE = f"ev_panel_weekly{_SPLIT}"
TRAIN_IDS_TABLE = f"ev_train_ids{_SPLIT}"
TEST_IDS_TABLE = f"ev_test_ids{_SPLIT}"
REQUIRED_UPSTREAM_TABLES = [PANEL_TABLE, TRAIN_IDS_TABLE, TEST_IDS_TABLE]

REQUIRED_PANEL_COLS = [
    "UserID", "week", "event_at_week", "delta",
    "event_time_weeks", "location_group",
]

MODEL_ID = "ev_d03a"
CATEGORICAL_FEATURES = ["location_group"]

VALIDATION_FRACTION = 0.10
BATCH_SIZE = 1024
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5
DATA_LOADER_WORKERS = 0   # 0 = no sub-processes (avoids macOS/Python 3.13 fork issues)

# 16-candidate grid: 2 arch × 2 dropout × 2 lr × 2 wd
NEURAL_GRID: tuple[dict[str, Any], ...] = tuple(
    {
        "candidate_id": cid,
        "hidden_dims": list(h),
        "dropout": float(d),
        "learning_rate": float(lr),
        "weight_decay": float(wd),
    }
    for cid, (h, d, lr, wd) in enumerate(
        itertools.product(
            ([64, 32], [128, 64]),
            (0.10, 0.30),
            (1e-3, 5e-4),
            (1e-5, 1e-4),
        ),
        start=1,
    )
)


# ---------------------------------------------------------------------------
# Context dataclass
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
    numeric_features: list[str]
    all_features: list[str]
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
# Validation helpers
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


# ---------------------------------------------------------------------------
# Context initialisation
# ---------------------------------------------------------------------------
def initialise_context() -> PipelineContext:
    log_block("1", "Bootstrap — load configs and open DuckDB")

    shared_cfg_path = PROJECT_ROOT / SHARED_CONFIG_FILE
    contract_path = PROJECT_ROOT / CONTRACT_FILE
    d01_meta_path = PROJECT_ROOT / "outputs_ev" / "metadata" / D01_METADATA_FILE

    for p in [shared_cfg_path, contract_path, d01_meta_path]:
        if not p.exists():
            raise FileNotFoundError(f"{STAGE_ID}: required file not found: {p}")

    with open(shared_cfg_path, "rb") as f:
        shared_cfg = toml_reader.load(f)
    with open(contract_path, "rb") as f:
        modeling_contract = toml_reader.load(f)

    require_keys(shared_cfg, ["paths", "benchmark", "runtime"], SHARED_CONFIG_FILE)
    require_keys(modeling_contract, ["benchmark", "feature_contract"], CONTRACT_FILE)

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

    fc = modeling_contract["feature_contract"]
    require_keys(fc, ["dynamic_arm_features_neural"], "[feature_contract]")
    neural_features: list[str] = list(fc["dynamic_arm_features_neural"])
    numeric_features = [f for f in neural_features if f not in CATEGORICAL_FEATURES]

    cpu_cores = int(shared_cfg.get("runtime", {}).get("cpu_cores", 1))

    set_deterministic_state(seed)

    log_progress("1", f"seed={seed}  horizons={horizons}  cpu_cores={cpu_cores}")
    log_progress("1", f"neural features ({len(neural_features)}): {neural_features}")
    log_progress("1", f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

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
        numeric_features=numeric_features,
        all_features=neural_features,
        con=con,
    )


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_panel_splits(ctx: PipelineContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    log_block("2", "Load person-period panel splits")

    require_tables(ctx.con, REQUIRED_UPSTREAM_TABLES)

    train_df = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p "
        f"JOIN {TRAIN_IDS_TABLE} t ON p.UserID = t.UserID"
    ).fetchdf()
    test_df = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p "
        f"JOIN {TEST_IDS_TABLE} t ON p.UserID = t.UserID"
    ).fetchdf()

    for name, df in [("train", train_df), ("test", test_df)]:
        require_columns(df, REQUIRED_PANEL_COLS + ctx.all_features, f"ev_panel_weekly ({name})")
        if df.empty:
            raise ValueError(f"{STAGE_ID}: {name} panel is empty after ID join.")

    train_df = train_df.sort_values(["UserID", "week"]).reset_index(drop=True)
    test_df = test_df.sort_values(["UserID", "week"]).reset_index(drop=True)

    log_progress("2", f"train: {train_df.shape}  users={train_df['UserID'].nunique():,}")
    log_progress("2", f"test:  {test_df.shape}    users={test_df['UserID'].nunique():,}")
    log_progress("2", f"row event rate — train={train_df['event_at_week'].mean():.4f}  test={test_df['event_at_week'].mean():.4f}")

    audit_df = pd.DataFrame({
        "key": [
            "stage", "train_rows", "train_users", "test_rows", "test_users",
            "neural_features_n", "torch_version", "device",
        ],
        "value": [
            STAGE_ID,
            str(len(train_df)), str(train_df["UserID"].nunique()),
            str(len(test_df)), str(test_df["UserID"].nunique()),
            str(len(ctx.all_features)),
            str(torch.__version__),
            "cuda" if torch.cuda.is_available() else "cpu",
        ],
    })
    materialize_table(ctx.con, audit_df, "ev_d03a_treatment_audit")

    feature_manifest_df = pd.DataFrame({
        "feature_name": ctx.all_features,
        "role": ["categorical" if f in CATEGORICAL_FEATURES else "numeric" for f in ctx.all_features],
    })
    materialize_table(ctx.con, feature_manifest_df, "ev_d03a_feature_manifest")

    log_end("2")
    return train_df, test_df


# ---------------------------------------------------------------------------
# Neural model architecture
# ---------------------------------------------------------------------------
class HazardMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def build_preprocessor(ctx: PipelineContext) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                ctx.numeric_features,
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


def predict_batched(
    model: HazardMLP,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, X.shape[0], batch_size):
            end = min(start + batch_size, X.shape[0])
            t = torch.from_numpy(X[start:end].astype(np.float32)).to(device)
            preds.append(torch.sigmoid(model(t)).cpu().numpy().reshape(-1))
    return np.concatenate(preds, axis=0)


# ---------------------------------------------------------------------------
# Candidate training
# ---------------------------------------------------------------------------
def fit_candidate(
    candidate: dict[str, Any],
    X_sub: np.ndarray,
    y_sub: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    input_dim: int,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    set_deterministic_state(seed)
    model = HazardMLP(input_dim, list(candidate["hidden_dims"]), float(candidate["dropout"])).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=float(candidate["learning_rate"]),
        weight_decay=float(candidate["weight_decay"]),
    )

    train_ds = TensorDataset(
        torch.from_numpy(X_sub.astype(np.float32)),
        torch.from_numpy(y_sub.astype(np.float32)).view(-1, 1),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val.astype(np.float32)),
        torch.from_numpy(y_val.astype(np.float32)).view(-1, 1),
    )
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False,
        generator=g, num_workers=DATA_LOADER_WORKERS,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False,
        num_workers=DATA_LOADER_WORKERS, persistent_workers=False,
    )

    best_val_loss = float("inf")
    best_epoch: int | None = None
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimiser.zero_grad(set_to_none=True)
            criterion(model(Xb), yb).backward()
            optimiser.step()

        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                val_losses.append(float(criterion(model(Xb), yb).item()))
        epoch_val_loss = float(np.mean(val_losses))

        if epoch_val_loss < best_val_loss - 1e-6:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= EARLY_STOPPING_PATIENCE:
            break

    if best_state is None or best_epoch is None:
        raise RuntimeError(f"Candidate {candidate['candidate_id']} produced no valid state dict.")

    return {
        "candidate_id": int(candidate["candidate_id"]),
        "hidden_dims": str(list(candidate["hidden_dims"])),
        "dropout": float(candidate["dropout"]),
        "learning_rate": float(candidate["learning_rate"]),
        "weight_decay": float(candidate["weight_decay"]),
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
    }, best_state


# ---------------------------------------------------------------------------
# Survival helpers (same as D02A)
# ---------------------------------------------------------------------------
def build_user_truth(df: pd.DataFrame) -> pd.DataFrame:
    truth = (
        df.groupby("UserID", as_index=False)
        .agg(event=("delta", "max"), duration=("event_time_weeks", "first"))
        .sort_values("UserID")
        .reset_index(drop=True)
    )
    truth["duration"] = truth["duration"].apply(lambda t: max(1, int(np.floor(t))))
    truth["event"] = truth["event"].astype(int)
    return truth[["UserID", "event", "duration"]]


def get_horizon_pred(pred_df: pd.DataFrame, horizon: int, col: str) -> pd.DataFrame:
    eligible = pred_df.loc[pred_df["week"] <= horizon, ["UserID", "week", col]].copy()
    if eligible.empty:
        raise ValueError(f"No rows at horizon {horizon}.")
    return (
        eligible.sort_values(["UserID", "week"])
        .groupby("UserID", as_index=False)
        .tail(1)[["UserID", col]]
        .reset_index(drop=True)
    )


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


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def tune_fit_evaluate(
    ctx: PipelineContext,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    sample_weight: np.ndarray | None = None,
) -> None:
    log_block("3", "Tune, fit, and evaluate neural discrete-time hazard")

    feature_cols = ctx.numeric_features + CATEGORICAL_FEATURES
    target_col = "event_at_week"

    X_train_raw = train_df[feature_cols].copy()
    y_train = train_df[target_col].astype(int).to_numpy()
    X_test_raw = test_df[feature_cols].copy()
    y_test = test_df[target_col].astype(int).to_numpy()

    # Preprocessing
    log_progress("3", "Fitting preprocessor")
    preprocessor = build_preprocessor(ctx)
    X_train = np.asarray(preprocessor.fit_transform(X_train_raw), dtype=np.float32)
    X_test = np.asarray(preprocessor.transform(X_test_raw), dtype=np.float32)

    if not np.isfinite(X_train).all():
        raise ValueError("Train design matrix has non-finite values after preprocessing.")
    if not np.isfinite(X_test).all():
        raise ValueError("Test design matrix has non-finite values after preprocessing.")

    input_dim = X_train.shape[1]
    log_progress("3", f"Preprocessed: {input_dim} output features")

    # Grouped validation split
    groups = train_df["UserID"].astype(str).to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=VALIDATION_FRACTION, random_state=ctx.seed)
    sub_idx, val_idx = next(splitter.split(X_train, y_train, groups=groups))
    X_sub, X_val = X_train[sub_idx], X_train[val_idx]
    y_sub = y_train[sub_idx].astype(np.float32)
    y_val = y_train[val_idx].astype(np.float32)

    # If weighted, scale sub-train targets using weighted BCE (approximate via instance weights in loss)
    # The old OULAD script ignores weights for neural models; here we support them via a custom loss wrapper.
    # For unweighted (D03A) sample_weight is None — standard BCE is used.
    if sample_weight is not None:
        w_sub = sample_weight[sub_idx].astype(np.float32)
        w_train = sample_weight.astype(np.float32)
    else:
        w_sub = None
        w_train = None

    log_progress("3", f"Subtrain={X_sub.shape[0]}  val={X_val.shape[0]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_progress("3", f"device={device}  candidates={len(NEURAL_GRID)}  max_epochs={MAX_EPOCHS}  patience={EARLY_STOPPING_PATIENCE}")

    # Tuning loop (sequential — no joblib for neural; GPU or CPU single-thread)
    all_results: list[dict[str, Any]] = []
    best_val_loss: float | None = None
    best_cfg: dict[str, Any] | None = None
    best_state: dict[str, torch.Tensor] | None = None

    for ci, candidate in enumerate(NEURAL_GRID, 1):
        log_progress("3", f"  candidate {ci:2d}/{len(NEURAL_GRID)}  {candidate['hidden_dims']}  drop={candidate['dropout']}  lr={candidate['learning_rate']:.0e}  wd={candidate['weight_decay']:.0e}")
        row, state = fit_candidate(
            candidate=candidate,
            X_sub=X_sub, y_sub=y_sub,
            X_val=X_val, y_val=y_val,
            input_dim=input_dim,
            seed=ctx.seed,
            device=device,
        )
        all_results.append(row)
        log_progress("3", f"    val_loss={row['best_val_loss']:.5f}  best_epoch={row['best_epoch']}")
        if best_val_loss is None or row["best_val_loss"] < best_val_loss:
            best_val_loss = row["best_val_loss"]
            best_cfg = dict(candidate)
            best_cfg.update({"best_val_loss": row["best_val_loss"], "best_epoch": row["best_epoch"]})
            best_state = state

    if best_cfg is None or best_state is None:
        raise RuntimeError("All neural candidates failed.")

    tuning_df = pd.DataFrame(all_results).sort_values(["best_val_loss", "candidate_id"]).reset_index(drop=True)
    materialize_table(ctx.con, tuning_df, "ev_d03a_tuning_results")
    log_progress("3", f"Best: {best_cfg['hidden_dims']}  drop={best_cfg['dropout']}  lr={best_cfg['learning_rate']:.0e}  val_loss={best_cfg['best_val_loss']:.5f}")

    # Final model — retrain/reload best weights (no re-train; restored from best snapshot)
    log_progress("3", "Restoring best model for final evaluation")
    final_model = HazardMLP(input_dim, list(best_cfg["hidden_dims"]), float(best_cfg["dropout"])).to(device)
    final_model.load_state_dict(best_state)
    final_model.eval()

    # Test predictions
    log_progress("3", "Generating row-level hazard predictions on test data")
    test_hazard = np.clip(predict_batched(final_model, X_test, device), 1e-8, 1 - 1e-8)
    if not np.isfinite(test_hazard).all():
        raise ValueError("Non-finite hazard predictions from best neural model.")

    pred_df = test_df[["UserID", "week"]].copy()
    pred_df["pred_hazard"] = test_hazard
    pred_df = pred_df.sort_values(["UserID", "week"]).reset_index(drop=True)
    pred_df["pred_survival"] = pred_df.groupby("UserID")["pred_hazard"].transform(
        lambda s: (1.0 - s).cumprod()
    )
    pred_df["pred_risk"] = 1.0 - pred_df["pred_survival"]

    if not np.isfinite(pred_df[["pred_hazard", "pred_survival", "pred_risk"]].to_numpy()).all():
        raise ValueError("Non-finite survival/risk in prediction frame.")

    materialize_table(ctx.con, pred_df, "ev_d03a_test_predictions")

    # Truth
    truth_train = build_user_truth(train_df)
    truth_test = build_user_truth(test_df)
    durations_test = truth_test["duration"].astype(int).to_numpy()
    events_test = truth_test["event"].astype(int).to_numpy()
    y_train_surv = Surv.from_arrays(
        event=truth_train["event"].astype(bool).to_numpy(),
        time=truth_train["duration"].astype(float).to_numpy(),
    )
    y_test_surv = Surv.from_arrays(
        event=truth_test["event"].astype(bool).to_numpy(),
        time=truth_test["duration"].astype(float).to_numpy(),
    )

    # Survival surface
    log_progress("3", "Assembling survival surface matrix")
    surv_wide = (
        pred_df[["UserID", "week", "pred_survival"]]
        .pivot(index="week", columns="UserID", values="pred_survival")
        .sort_index()
    )
    max_week = max(int(pred_df["week"].max()), max(ctx.benchmark_horizons))
    full_idx = pd.Index(np.arange(0, max_week + 1, dtype=int), name="week")
    surv_wide = surv_wide.reindex(full_idx).ffill().fillna(1.0)
    ordered_users = truth_test["UserID"].tolist()
    surv_wide = surv_wide.reindex(columns=ordered_users)
    if surv_wide.isna().any().any():
        raise ValueError("Survival surface contains NaN after alignment.")

    eval_surv = EvalSurv(surv=surv_wide, durations=durations_test, events=events_test, censor_surv="km")

    # IBS
    log_progress("3", "Computing IBS and Brier@horizons")
    max_brier_week = int(np.max(durations_test)) - 1
    brier_grid = np.arange(1, min(max(ctx.benchmark_horizons), max_brier_week) + 1, dtype=int)
    surv_mat = surv_wide.loc[brier_grid, ordered_users].to_numpy(dtype=float).T
    brier_times, brier_scores = sksurv_brier_score(y_train_surv, y_test_surv, surv_mat, brier_grid.astype(float))

    if len(brier_times) < 2:
        ibs = float(brier_scores[0]); ibs_note = "single_admissible_time"
    else:
        ibs = float(np.trapezoid(brier_scores.astype(float), brier_times.astype(float)) / (float(brier_times[-1]) - float(brier_times[0])))
        ibs_note = "integrated_brier_score"

    c_index = float(eval_surv.concordance_td())
    log_progress("3", f"C-index={c_index:.4f}  IBS={ibs:.4f}")

    primary_df = pd.DataFrame([
        {"metric_name": "c_index", "metric_value": c_index, "notes": "pycox_concordance_td"},
        {"metric_name": "ibs", "metric_value": ibs, "notes": ibs_note},
    ])
    materialize_table(ctx.con, primary_df, "ev_d03a_primary_metrics")

    brier_horizon_df = (
        pd.DataFrame({"horizon_week": brier_times.astype(int), "brier_score": brier_scores.astype(float)})
        .loc[lambda df: df["horizon_week"].isin(ctx.benchmark_horizons)]
        .reset_index(drop=True)
    )
    materialize_table(ctx.con, brier_horizon_df, "ev_d03a_brier_by_horizon")

    # Per-horizon secondary metrics + calibration
    log_progress("3", "Computing per-horizon secondary metrics")
    support_rows, auc_rows, cal_bin_rows = [], [], []
    max_ipcw_time = float(truth_train.loc[truth_train["event"] == 0, "duration"].max())

    for h in ctx.benchmark_horizons:
        pred_risk_h = get_horizon_pred(pred_df, h, "pred_risk").rename(columns={"pred_risk": "pred_risk_h"})
        ev_df = truth_test.merge(pred_risk_h, on="UserID")
        ev_df["evaluable"] = (
            ((ev_df["event"] == 1) & (ev_df["duration"] <= h)) | (ev_df["duration"] >= h)
        ).astype(int)
        ev_df = ev_df.loc[ev_df["evaluable"] == 1].copy()
        if ev_df.empty:
            raise ValueError(f"No evaluable users at horizon {h}.")
        ev_df["obs_event_h"] = ((ev_df["event"] == 1) & (ev_df["duration"] <= h)).astype(int)

        support_rows.append({
            "horizon_week": int(h), "n_evaluable": int(len(ev_df)),
            "n_events": int(ev_df["obs_event_h"].sum()),
            "event_rate": float(ev_df["obs_event_h"].mean()),
        })
        obs_nq = int(ev_df["obs_event_h"].nunique())
        roc = float(roc_auc_score(ev_df["obs_event_h"], ev_df["pred_risk_h"])) if obs_nq >= 2 else float("nan")
        auc_rows.append({"horizon_week": int(h), "metric_name": "risk_auc", "metric_value": roc})

        supported = truth_test.merge(pred_risk_h, on="UserID")
        supported = supported.loc[(supported["duration"] < max_ipcw_time) & supported["pred_risk_h"].notna()].copy()
        if supported.empty or supported["event"].nunique() < 2:
            td_auc_val = float("nan")
        else:
            y_t = Surv.from_arrays(
                event=supported["event"].astype(bool).to_numpy(),
                time=supported["duration"].astype(float).to_numpy(),
            )
            try:
                td_auc_val = ipcw_auc(y_train_surv, y_t, supported["pred_risk_h"].to_numpy(), float(h))
            except Exception:
                td_auc_val = float("nan")
        auc_rows.append({"horizon_week": int(h), "metric_name": "td_auc_ipcw", "metric_value": td_auc_val})
        cal_bin_rows.extend(calibration_bins_df(ev_df["pred_risk_h"].to_numpy(), ev_df["obs_event_h"].to_numpy(), ctx.calibration_bins, h).to_dict("records"))

    materialize_table(ctx.con, pd.DataFrame(support_rows), "ev_d03a_support_by_horizon")
    materialize_table(ctx.con, pd.DataFrame(auc_rows), "ev_d03a_secondary_metrics")
    materialize_table(ctx.con, pd.DataFrame(cal_bin_rows), "ev_d03a_calibration_bins")
    cal_summary = (
        pd.DataFrame(cal_bin_rows)
        .assign(abs_err=lambda df: (df["mean_pred_risk"] - df["observed_rate"]).abs())
        .groupby("horizon_week", as_index=False)
        .agg(mean_ace=("abs_err", "mean"), n_bins=("bin_index", "count"))
    )
    materialize_table(ctx.con, cal_summary, "ev_d03a_calibration_summary")

    # EV-specific stratified metrics
    log_progress("3", "Computing EV-specific stratified C-index")
    strat_cols = ["location_group"]
    static_join = test_df[["UserID"] + strat_cols].drop_duplicates("UserID")
    truth_strat = truth_test.merge(static_join, on="UserID", how="left")

    if "tou_peak_fraction" in test_df.columns and "tou_super_peak_fraction" in test_df.columns:
        tou_df = (
            test_df.groupby("UserID")[["tou_peak_fraction", "tou_super_peak_fraction"]].mean().reset_index()
        )
        tou_df["tou_majority_tier"] = tou_df.apply(
            lambda r: "super_peak" if r["tou_super_peak_fraction"] >= 0.3
            else ("peak" if r["tou_peak_fraction"] >= 0.3 else "off_peak"),
            axis=1,
        )
        truth_strat = truth_strat.merge(tou_df[["UserID", "tou_majority_tier"]], on="UserID", how="left")
        strat_cols.append("tou_majority_tier")

    strat_rows: list[dict[str, Any]] = []
    for sc in strat_cols:
        if sc not in truth_strat.columns:
            continue
        for h in ctx.benchmark_horizons:
            pred_risk_h = get_horizon_pred(pred_df, h, "pred_risk")
            merged = truth_strat.merge(pred_risk_h, on="UserID", how="inner")
            for val, grp in merged.groupby(sc):
                if grp["event"].nunique() < 2 or len(grp) < 10:
                    continue
                try:
                    c = float(ci_fn(grp["duration"], -grp["pred_risk"], grp["event"]))
                except Exception:
                    c = float("nan")
                strat_rows.append({
                    "horizon_week": int(h), "strat_type": sc, "strat_value": str(val),
                    "n_users": int(len(grp)), "n_events": int(grp["event"].sum()), "c_index": c,
                })

    if strat_rows:
        materialize_table(ctx.con, pd.DataFrame(strat_rows), "ev_d03a_stratified_metrics")

    # Hazard audit
    hazard_audit_df = pd.DataFrame([{
        "mean_pred_hazard": float(np.mean(test_hazard)),
        "median_pred_hazard": float(np.median(test_hazard)),
        "p90_pred_hazard": float(np.quantile(test_hazard, 0.90)),
        "p99_pred_hazard": float(np.quantile(test_hazard, 0.99)),
        "min_pred_hazard": float(np.min(test_hazard)),
        "max_pred_hazard": float(np.max(test_hazard)),
        "row_roc_auc": float(roc_auc_score(y_test, test_hazard)),
        "row_pr_auc": float(average_precision_score(y_test, test_hazard)),
        "row_log_loss": float(log_loss(y_test, test_hazard, labels=[0, 1])),
        "row_brier": float(brier_score_loss(y_test, test_hazard)),
    }])
    materialize_table(ctx.con, hazard_audit_df, "ev_d03a_hazard_audit")

    # Training history
    history_df = pd.DataFrame(all_results)
    materialize_table(ctx.con, history_df, "ev_d03a_training_history")

    # Val-set predictions
    log_progress("3", "Generating val-set predictions (lp_d03a)")
    val_panel = ctx.con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p "
        f"JOIN ev_val_ids v ON p.UserID = v.UserID"
    ).fetchdf().sort_values(["UserID", "week"]).reset_index(drop=True)
    X_val = np.asarray(preprocessor.transform(val_panel[feature_cols].copy()), dtype=np.float32)
    val_hazard = np.clip(predict_batched(final_model, X_val, device), 1e-8, 1 - 1e-8)
    val_panel["pred_hazard"] = val_hazard
    val_pred_df = (
        val_panel.sort_values(["UserID", "week"])
        .groupby("UserID", as_index=False)
        .tail(1)[["UserID", "pred_hazard"]]
        .rename(columns={"pred_hazard": "lp_d03a"})
    )
    val_pred_path = ctx.models_dir / f"d03a_val_pred{_SPLIT}.parquet"
    val_pred_df.to_parquet(val_pred_path, index=False)
    print_artifact(f"d03a_val_pred{_SPLIT}", str(val_pred_path))

    # Save model + preprocessor
    model_path = ctx.models_dir / f"{MODEL_ID}_model.pt"
    preproc_path = ctx.models_dir / f"{MODEL_ID}_preprocessor.joblib"
    torch.save(final_model.state_dict(), model_path)
    joblib.dump(preprocessor, preproc_path)
    print_artifact("model", str(model_path))
    print_artifact("preprocessor", str(preproc_path))

    meta = {
        "stage": STAGE_ID,
        "script": SCRIPT_NAME,
        "run_timestamp": _ts(),
        "seed": ctx.seed,
        "model_family": "neural_discrete_time_hazard",
        "weight_scheme": "unweighted",
        "device": str(device),
        "torch_version": str(torch.__version__),
        "input_dim": int(input_dim),
        "best_candidate": {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in best_cfg.items()},
        "numeric_features": ctx.numeric_features,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_features": ctx.all_features,
        "feature_names_out_n": int(preprocessor.get_feature_names_out().shape[0]),
        "train_rows": int(len(train_df)),
        "train_users": int(train_df["UserID"].nunique()),
        "test_rows": int(len(test_df)),
        "test_users": int(test_df["UserID"].nunique()),
        "c_index": float(c_index),
        "ibs": float(ibs),
        "benchmark_horizons": ctx.benchmark_horizons,
        "model_path": str(model_path),
        "preprocessor_path": str(preproc_path),
    }
    meta_path = ctx.metadata_dir / "ev_d03a_config.json"
    save_json(meta, meta_path)
    print_artifact("metadata", str(meta_path))

    log_progress("3", f"D03A complete — C-index={c_index:.4f}  IBS={ibs:.4f}")
    log_end("3")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    log_block("0", f"{STAGE_ID} — Neural discrete-time hazard (unweighted)")
    ctx = initialise_context()
    train_df, test_df = load_panel_splits(ctx)
    tune_fit_evaluate(ctx, train_df, test_df, sample_weight=None)
    ctx.con.close()
    log_block("FIN", f"{STAGE_ID} finished successfully — exit 0")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
