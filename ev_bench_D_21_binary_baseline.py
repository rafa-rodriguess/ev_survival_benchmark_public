from __future__ import annotations

"""Stage D21 — Binary classification baseline (Família B — comparable static).

Purpose: empirically quantify the gap between binary ML classifiers and
survival models. Addresses the standard reviewer question "why not XGBoost?".

Design
------
- Uses identical static enrollment features as D04 (Cox PH comparable window)
- Trains XGBoost and LightGBM classifiers for churn horizons W ∈ {12, 24, 52}
- Users censored BEFORE horizon W are excluded (naive industry practice, no IPCW)
- Metrics: ROC-AUC, F1@best-threshold, Brier Score @ W, C-index (via predict_proba)
- Records how many users are lost per horizon (data loss from censoring exclusion)
- Stores results to DuckDB + next_paper.md §12.5 evidence

Key limitations documented (for paper argument):
  1. Censored users excluded → data loss 2–18% depending on W
  2. Cannot produce calibrated survival curves across multiple horizons
  3. Single horizon lock-in — W=12 and W=52 models are incompatible

Expected output tables
----------------------
  ev_d21_results          — AUC, F1, Brier, C-index per model/horizon
  ev_d21_data_loss        — how many users dropped per horizon
  ev_d21_test_predictions — UserID, horizon_weeks, model, proba, label
  ev_d21_primary_metrics  — canonical leaderboard row (best AUC @ W=52)
"""

import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index as ci_fn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ev_exec_log import log_exec

if sys.version_info >= (3, 11):
    import tomllib as toml_reader
else:
    import tomli as toml_reader

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
import os as _os
_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")

STAGE_ID = "D21"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent

SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"
CONTRACT_FILE = "benchmark_modeling_contract_ev.toml"

TRAIN_TABLE = f"ev_enrollment_static_train{_SPLIT}"
TEST_TABLE = f"ev_enrollment_static_test{_SPLIT}"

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

HORIZONS_WEEKS = [12, 24, 52]
SEED = 42


# ---------------------------------------------------------------------------
# Logging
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


def log(msg: str) -> None:
    print(f"  [D21] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
def load_context() -> dict[str, Any]:
    with open(PROJECT_ROOT / SHARED_CONFIG_FILE, "rb") as f:
        shared = toml_reader.load(f)
    with open(PROJECT_ROOT / CONTRACT_FILE, "rb") as f:
        contract = toml_reader.load(f)

    output_dir = PROJECT_ROOT / shared["paths"]["output_dir"]
    duckdb_path = output_dir / shared["paths"]["duckdb_filename"]

    return {
        "output_dir": output_dir,
        "duckdb_path": duckdb_path,
        "seed": shared.get("benchmark", {}).get("seed", SEED),
    }


def require_tables(con: duckdb.DuckDBPyConnection, tables: list[str]) -> None:
    existing = set(con.execute("SHOW TABLES").fetchdf()["name"].tolist())
    missing = [t for t in tables if t not in existing]
    if missing:
        raise FileNotFoundError(f"{STAGE_ID}: missing DuckDB table(s): {', '.join(missing)}")


def materialize(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, tbl: str) -> None:
    tbl = f"{tbl}{_SPLIT}"
    con.execute(f"DROP TABLE IF EXISTS {tbl}")
    con.register("_tmp", df)
    con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM _tmp")
    con.unregister("_tmp")
    n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    log(f"→ {tbl}: {n:,} rows")


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ], remainder="drop")


# ---------------------------------------------------------------------------
# Data prep: binary label at horizon W
# ---------------------------------------------------------------------------
def make_binary_data(
    df: pd.DataFrame,
    horizon_weeks: int,
) -> tuple[pd.DataFrame, int, int]:
    """
    Create binary label for churn within horizon_weeks.

    Include only users where:
      - They churned (delta=1) at any time, OR
      - They were observed for at least horizon_weeks (survived + censored after W)

    Users censored BEFORE horizon W are excluded (naive practice — no IPCW).
    This is exactly what an industry binary classifier would do.

    Returns (filtered_df_with_label, n_included, n_excluded_censored)
    """
    total = len(df)
    # Churned before or at horizon → label=1
    # Observed past horizon (active or censored after W) → label=0
    # Censored before horizon and didn't churn → EXCLUDED
    churned_before_W = (df[EVENT_COL] == 1) & (df[DURATION_COL] <= horizon_weeks)
    survived_past_W = df[DURATION_COL] > horizon_weeks

    included = df[churned_before_W | survived_past_W].copy()
    excluded = total - len(included)

    included["label"] = (
        (included[EVENT_COL] == 1) & (included[DURATION_COL] <= horizon_weeks)
    ).astype(int)

    return included, len(included), excluded


# ---------------------------------------------------------------------------
# Threshold search for best F1
# ---------------------------------------------------------------------------
def best_f1_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 91)
    best_t, best_f1 = 0.5, 0.0
    for t in thresholds:
        f1 = f1_score(y_true, (y_proba >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1


# ---------------------------------------------------------------------------
# Train + evaluate one model at one horizon
# ---------------------------------------------------------------------------
def train_evaluate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    horizon_weeks: int,
    model_name: str,
    seed: int,
) -> dict[str, Any] | None:
    # Prepare binary data
    train_bin, n_train, excl_train = make_binary_data(train_df, horizon_weeks)
    test_bin, n_test, excl_test = make_binary_data(test_df, horizon_weeks)

    log(f"  W={horizon_weeks:2d}w | {model_name} | train={n_train:,} (excl={excl_train:,}) | test={n_test:,} (excl={excl_test:,})")

    if n_train < 100 or n_test < 50:
        log(f"  SKIP — insufficient data after censoring exclusion")
        return None

    X_train = train_bin[ALL_FEATURES]
    y_train = train_bin["label"].values
    X_test = test_bin[ALL_FEATURES]
    y_test = test_bin["label"].values

    # Build model
    prep = build_preprocessor()
    X_tr = prep.fit_transform(X_train)
    X_te = prep.transform(X_test)

    if model_name == "XGBoost":
        try:
            from xgboost import XGBClassifier
            clf = XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5,
                reg_alpha=0.1,
                reg_lambda=1.0,
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=-1,
                verbosity=0,
            )
        except ImportError:
            log("  XGBoost not available — skipping")
            return None
    elif model_name == "LightGBM":
        try:
            from lightgbm import LGBMClassifier
            clf = LGBMClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=20,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
        except ImportError:
            log("  LightGBM not available — skipping")
            return None
    else:
        raise ValueError(f"Unknown model: {model_name}")

    clf.fit(X_tr, y_train)
    y_proba = clf.predict_proba(X_te)[:, 1]

    # Metrics
    if len(np.unique(y_test)) < 2:
        return None  # só uma classe no test — AUC indefinido
    auc = roc_auc_score(y_test, y_proba)
    ap = average_precision_score(y_test, y_proba)
    brier = brier_score_loss(y_test, y_proba)
    thresh, f1 = best_f1_threshold(y_test, y_proba)

    # C-index: treat proba as risk score (higher proba = more likely to churn)
    # Use full test data (including censored-before-W users) for fair C-index comparison
    # with survival models
    # For users in test_bin only (same subset as AUC)
    # Use event_time_weeks as duration for concordance
    durations = test_bin[DURATION_COL].values
    events = test_bin[EVENT_COL].values.astype(bool)
    try:
        # y_proba is P(churn) — higher = shorter duration — lifelines ci_fn
        # interprets higher score as longer survival, so we negate to get
        # the correct orientation: concordance_index(durations, -risk_score, events)
        cindex = ci_fn(durations, -y_proba, events)
    except Exception:
        cindex = float("nan")

    churn_rate = y_test.mean()

    log(f"    AUC={auc:.4f} | C-index={cindex:.4f} | F1@{thresh:.2f}={f1:.4f} | Brier={brier:.4f} | churn_rate={churn_rate:.3f}")

    return {
        "model": model_name,
        "horizon_weeks": horizon_weeks,
        "n_train": n_train,
        "n_test": n_test,
        "n_excluded_train": excl_train,
        "n_excluded_test": excl_test,
        "pct_excluded_test": round(excl_test / len(test_df) * 100, 1),
        "churn_rate_test": round(float(churn_rate), 4),
        "roc_auc": round(float(auc), 4),
        "avg_precision": round(float(ap), 4),
        "brier_score": round(float(brier), 4),
        "f1_best": round(float(f1), 4),
        "f1_threshold": round(float(thresh), 2),
        "c_index": round(float(cindex), 4),
        "test_probas": y_proba.tolist(),
        "test_user_ids": test_bin[ID_COL].tolist(),
        "test_labels": y_test.tolist(),
        "test_duration": durations.tolist(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    log_block("INIT", "D21 Binary Classification Baseline")

    ctx = load_context()
    con = duckdb.connect(str(ctx["duckdb_path"]))
    require_tables(con, [TRAIN_TABLE, TEST_TABLE])

    train_df = con.execute(
        f"SELECT {ID_COL}, {DURATION_COL}, {EVENT_COL}, "
        f"{', '.join(ALL_FEATURES)} FROM {TRAIN_TABLE}"
    ).fetchdf()
    test_df = con.execute(
        f"SELECT {ID_COL}, {DURATION_COL}, {EVENT_COL}, "
        f"{', '.join(ALL_FEATURES)} FROM {TEST_TABLE}"
    ).fetchdf()

    log(f"Train: {len(train_df):,} users | Test: {len(test_df):,} users")
    log(f"Train churn rate: {train_df[EVENT_COL].mean():.3f} | Test: {test_df[EVENT_COL].mean():.3f}")
    log_end("INIT")

    # -----------------------------------------------------------------------
    log_block("MODELS", "Train XGBoost + LightGBM across horizons")
    results = []
    predictions = []
    data_loss = []

    for horizon in HORIZONS_WEEKS:
        log(f"\n--- Horizon W={horizon}w ---")
        for mname in ["XGBoost", "LightGBM"]:
            res = train_evaluate(train_df, test_df, horizon, mname, ctx["seed"])
            if res is None:
                continue

            # Store test predictions
            for uid, prob, lbl, dur in zip(
                res.pop("test_user_ids"),
                res.pop("test_probas"),
                res.pop("test_labels"),
                res.pop("test_duration"),
            ):
                predictions.append({
                    "UserID": uid,
                    "horizon_weeks": horizon,
                    "model": mname,
                    "proba": round(float(prob), 6),
                    "label": int(lbl),
                    "event_time_weeks": float(dur),
                })

            data_loss.append({
                "model": mname,
                "horizon_weeks": horizon,
                "n_train_total": len(train_df),
                "n_test_total": len(test_df),
                "n_excluded_train": res["n_excluded_train"],
                "n_excluded_test": res["n_excluded_test"],
                "pct_excluded_test": res["pct_excluded_test"],
            })

            results.append(res)

    log_end("MODELS")

    # -----------------------------------------------------------------------
    log_block("STORE", "Materialise DuckDB tables")

    results_df = pd.DataFrame(results)
    loss_df = pd.DataFrame(data_loss)
    preds_df = pd.DataFrame(predictions)

    materialize(con, results_df, "ev_d21_results")
    materialize(con, loss_df, "ev_d21_data_loss")
    materialize(con, preds_df, "ev_d21_test_predictions")

    # Primary metrics — best model at W=52 (canonical comparison with survival leaderboard)
    # Fallback: usar maior horizon disponível se W=52 não tiver resultados válidos
    _df52 = results_df[results_df["horizon_weeks"] == 52].dropna(subset=["roc_auc"])
    if _df52.empty:
        _horizons_avail = sorted(results_df["horizon_weeks"].dropna().unique(), reverse=True)
        _df52 = results_df[results_df["horizon_weeks"] == _horizons_avail[0]].dropna(subset=["roc_auc"]) if _horizons_avail else pd.DataFrame()
    if _df52.empty:
        print("  [D21] WARNING: no valid results for primary metrics — skipping", flush=True)
        primary = pd.DataFrame([{"stage": "D21", "model": "N/A", "family": "Binary ML Baseline",
                                  "c_index": float("nan"), "roc_auc_at_52w": float("nan"),
                                  "brier_at_52w": float("nan"), "f1_at_52w": float("nan"),
                                  "pct_users_excluded": float("nan"),
                                  "note": "no valid horizon results", "run_ts": _ts()}])
    else:
        best_52 = _df52.sort_values("roc_auc", ascending=False).iloc[0]
        primary = pd.DataFrame([{
            "stage": "D21",
            "model": f"Binary {best_52['model']} (W={int(best_52['horizon_weeks'])}w)",
            "family": "Binary ML Baseline",
            "c_index": best_52["c_index"],
            "roc_auc_at_52w": best_52["roc_auc"],
            "brier_at_52w": best_52["brier_score"],
            "f1_at_52w": best_52["f1_best"],
            "pct_users_excluded": best_52["pct_excluded_test"],
            "note": "Censored users excluded from training; single-horizon only; no IBS",
            "run_ts": _ts(),
        }])
    materialize(con, primary, "ev_d21_primary_metrics")
    log_end("STORE")

    # -----------------------------------------------------------------------
    log_block("SUMMARY", "D21 Results Summary")

    print("\n=== D21 Binary Baseline Results ===")
    print(results_df[["model", "horizon_weeks", "roc_auc", "c_index", "f1_best", "brier_score", "pct_excluded_test"]].to_string(index=False))

    print("\n=== Data Loss by Horizon (censored users excluded) ===")
    print(loss_df[["model", "horizon_weeks", "n_excluded_test", "pct_excluded_test"]].to_string(index=False))

    print("\n=== Primary comparison (best model @ W=52) ===")
    print(f"  Model:    {best_52['model']}")
    print(f"  ROC-AUC:  {best_52['roc_auc']:.4f}")
    print(f"  C-index:  {best_52['c_index']:.4f}  (vs D19 E5 Ensemble=0.8926, D04c TV-Cox=0.8349, D05 DeepSurv=0.7749)")
    print(f"  Brier:    {best_52['brier_score']:.4f}")
    print(f"  F1@{best_52['f1_threshold']:.2f}:  {best_52['f1_best']:.4f}")
    print(f"  Users excluded (censored before W=52): {best_52['pct_excluded_test']:.1f}% of test set")
    print(f"\n  KEY FINDING: Best binary C-index={best_52['c_index']:.4f} vs TV-Cox C-index=0.8349 (+{0.8349-best_52['c_index']:.4f} survival advantage)")
    print(f"  Binary classifier loses {best_52['pct_excluded_test']:.1f}% of users at W=52 (censored exclusion)")

    log_end("SUMMARY")
    print(f"\n[D21 COMPLETE] {_ts()}")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
