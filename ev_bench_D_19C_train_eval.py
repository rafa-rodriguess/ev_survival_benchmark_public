from __future__ import annotations

"""Stage D19C — Train meta-learners and evaluate all 324 ensemble configs on test.

What this script does
---------------------
1. Pre-loads test-set LP scores for all 20 pool models.
2. Pre-loads val-set LP scores (from D19A parquet) for meta-learner fitting.
3. For each of the 324 experiment configs:
       a. Retrieves the selected model subset (from ev_d19_selected_models).
       b. Builds the ensemble prediction score:
            E1  Simple Average              (mean of test lp columns)
            E2  C-index Weighted Average    (softmax-weighted by val c_index)
            E3  Rank-Weighted Average       (weights ∝ 1 / val_c_index_rank)
            E4  Ridge-Cox (l1_ratio=1e-4)  (CoxnetSurvivalAnalysis, fit on val)
            E5  ElasticNet-Cox (l1_ratio=0.5)(CoxnetSurvivalAnalysis, fit on val)
            E6  Bayesian Model Averaging    (Boltzmann T=0.1, weights ∝ exp(ci/T))
       c. Evaluates on test set:
            c_index      — concordance_index_censored (Harrell, sksurv)
            ibs_proxy    — mean evaluable binary Brier across horizons
            td_auc_mean  — mean binary AUC across horizons
            ace_mean     — mean ACE across horizons
4. Stores results in DuckDB + parquet.

Test LP extraction
------------------
Each base model's test_predictions table is inspected.  If it has `pred_risk_52w`
(enrollment-level models), that column is used.  If it has a `week` column
(panel-level models), the prediction at the highest available week ≤ 52 is used.

DuckDB output tables
--------------------
  ev_d19_config_results   — (config_id, c_index, ibs_proxy, td_auc_mean, ace_mean, status)
  ev_d19_experiment_matrix — updated with test metrics (status = 'done'/'failed')

Parquet outputs
---------------
  outputs_ev/ensemble/d19c_config_results.parquet
"""

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from ev_exec_log import log_exec
from sklearn.metrics import roc_auc_score
from sksurv.metrics import concordance_index_censored

if sys.version_info >= (3, 11):
    import tomllib as toml_reader
else:
    import tomli as toml_reader

from ev_bench_D_19_ensemble_contract import (
    DURATION_COL,
    EVENT_COL,
    ENSEMBLE_METHODS,
    MODEL_POOL,
)

# E6 Boltzmann temperature — extracted from contract params
_BMA_TEMPERATURE = next(
    (e["params"].get("temperature", 0.1) for e in ENSEMBLE_METHODS if e["ens_id"] == "E6"),
    0.1,
)

# ─────────────────────────────────────────────────────────────────────────────
STAGE_ID     = "D19C"
SCRIPT_NAME  = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"
CONTRACT_FILE      = "benchmark_modeling_contract_ev.toml"

import os as _os
_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")


# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class PipelineContext:
    project_root: Path; output_dir: Path; metadata_dir: Path; models_dir: Path
    duckdb_path: Path; shared_config: dict[str, Any]; modeling_contract: dict[str, Any]
    seed: int; cpu_cores: int; benchmark_horizons: list[int]; calibration_bins: int
    ensemble_dir: Path
    con: duckdb.DuckDBPyConnection


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def log_block(b: str, t: str) -> None:
    print(f"\n[START] {STAGE_ID}.{b} — {_ts()}\n# {'='*62}\n# {b} — {t}\n# {'='*62}", flush=True)

def log_end(b: str) -> None:
    print(f"[END]   {STAGE_ID}.{b} — {_ts()}", flush=True)

def log_progress(b: str, msg: str) -> None:
    print(f"  [{b}] {msg}", flush=True)

def print_artifact(label: str, location: str) -> None:
    print(f"  ARTIFACT | {label:45s} | {location}", flush=True)

def materialize_table(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, table_name: str) -> None:
    table_name = f"{table_name}{_SPLIT}"
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.register("_tmp_df", df)
    con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM _tmp_df")
    con.unregister("_tmp_df")
    n = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    print(f"    → {table_name}: {n:,} rows", flush=True)

def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
def initialise_context() -> PipelineContext:
    log_block("1", "Bootstrap")
    with open(PROJECT_ROOT / SHARED_CONFIG_FILE, "rb") as f:
        shared_cfg = toml_reader.load(f)
    with open(PROJECT_ROOT / CONTRACT_FILE, "rb") as f:
        mc = toml_reader.load(f)
    paths = shared_cfg["paths"]
    output_dir   = PROJECT_ROOT / paths["output_dir"]
    metadata_dir = output_dir / paths["metadata_subdir"]
    models_dir   = output_dir / paths.get("models_subdir", "models")
    ensemble_dir = output_dir / "ensemble"
    duckdb_path  = output_dir / paths["duckdb_filename"]
    models_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    ensemble_dir.mkdir(parents=True, exist_ok=True)
    if not duckdb_path.exists():
        raise FileNotFoundError(f"{STAGE_ID}: DuckDB not found at {duckdb_path}")
    con = duckdb.connect(str(duckdb_path))

    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    for req in (f"ev_d19_selected_models{_SPLIT}", f"ev_d19_val_metrics_wide{_SPLIT}", f"ev_d19_experiment_matrix{_SPLIT}"):
        if req not in tables:
            raise RuntimeError(f"{STAGE_ID}: required table {req} not found — run D19A+B first.")

    bench = mc["benchmark"]
    seed      = int(bench["seed"])
    horizons  = [int(h) for h in bench["benchmark_horizons"]]
    cal_bins  = int(bench["calibration_bins"])
    cpu_cores = int(shared_cfg.get("runtime", {}).get("cpu_cores", 4))
    log_progress("1", f"DuckDB: {duckdb_path}  seed={seed}  horizons={horizons}")
    log_end("1")
    return PipelineContext(
        PROJECT_ROOT, output_dir, metadata_dir, models_dir,
        duckdb_path, shared_cfg, mc, seed, cpu_cores, horizons, cal_bins,
        ensemble_dir, con,
    )


# ─────────────────────────────────────────────────────────────────────────────
def _get_test_lp_for_model(
    con: duckdb.DuckDBPyConnection, model_id: str, lp_col: str, max_horizon: int
) -> pd.DataFrame | None:
    """Extract a single test-set risk score for the given model.

    Returns DataFrame(UserID: str, <lp_col>: float) or None on failure.
    """
    table = f"ev_{model_id}_test_predictions{_SPLIT}"
    existing = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if table not in existing:
        return None

    cols = {
        r[0]
        for r in con.execute(
            f"SELECT column_name FROM information_schema.columns WHERE table_name='{table}'"
        ).fetchall()
    }

    # Enrollment-level models: have pred_risk_Xw columns
    risk_col_52 = f"pred_risk_{max_horizon}w"
    if risk_col_52 in cols:
        df = con.execute(f"SELECT UserID, {risk_col_52} AS {lp_col} FROM {table}").df()
        df["UserID"] = df["UserID"].astype(str)
        return df

    # Fine-Gray / competing-risks models: have pred_risk_overall_Xw columns
    risk_col_overall = f"pred_risk_overall_{max_horizon}w"
    if risk_col_overall in cols:
        df = con.execute(f"SELECT UserID, {risk_col_overall} AS {lp_col} FROM {table}").df()
        df["UserID"] = df["UserID"].astype(str)
        return df

    # Try any pred_risk_Xw at largest available horizon (X must be pure integer)
    def _horizon_int(col: str) -> int | None:
        try:
            return int(col.replace("pred_risk_", "").replace("w", ""))
        except ValueError:
            return None

    horizon_cols = sorted(
        [c for c in cols if c.startswith("pred_risk_") and c.endswith("w") and _horizon_int(c) is not None],
        key=lambda c: _horizon_int(c),
        reverse=True,
    )
    if horizon_cols:
        best = horizon_cols[0]
        df = con.execute(f"SELECT UserID, {best} AS {lp_col} FROM {table}").df()
        df["UserID"] = df["UserID"].astype(str)
        return df

    # Panel-level models: have (UserID, week, pred_risk)
    if "week" in cols and "pred_risk" in cols:
        max_w = con.execute(
            f"SELECT MAX(week) FROM {table} WHERE week <= {max_horizon}"
        ).fetchone()[0]
        if max_w is None:
            max_w = con.execute(f"SELECT MAX(week) FROM {table}").fetchone()[0]
        df = con.execute(
            f"SELECT UserID, pred_risk AS {lp_col} FROM {table} WHERE week = {max_w}"
        ).df()
        df["UserID"] = df["UserID"].astype(str)
        return df

    return None


# ─────────────────────────────────────────────────────────────────────────────
def load_test_lp_matrix(ctx: PipelineContext) -> pd.DataFrame:
    """Build wide test-LP matrix: one row per test user, one column per model."""
    log_block("2", "Load test-set LP matrix (20 models)")
    max_horizon = max(ctx.benchmark_horizons)

    # Start from test user list
    test_df = ctx.con.execute(
        f"SELECT UserID FROM ev_enrollment_static_test{_SPLIT}"
    ).df()
    test_df["UserID"] = test_df["UserID"].astype(str)
    lp_wide = test_df[["UserID"]].copy()

    for m in MODEL_POOL:
        mid    = m["model_id"]
        lp_col = m["lp_col"]
        pred   = _get_test_lp_for_model(ctx.con, mid, lp_col, max_horizon)
        if pred is None:
            log_progress("2", f"  WARN: could not extract test LP for {mid}")
            lp_wide[mid] = float("nan")
        else:
            pred["UserID"] = pred["UserID"].astype(str)
            lp_wide = lp_wide.merge(
                pred[["UserID", lp_col]].rename(columns={lp_col: mid}),
                on="UserID", how="left",
            )

    log_progress("2", f"Test LP matrix: {len(lp_wide):,} users × {len(MODEL_POOL)} models")
    log_end("2")
    return lp_wide


def load_val_lp_matrix(ctx: PipelineContext) -> pd.DataFrame:
    """Load val-set LP matrix from D19A parquet."""
    _sfx = _SPLIT.lstrip("_") if _SPLIT else ""
    _sfx_dot = f"_{_sfx}" if _sfx else ""
    p = ctx.ensemble_dir / f"d19a_val_lp_wide{_sfx_dot}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{STAGE_ID}: {p} not found — run D19A first.")
    lp_wide = pd.read_parquet(p)
    lp_wide["UserID"] = lp_wide["UserID"].astype(str)
    return lp_wide


def load_labels(ctx: PipelineContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load test and val survival labels."""
    test_labels = ctx.con.execute(
        f"SELECT UserID, {DURATION_COL}, {EVENT_COL} FROM ev_enrollment_static_test{_SPLIT}"
    ).df()
    test_labels["UserID"] = test_labels["UserID"].astype(str)

    val_labels = ctx.con.execute(
        f"SELECT UserID, {DURATION_COL}, {EVENT_COL} FROM ev_enrollment_static_val{_SPLIT}"
    ).df()
    val_labels["UserID"] = val_labels["UserID"].astype(str)
    return test_labels, val_labels


# ─────────────────────────────────────────────────────────────────────────────
def _compute_ace(pred_risk: np.ndarray, obs: np.ndarray, n_bins: int) -> float:
    if len(pred_risk) < n_bins * 2:
        return float("nan")
    order = np.argsort(pred_risk)
    bins  = np.array_split(order, n_bins)
    abs_errs = []
    for b in bins:
        if len(b) == 0:
            continue
        abs_errs.append(abs(float(np.mean(pred_risk[b])) - float(np.mean(obs[b]))))
    return float(np.mean(abs_errs)) if abs_errs else float("nan")


def _evaluate_score(
    combined_score: np.ndarray,
    duration: np.ndarray,
    event: np.ndarray,
    horizons: list[int],
    cal_bins: int,
) -> dict[str, float]:
    """Compute ensemble evaluation metrics from a single combined risk score."""
    event_bool = event.astype(bool)
    valid = np.isfinite(combined_score)
    if valid.sum() < 50:
        return {"c_index": float("nan"), "ibs_proxy": float("nan"),
                "td_auc_mean": float("nan"), "ace_mean": float("nan")}

    try:
        ci, _, _, _, _ = concordance_index_censored(
            event_bool[valid], duration[valid], combined_score[valid]
        )
        ci = float(ci)
    except Exception:
        ci = float("nan")

    brier_vals, auc_vals, ace_vals = [], [], []
    for h in horizons:
        mask = valid & (((event == 1) & (duration <= h)) | (duration >= h))
        lp_h  = combined_score[mask]
        ev_h  = event[mask]
        dur_h = duration[mask]
        obs_h = ((ev_h == 1) & (dur_h <= h)).astype(int)
        if len(lp_h) < 20 or obs_h.sum() == 0 or obs_h.sum() == len(obs_h):
            continue
        brier_vals.append(float(np.mean((obs_h - lp_h) ** 2)))
        try:
            auc_vals.append(float(roc_auc_score(obs_h, lp_h)))
        except Exception:
            pass
        ace = _compute_ace(lp_h, obs_h, cal_bins)
        if np.isfinite(ace):
            ace_vals.append(ace)

    return {
        "c_index":     ci,
        "ibs_proxy":   float(np.mean(brier_vals))  if brier_vals else float("nan"),
        "td_auc_mean": float(np.mean(auc_vals))    if auc_vals   else float("nan"),
        "ace_mean":    float(np.mean(ace_vals))    if ace_vals   else float("nan"),
    }


# ─────────────────────────────────────────────────────────────────────────────
def _build_ensemble_score(
    ens_id: str,
    ens_params: dict,
    selected_model_ids: list[str],
    val_metrics: pd.DataFrame,
    test_lp_wide: pd.DataFrame,
    val_lp_wide: pd.DataFrame,
    val_labels: pd.DataFrame,
    seed: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build combined risk score on the test set.

    Returns (test_user_order, combined_score) where test_user_order is the
    index of users in the returned score (matching test_lp_wide row order).
    Returns None if the ensemble cannot be built.
    """
    # Subset test and val LP matrices to selected models (only those available)
    sel_avail = [m for m in selected_model_ids if m in test_lp_wide.columns]
    if len(sel_avail) == 0:
        return None

    test_mat = test_lp_wide[sel_avail].to_numpy(dtype=float)
    # Rows with at least one valid prediction
    row_valid = np.isfinite(test_mat).any(axis=1)

    # Val metrics for selected models
    vm = val_metrics.set_index("model_id")

    if ens_id in ("E1", "E2", "E3", "E6"):
        # ── Untrained ensembles ────────────────────────────────────────────
        # Replace NaN per model with that model's mean (mild imputation for robustness)
        col_means = np.nanmean(test_mat, axis=0)
        mat = np.where(np.isfinite(test_mat), test_mat, col_means[np.newaxis, :])

        if ens_id == "E1":
            score = mat.mean(axis=1)

        elif ens_id == "E2":
            c_idx = np.array([float(vm.loc[m, "c_index"]) if m in vm.index else 0.5
                              for m in sel_avail])
            c_idx = np.clip(c_idx, 0.0, 1.0)
            c_idx = np.exp(c_idx)
            w = c_idx / c_idx.sum()
            score = mat @ w

        elif ens_id == "E3":
            c_idx = np.array([float(vm.loc[m, "c_index"]) if m in vm.index else 0.5
                              for m in sel_avail])
            ranks = (len(sel_avail) + 1) - pd.Series(c_idx).rank(method="average").to_numpy()
            w = (1.0 / (ranks + 1e-12))
            w /= w.sum()
            score = mat @ w

        elif ens_id == "E6":
            c_idx = np.array([float(vm.loc[m, "c_index"]) if m in vm.index else 0.5
                              for m in sel_avail])
            c_idx = np.clip(c_idx, 0.0, 1.0)
            w = np.exp(c_idx / _BMA_TEMPERATURE)
            w /= w.sum()
            score = mat @ w

        return (np.arange(len(test_lp_wide)), score)

    elif ens_id in ("E4", "E5"):
        # ── Trained Cox meta-learner ───────────────────────────────────────
        from sksurv.linear_model import CoxnetSurvivalAnalysis
        from sksurv.util import Surv

        val_avail = [m for m in sel_avail if m in val_lp_wide.columns]
        if len(val_avail) == 0:
            return None

        # Merge val LP with val labels
        val_merged = val_labels.merge(val_lp_wide[["UserID"] + val_avail], on="UserID", how="inner")
        val_merged = val_merged.dropna(subset=val_avail)
        if len(val_merged) < 20:
            return None

        X_val = val_merged[val_avail].to_numpy(dtype=float)
        y_val = Surv.from_arrays(
            event=val_merged[EVENT_COL].astype(bool).to_numpy(),
            time=val_merged[DURATION_COL].astype(float).to_numpy(),
        )

        # sksurv requires l1_ratio in (0.0, 1.0] — clamp 0.0 to 1e-4 (quasi-Ridge)
        l1_ratio = max(float(ens_params.get("l1_ratio", 1e-4)), 1e-4)
        n_alphas  = int(ens_params.get("n_alphas", 20))
        cv_folds  = int(ens_params.get("cv_folds", 3))

        try:
            # Standardise features (lp scores may differ in scale)
            from sklearn.preprocessing import StandardScaler
            scaler  = StandardScaler()
            X_val_s = scaler.fit_transform(X_val)

            meta = CoxnetSurvivalAnalysis(
                l1_ratio=l1_ratio,
                n_alphas=n_alphas,
                fit_baseline_model=True,
            )
            meta.fit(X_val_s, y_val)

            # Test set
            test_mat_sel = test_lp_wide[val_avail].to_numpy(dtype=float)
            col_means_v  = np.nanmean(test_mat_sel, axis=0)
            test_mat_sel = np.where(np.isfinite(test_mat_sel), test_mat_sel, col_means_v)
            X_test_s = scaler.transform(test_mat_sel)
            score    = meta.predict(X_test_s).astype(float)

        except Exception:
            return None

        return (np.arange(len(test_lp_wide)), score)

    return None


# ─────────────────────────────────────────────────────────────────────────────
def evaluate_all_configs(
    ctx: PipelineContext,
    test_lp_wide: pd.DataFrame,
    val_lp_wide: pd.DataFrame,
    test_labels: pd.DataFrame,
    val_labels: pd.DataFrame,
) -> pd.DataFrame:
    log_block("3", "Evaluate all 324 ensemble configs on test set")

    exp_matrix  = ctx.con.execute(f"SELECT * FROM ev_d19_experiment_matrix{_SPLIT}").df()
    sel_models  = ctx.con.execute(f"SELECT * FROM ev_d19_selected_models{_SPLIT}").df()
    val_metrics = ctx.con.execute(f"SELECT * FROM ev_d19_val_metrics_wide{_SPLIT}").df()
    ens_catalog = ctx.con.execute(f"SELECT * FROM ev_d19_ensemble_catalog{_SPLIT}").df()

    # Merge test labels with test_lp_wide to align arrays
    test_merged = test_labels.merge(test_lp_wide, on="UserID", how="inner")
    duration = test_merged[DURATION_COL].to_numpy(dtype=float)
    event    = test_merged[EVENT_COL].to_numpy(dtype=int)

    # Re-index test_lp_wide to match test_merged row order
    test_lp_aligned = test_merged[
        [m["model_id"] for m in MODEL_POOL if m["model_id"] in test_lp_wide.columns]
    ]

    result_rows: list[dict] = []
    n_done, n_fail = 0, 0

    ens_params_map = {
        row["ens_id"]: json.loads(row["params_json"])
        for _, row in ens_catalog.iterrows()
        if "params_json" in ens_catalog.columns
    }
    if not ens_params_map:
        ens_params_map = {row["ens_id"]: {} for _, row in ens_catalog.iterrows()}

    n_total = len(exp_matrix)
    log_progress("3", f"Processing {n_total} configs ...")

    for i, (_, cfg) in enumerate(exp_matrix.iterrows()):
        config_id = cfg["config_id"]
        sel_id    = cfg["sel_id"]
        k_eff     = int(cfg["k_effective"])
        ens_id    = cfg["ens_id"]
        ens_p     = ens_params_map.get(ens_id, {})

        if i % 50 == 0:
            log_progress("3", f"  [{i}/{n_total}]  config_id={config_id}  done={n_done}  fail={n_fail}")

        # Get selected model IDs for this config
        subset = sel_models[sel_models["config_id"] == config_id]
        if len(subset) == 0:
            result_rows.append({**cfg.to_dict(), "c_index": float("nan"),
                                 "ibs_proxy": float("nan"), "td_auc_mean": float("nan"),
                                 "ace_mean": float("nan"), "status": "no_selection"})
            n_fail += 1
            continue

        selected_ids = subset.sort_values("rank_in_sel")["model_id"].tolist()

        result = _build_ensemble_score(
            ens_id=ens_id,
            ens_params=ens_p,
            selected_model_ids=selected_ids,
            val_metrics=val_metrics,
            test_lp_wide=test_lp_aligned,
            val_lp_wide=val_lp_wide,
            val_labels=val_labels,
            seed=ctx.seed,
        )

        if result is None:
            result_rows.append({**cfg.to_dict(), "c_index": float("nan"),
                                 "ibs_proxy": float("nan"), "td_auc_mean": float("nan"),
                                 "ace_mean": float("nan"), "status": "build_failed"})
            n_fail += 1
            continue

        _, combined_score = result
        metrics_out = _evaluate_score(
            combined_score, duration, event, ctx.benchmark_horizons, ctx.calibration_bins
        )
        result_rows.append({
            **cfg.to_dict(),
            **metrics_out,
            "status": "done",
        })
        n_done += 1

    log_progress("3", f"  Complete: done={n_done}  fail={n_fail}  total={n_total}")
    log_end("3")
    return pd.DataFrame(result_rows)


# ─────────────────────────────────────────────────────────────────────────────
def persist(ctx: PipelineContext, results_df: pd.DataFrame) -> None:
    log_block("4", "Persist")

    # Keep only the essential columns for config_results
    result_cols = ["config_id", "sel_id", "sel_tier", "k_effective",
                   "ens_id", "trained", "c_index", "ibs_proxy", "td_auc_mean", "ace_mean", "status"]
    result_cols = [c for c in result_cols if c in results_df.columns]
    results_out = results_df[result_cols].copy()

    materialize_table(ctx.con, results_out, "ev_d19_config_results")

    p = ctx.ensemble_dir / "d19c_config_results.parquet"
    results_out.to_parquet(p, index=False)
    print_artifact("d19c_config_results", str(p))

    # Summary
    done = results_out[results_out["status"] == "done"]
    if len(done) > 0:
        best = done.nlargest(5, "c_index")[
            ["config_id", "sel_id", "k_effective", "ens_id", "c_index", "ibs_proxy"]
        ].to_string(index=False)
        log_progress("4", f"Top-5 ensembles by test c_index:\n{best}")

    save_json(
        {
            "stage": STAGE_ID, "script": SCRIPT_NAME, "run_timestamp": _ts(),
            "n_configs_done": int((results_out["status"] == "done").sum()),
            "n_configs_fail": int((results_out["status"] != "done").sum()),
            "best_c_index": float(done["c_index"].max()) if len(done) > 0 else None,
        },
        ctx.metadata_dir / "ev_d19c_config.json",
    )
    log_end("4")


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    log_exec(SCRIPT_NAME, "START")
    ctx = initialise_context()

    test_lp_wide = load_test_lp_matrix(ctx)
    val_lp_wide  = load_val_lp_matrix(ctx)
    test_labels, val_labels = load_labels(ctx)

    results_df = evaluate_all_configs(
        ctx, test_lp_wide, val_lp_wide, test_labels, val_labels
    )
    persist(ctx, results_df)
    ctx.con.close()

    done = int((results_df["status"] == "done").sum())
    print(f"\n  Ensemble evaluation complete — {done}/{len(results_df)} configs evaluated.", flush=True)
    print(f"  Next step: ev_bench_D_19D_leaderboard.py  (final leaderboard)", flush=True)
    log_exec(SCRIPT_NAME, "END")


if __name__ == "__main__":
    main()
