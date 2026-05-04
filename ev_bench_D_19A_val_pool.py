from __future__ import annotations

"""Stage D19A — Val-set metric pool for ensemble model selection.

What this script does
---------------------
1. Loads the val_pred parquet for each of the 20 pool models.
2. Merges predictions with val-set survival labels (ev_enrollment_static_val).
3. Computes 4 selection metrics **on the val set** per model:
       c_index      — Harrell concordance (concordance_index_censored, sksurv)
       ibs_proxy    — Mean evaluable binary Brier score across benchmark horizons
       td_auc_mean  — Mean binary AUC across benchmark horizons
       ace_mean     — Mean absolute calibration error across horizons
4. Builds the 20×20 pairwise Spearman correlation matrix of val lp scores.
5. Persists to DuckDB + parquet.

Note on IBS approximation
--------------------------
val_pred files contain one scalar risk score per user (higher = higher churn risk),
not a full survival function.  We therefore use the *evaluable binary Brier score*
at each benchmark horizon h as a proxy: at horizon h, only users whose outcome is
observed (event by h OR censored/survived past h) are included; the binary label
is I(event AND duration <= h).  The mean across horizons is stored as `ibs_proxy`.
This proxy is sufficient for consistent model ranking on a held-out partition.

DuckDB output tables
--------------------
  ev_d19_val_metrics       — (model_id, metric_id, metric_value)  long format
  ev_d19_val_metrics_wide  — (model_id, c_index, ibs_proxy, td_auc_mean, ace_mean)
  ev_d19_val_correlations  — (model_id_a, model_id_b, spearman_rho)

Parquet outputs
---------------
  outputs_ev/ensemble/d19a_val_metrics_wide.parquet
  outputs_ev/ensemble/d19a_val_correlations.parquet
  outputs_ev/ensemble/d19a_val_lp_wide.parquet   ← lp matrix (users × models)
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
    MODEL_POOL,
)

# ─────────────────────────────────────────────────────────────────────────────
STAGE_ID     = "D19A"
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


# ─────────────────────────────────────────────────────────────────────────────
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
def load_val_labels(ctx: PipelineContext) -> pd.DataFrame:
    log_block("2", "Load val-set survival labels")
    val_df = ctx.con.execute(
        f"SELECT UserID, {DURATION_COL}, {EVENT_COL} FROM ev_enrollment_static_val{_SPLIT}"
    ).df()
    val_df["UserID"] = val_df["UserID"].astype(str)
    log_progress("2", f"val users: {len(val_df):,}  events: {int(val_df[EVENT_COL].sum())}")
    log_end("2")
    return val_df


# ─────────────────────────────────────────────────────────────────────────────
def _compute_ace(pred_risk: np.ndarray, obs: np.ndarray, n_bins: int) -> float:
    """Mean absolute calibration error via equal-frequency binning."""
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


# ─────────────────────────────────────────────────────────────────────────────
def compute_pool_metrics(
    ctx: PipelineContext, val_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute val-set metrics and pairwise Spearman correlations.

    Returns
    -------
    metrics_long   : long-format metric table
    metrics_wide   : wide-format (one row per model)
    corr_df        : pairwise Spearman (model_id_a, model_id_b, spearman_rho)
    lp_wide        : wide LP matrix (UserID × model_id columns) for downstream use
    """
    log_block("3", "Compute val-set metrics")

    # ── Load all available val_pred into a wide matrix ────────────────────────
    _val_pred_suffix = _SPLIT if _SPLIT else ""
    available = [
        m for m in MODEL_POOL
        if (ctx.models_dir / f"{m['model_id']}_val_pred{_val_pred_suffix}.parquet").exists()
    ]
    log_progress("3", f"Available models with val_pred: {len(available)}/{len(MODEL_POOL)}")

    lp_wide = val_df[["UserID"]].copy()
    for m in available:
        pred = pd.read_parquet(ctx.models_dir / f"{m['model_id']}_val_pred{_val_pred_suffix}.parquet")
        pred["UserID"] = pred["UserID"].astype(str)
        lp_col = m["lp_col"]
        lp_wide = lp_wide.merge(
            pred[["UserID", lp_col]].rename(columns={lp_col: m["model_id"]}),
            on="UserID", how="left",
        )

    merged = val_df.merge(lp_wide, on="UserID", how="inner")
    log_progress("3", f"Val LP matrix: {len(merged):,} users × {len(available)} models")

    duration   = merged[DURATION_COL].to_numpy(dtype=float)
    event      = merged[EVENT_COL].to_numpy(dtype=int)
    event_bool = event.astype(bool)

    # ── Per-model metrics ─────────────────────────────────────────────────────
    metric_rows: list[dict] = []
    for m in available:
        mid = m["model_id"]
        lp  = merged[mid].to_numpy(dtype=float)

        # Mask out NaN predictions
        valid = np.isfinite(lp)
        if valid.sum() < 100:
            log_progress("3", f"  SKIP {mid}: only {valid.sum()} valid predictions")
            continue

        # C-index (Harrell concordance)
        try:
            ci, _, _, _, _ = concordance_index_censored(
                event_bool[valid], duration[valid], lp[valid]
            )
            ci = float(ci)
        except Exception:
            ci = float("nan")

        # Per-horizon: evaluable Brier, binary AUC, ACE
        brier_vals, auc_vals, ace_vals = [], [], []
        for h in ctx.benchmark_horizons:
            mask = valid & (((event == 1) & (duration <= h)) | (duration >= h))
            lp_h  = lp[mask]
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
            ace = _compute_ace(lp_h, obs_h, ctx.calibration_bins)
            if np.isfinite(ace):
                ace_vals.append(ace)

        ibs_proxy   = float(np.mean(brier_vals))  if brier_vals else float("nan")
        td_auc_mean = float(np.mean(auc_vals))    if auc_vals   else float("nan")
        ace_mean    = float(np.mean(ace_vals))    if ace_vals   else float("nan")

        for metric_id, val in [
            ("c_index",     ci),
            ("ibs_proxy",   ibs_proxy),
            ("td_auc_mean", td_auc_mean),
            ("ace_mean",    ace_mean),
        ]:
            metric_rows.append({"model_id": mid, "metric_id": metric_id, "metric_value": val})

        log_progress(
            "3",
            f"  {mid:8s}: c={ci:.4f}  ibs={ibs_proxy:.4f}  auc={td_auc_mean:.4f}  ace={ace_mean:.4f}",
        )

    metrics_long = pd.DataFrame(metric_rows)
    metrics_wide = (
        metrics_long
        .pivot(index="model_id", columns="metric_id", values="metric_value")
        .reset_index()
    )
    metrics_wide.columns.name = None

    # ── Pairwise Spearman correlations ────────────────────────────────────────
    log_progress("3", "Computing pairwise Spearman correlations (pairwise-complete)")
    model_cols = [m["model_id"] for m in available]
    lp_vals    = merged[model_cols]          # NaN allowed; corr() uses pairwise dropping
    corr_mat   = lp_vals.corr(method="spearman")

    corr_rows: list[dict] = []
    for i, mid_a in enumerate(model_cols):
        for j, mid_b in enumerate(model_cols):
            if i == j:
                continue
            rho = float(corr_mat.loc[mid_a, mid_b])
            corr_rows.append({"model_id_a": mid_a, "model_id_b": mid_b, "spearman_rho": rho})
    corr_df = pd.DataFrame(corr_rows)

    log_end("3")
    return metrics_long, metrics_wide, corr_df, lp_wide


# ─────────────────────────────────────────────────────────────────────────────
def persist(
    ctx: PipelineContext,
    metrics_long: pd.DataFrame,
    metrics_wide: pd.DataFrame,
    corr_df: pd.DataFrame,
    lp_wide: pd.DataFrame,
) -> None:
    log_block("4", "Persist to DuckDB + parquet")

    materialize_table(ctx.con, metrics_long, "ev_d19_val_metrics")
    materialize_table(ctx.con, metrics_wide, "ev_d19_val_metrics_wide")
    materialize_table(ctx.con, corr_df, "ev_d19_val_correlations")

    _sfx = _SPLIT.lstrip("_") if _SPLIT else ""
    _sfx_dot = f"_{_sfx}" if _sfx else ""
    p_metrics = ctx.ensemble_dir / f"d19a_val_metrics_wide{_sfx_dot}.parquet"
    p_corr    = ctx.ensemble_dir / f"d19a_val_correlations{_sfx_dot}.parquet"
    p_lp      = ctx.ensemble_dir / f"d19a_val_lp_wide{_sfx_dot}.parquet"
    metrics_wide.to_parquet(p_metrics, index=False)
    corr_df.to_parquet(p_corr, index=False)
    lp_wide.to_parquet(p_lp, index=False)
    print_artifact("d19a_val_metrics_wide", str(p_metrics))
    print_artifact("d19a_val_correlations", str(p_corr))
    print_artifact("d19a_val_lp_wide", str(p_lp))

    # Summary
    log_progress("4", f"Models with metrics: {metrics_wide['model_id'].nunique()}")
    best = metrics_wide.nlargest(5, "c_index")[["model_id", "c_index"]].to_string(index=False)
    log_progress("4", f"Top-5 by val c_index:\n{best}")

    save_json(
        {
            "stage": STAGE_ID, "script": SCRIPT_NAME, "run_timestamp": _ts(),
            "n_models": int(metrics_wide["model_id"].nunique()),
            "n_corr_pairs": len(corr_df),
            "metrics": ["c_index", "ibs_proxy", "td_auc_mean", "ace_mean"],
        },
        ctx.metadata_dir / "ev_d19a_config.json",
    )
    log_end("4")


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    log_exec(SCRIPT_NAME, "START")
    ctx = initialise_context()
    val_df = load_val_labels(ctx)
    metrics_long, metrics_wide, corr_df, lp_wide = compute_pool_metrics(ctx, val_df)
    persist(ctx, metrics_long, metrics_wide, corr_df, lp_wide)
    ctx.con.close()

    print(f"\n  Val pool metrics complete — {len(metrics_wide)} models × 4 metrics.", flush=True)
    print(f"  Next step: ev_bench_D_19B_selection.py  (apply selection methods)", flush=True)
    log_exec(SCRIPT_NAME, "END")


if __name__ == "__main__":
    main()
