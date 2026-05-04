from __future__ import annotations

"""Stage D19D — Final leaderboard: ensemble configs vs base models.

What this script does
---------------------
1. Loads ev_d19_config_results (ensemble results from D19C).
2. Loads ev_d19_val_metrics_wide (val-set base model metrics from D19A).
3. Computes base model test-set Harrell C-index from their test_predictions tables
   so comparisons are methodologically consistent (all using concordance_index_censored).
4. Builds ev_d19_final_leaderboard merging:
     a. The best-performing ensemble per (sel_tier, ens_id) group.
     b. All 20 base models.
     c. Best-in-class per ensemble method.
     d. Overall best ensemble.
5. Writes the leaderboard to DuckDB and parquet / summary JSON.

DuckDB output tables
--------------------
  ev_d19_base_model_test_metrics  — (model_id, c_index, ibs_proxy, td_auc_mean, ace_mean)
  ev_d19_final_leaderboard        — full ranked leaderboard (type=base|ensemble)

Parquet outputs
---------------
  outputs_ev/ensemble/d19d_base_model_test_metrics.parquet
  outputs_ev/ensemble/d19d_final_leaderboard.parquet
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
STAGE_ID     = "D19D"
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
    for req in (f"ev_d19_config_results{_SPLIT}",):
        if req not in tables:
            raise RuntimeError(f"{STAGE_ID}: required table {req} not found — run D19C first.")

    bench = mc["benchmark"]
    seed      = int(bench["seed"])
    horizons  = [int(h) for h in bench["benchmark_horizons"]]
    cal_bins  = int(bench["calibration_bins"])
    cpu_cores = int(shared_cfg.get("runtime", {}).get("cpu_cores", 4))
    log_progress("1", f"DuckDB: {duckdb_path}  seed={seed}")
    log_end("1")
    return PipelineContext(
        PROJECT_ROOT, output_dir, metadata_dir, models_dir,
        duckdb_path, shared_cfg, mc, seed, cpu_cores, horizons, cal_bins,
        ensemble_dir, con,
    )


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


def _evaluate_base_model(
    pred_risk: np.ndarray,
    duration: np.ndarray,
    event: np.ndarray,
    horizons: list[int],
    cal_bins: int,
) -> dict[str, float]:
    """Compute Harrell C-index and proxy metrics for a base model test risk score."""
    event_bool = event.astype(bool)
    valid = np.isfinite(pred_risk)
    if valid.sum() < 50:
        return {"c_index": float("nan"), "ibs_proxy": float("nan"),
                "td_auc_mean": float("nan"), "ace_mean": float("nan")}

    try:
        ci, _, _, _, _ = concordance_index_censored(
            event_bool[valid], duration[valid], pred_risk[valid]
        )
        ci = float(ci)
    except Exception:
        ci = float("nan")

    brier_vals, auc_vals, ace_vals = [], [], []
    for h in horizons:
        mask = valid & (((event == 1) & (duration <= h)) | (duration >= h))
        lp_h  = pred_risk[mask]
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
        ace = _compute_ace(lp_h, obs_h.astype(float), cal_bins)
        if np.isfinite(ace):
            ace_vals.append(ace)

    return {
        "c_index":     ci,
        "ibs_proxy":   float(np.mean(brier_vals))  if brier_vals else float("nan"),
        "td_auc_mean": float(np.mean(auc_vals))    if auc_vals   else float("nan"),
        "ace_mean":    float(np.mean(ace_vals))    if ace_vals   else float("nan"),
    }


def compute_base_model_test_metrics(ctx: PipelineContext) -> pd.DataFrame:
    """Compute Harrell C-index + proxy metrics for all 20 base models on test."""
    log_block("2", "Compute base model test metrics (Harrell C-index consistent basis)")

    test_labels = ctx.con.execute(
        f"SELECT UserID, {DURATION_COL}, {EVENT_COL} FROM ev_enrollment_static_test{_SPLIT}"
    ).df()
    test_labels["UserID"] = test_labels["UserID"].astype(str)
    max_horizon = max(ctx.benchmark_horizons)

    rows = []
    for m in MODEL_POOL:
        mid   = m["model_id"]
        table = f"ev_{mid}_test_predictions{_SPLIT}"
        existing = {r[0] for r in ctx.con.execute("SHOW TABLES").fetchall()}
        if table not in existing:
            log_progress("2", f"  SKIP {mid}: no test_predictions table")
            rows.append({"model_id": mid, "c_index": float("nan"), "ibs_proxy": float("nan"),
                         "td_auc_mean": float("nan"), "ace_mean": float("nan")})
            continue

        cols = {
            r[0]
            for r in ctx.con.execute(
                f"SELECT column_name FROM information_schema.columns WHERE table_name='{table}'"
            ).fetchall()
        }

        # Extract test risk score (same logic as D19C)
        pred = None
        risk_col = f"pred_risk_{max_horizon}w"
        if risk_col in cols:
            pred = ctx.con.execute(f"SELECT UserID, {risk_col} AS pred_risk FROM {table}").df()
        else:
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
                pred = ctx.con.execute(
                    f"SELECT UserID, {horizon_cols[0]} AS pred_risk FROM {table}"
                ).df()
            elif "week" in cols and "pred_risk" in cols:
                max_w = ctx.con.execute(
                    f"SELECT MAX(week) FROM {table} WHERE week <= {max_horizon}"
                ).fetchone()[0]
                if max_w is None:
                    max_w = ctx.con.execute(f"SELECT MAX(week) FROM {table}").fetchone()[0]
                pred = ctx.con.execute(
                    f"SELECT UserID, pred_risk FROM {table} WHERE week = {max_w}"
                ).df()

        if pred is None:
            log_progress("2", f"  WARN {mid}: cannot extract risk score")
            rows.append({"model_id": mid, "c_index": float("nan"), "ibs_proxy": float("nan"),
                         "td_auc_mean": float("nan"), "ace_mean": float("nan")})
            continue

        pred["UserID"] = pred["UserID"].astype(str)
        merged = test_labels.merge(pred, on="UserID", how="inner").dropna(subset=["pred_risk"])
        if len(merged) < 50:
            rows.append({"model_id": mid, "c_index": float("nan"), "ibs_proxy": float("nan"),
                         "td_auc_mean": float("nan"), "ace_mean": float("nan")})
            continue

        m_out = _evaluate_base_model(
            merged["pred_risk"].to_numpy(dtype=float),
            merged[DURATION_COL].to_numpy(dtype=float),
            merged[EVENT_COL].to_numpy(dtype=int),
            ctx.benchmark_horizons,
            ctx.calibration_bins,
        )
        rows.append({"model_id": mid, **m_out})
        log_progress(
            "2",
            f"  {mid:20s}  c_index={m_out['c_index']:.4f}  ibs={m_out['ibs_proxy']:.4f}  "
            f"auc={m_out['td_auc_mean']:.4f}  ace={m_out['ace_mean']:.4f}"
        )

    df = pd.DataFrame(rows)
    log_end("2")
    return df


# ─────────────────────────────────────────────────────────────────────────────
def build_leaderboard(
    ctx: PipelineContext,
    base_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Merge ensemble and base model results into a single ranked leaderboard."""
    log_block("3", "Build final leaderboard")

    ensemble_results = ctx.con.execute(f"SELECT * FROM ev_d19_config_results{_SPLIT}").df()
    done = ensemble_results[ensemble_results["status"] == "done"].copy()

    # ── Base model rows ───────────────────────────────────────────────────────
    base_rows = []
    for _, row in base_metrics.iterrows():
        base_rows.append({
            "entry_id":    f"base_{row['model_id']}",
            "entry_type":  "base",
            "model_id":    row["model_id"],
            "sel_id":      None,
            "sel_tier":    None,
            "k_effective": None,
            "ens_id":      None,
            "config_id":   None,
            "c_index":     row["c_index"],
            "ibs_proxy":   row["ibs_proxy"],
            "td_auc_mean": row["td_auc_mean"],
            "ace_mean":    row["ace_mean"],
        })

    base_df = pd.DataFrame(base_rows)

    # ── Ensemble rows: best overall, best-per-tier, best-per-ens-method ─────
    ens_rows = []
    if len(done) > 0:
        # Add all ensemble configs as individual rows
        for _, row in done.iterrows():
            ens_rows.append({
                "entry_id":    f"ens_{row['config_id']}",
                "entry_type":  "ensemble",
                "model_id":    None,
                "sel_id":      row.get("sel_id"),
                "sel_tier":    row.get("sel_tier"),
                "k_effective": row.get("k_effective"),
                "ens_id":      row.get("ens_id"),
                "config_id":   row["config_id"],
                "c_index":     row["c_index"],
                "ibs_proxy":   row["ibs_proxy"],
                "td_auc_mean": row["td_auc_mean"],
                "ace_mean":    row["ace_mean"],
            })

    ens_df = pd.DataFrame(ens_rows) if ens_rows else pd.DataFrame()

    # Combine
    combined = pd.concat([base_df, ens_df], ignore_index=True)
    combined = combined.sort_values("c_index", ascending=False, na_position="last")
    combined.insert(0, "leaderboard_rank", range(1, len(combined) + 1))

    # Delta vs best base model
    best_base_ci = float(base_df["c_index"].dropna().max()) if len(base_df) > 0 else float("nan")
    combined["delta_vs_best_base"] = combined["c_index"] - best_base_ci

    log_progress("3", f"Leaderboard: {len(combined)} entries  ({len(base_df)} base + {len(ens_df)} ensemble)")
    if len(combined) > 0:
        top10 = combined.head(10)[[
            "leaderboard_rank", "entry_type", "model_id", "ens_id",
            "sel_id", "k_effective", "c_index", "ibs_proxy", "delta_vs_best_base"
        ]].to_string(index=False)
        log_progress("3", f"\nTop-10 leaderboard:\n{top10}")

    log_end("3")
    return combined


# ─────────────────────────────────────────────────────────────────────────────
def persist(
    ctx: PipelineContext,
    base_metrics: pd.DataFrame,
    leaderboard: pd.DataFrame,
) -> None:
    log_block("4", "Persist")

    materialize_table(ctx.con, base_metrics, "ev_d19_base_model_test_metrics")
    p_base = ctx.ensemble_dir / "d19d_base_model_test_metrics.parquet"
    base_metrics.to_parquet(p_base, index=False)
    print_artifact("d19d_base_model_test_metrics", str(p_base))

    materialize_table(ctx.con, leaderboard, "ev_d19_final_leaderboard")
    p_lb = ctx.ensemble_dir / "d19d_final_leaderboard.parquet"
    leaderboard.to_parquet(p_lb, index=False)
    print_artifact("d19d_final_leaderboard", str(p_lb))

    # Best ensemble vs best base summary
    best_base = leaderboard[leaderboard["entry_type"] == "base"]
    best_ens  = leaderboard[leaderboard["entry_type"] == "ensemble"]

    summary_payload: dict[str, Any] = {
        "stage": STAGE_ID,
        "script": SCRIPT_NAME,
        "run_timestamp": _ts(),
        "n_base_models": len(base_metrics),
        "n_ensemble_configs": len(best_ens),
        "best_base_model": {
            "model_id": str(best_base.iloc[0]["model_id"]) if len(best_base) > 0 else None,
            "c_index": float(best_base.iloc[0]["c_index"]) if len(best_base) > 0 else None,
        },
        "best_ensemble": {},
    }
    if len(best_ens) > 0 and len(best_ens.dropna(subset=["c_index"])) > 0:
        be = best_ens.dropna(subset=["c_index"]).iloc[0]
        summary_payload["best_ensemble"] = {
            "config_id": str(be["config_id"]),
            "sel_id": str(be["sel_id"]) if be["sel_id"] is not None else None,
            "k_effective": int(be["k_effective"]) if be["k_effective"] is not None else None,
            "ens_id": str(be["ens_id"]) if be["ens_id"] is not None else None,
            "c_index": float(be["c_index"]),
            "delta_vs_best_base": float(be["delta_vs_best_base"]),
        }

    save_json(summary_payload, ctx.metadata_dir / "ev_d19d_config.json")

    # Human-readable summary
    print("\n  ════════════════════════════════════════════", flush=True)
    print("  ENSEMBLE BENCHMARK FINAL SUMMARY", flush=True)
    print("  ════════════════════════════════════════════", flush=True)
    if summary_payload["best_base_model"]["model_id"] is not None:
        print(
            f"  Best base model:   {summary_payload['best_base_model']['model_id']}"
            f"  C-index={summary_payload['best_base_model']['c_index']:.4f}",
            flush=True
        )
    if summary_payload["best_ensemble"]:
        be = summary_payload["best_ensemble"]
        print(
            f"  Best ensemble:     config={be['config_id']}  "
            f"sel={be['sel_id']} k={be['k_effective']} ens={be['ens_id']}"
            f"  C-index={be['c_index']:.4f}  Δ={be['delta_vs_best_base']:+.4f}",
            flush=True
        )
    print("  ════════════════════════════════════════════\n", flush=True)

    log_end("4")


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    log_exec(SCRIPT_NAME, "START")
    ctx = initialise_context()

    base_metrics = compute_base_model_test_metrics(ctx)
    leaderboard  = build_leaderboard(ctx, base_metrics)
    persist(ctx, base_metrics, leaderboard)
    ctx.con.close()

    best = leaderboard.dropna(subset=["c_index"])
    if len(best) > 0:
        top = best.iloc[0]
        print(
            f"  D19D complete. Leaderboard rank-1: {top.get('entry_type', '?')}"
            f" — C-index={top['c_index']:.4f}",
            flush=True
        )
    log_exec(SCRIPT_NAME, "END")


if __name__ == "__main__":
    main()
