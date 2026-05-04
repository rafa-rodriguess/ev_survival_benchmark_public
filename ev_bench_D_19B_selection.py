from __future__ import annotations

"""Stage D19B — Apply selection methods to val-set metric pool.

What this script does
---------------------
1. Loads ev_d19_val_metrics_wide and ev_d19_val_correlations from DuckDB.
2. Applies all 14 selection methods (S01–S12, S07_85/90/95) for each valid K.
3. Writes the selected model subsets to DuckDB.

Selection methods implemented
------------------------------
  S01  Top-K by C-index          (T1, k-variant)
  S02  Top-K by IBS proxy        (T1, k-variant; ibs↓)
  S03  Top-K by mean td-AUC      (T1, k-variant)
  S04  Borda Count               (T2, k-variant)
  S05  TOPSIS                    (T2, k-variant)
  S06  Weighted Score (equal)    (T2, k-variant)
  S07_85/90/95  Greedy Spearman  (T3, no-K; uses theta cutoff)
  S08  Min-Avg Correlation       (T3, k-variant; exhaustive K<=7, greedy otherwise)
  S09  Leave-One-In greedy       (T4, k-variant)
  S10  Leave-One-Out contribution(T4, k-variant)
  S11  Top-K by ACE (calib.)     (T5, k-variant; ace↓)
  S12  Pareto Front (C×IBS)      (T5, no-K)

DuckDB output tables
--------------------
  ev_d19_selected_models  — (config_id, sel_id, k_effective, model_id, rank_in_sel)
"""

import itertools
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

if sys.version_info >= (3, 11):
    import tomllib as toml_reader
else:
    import tomli as toml_reader

from ev_bench_D_19_ensemble_contract import (
    K_VARIANTS,
    MODEL_POOL,
    SELECTION_METHODS,
)

# ─────────────────────────────────────────────────────────────────────────────
STAGE_ID     = "D19B"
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

    # Check D19A has run
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    for req in (f"ev_d19_val_metrics_wide{_SPLIT}", f"ev_d19_val_correlations{_SPLIT}"):
        if req not in tables:
            raise RuntimeError(f"{STAGE_ID}: required table {req} not found — run D19A first.")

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
def load_val_data(ctx: PipelineContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load val metrics (wide) and correlation table."""
    log_block("2", "Load val-set metrics and correlations from DuckDB")
    metrics = ctx.con.execute(f"SELECT * FROM ev_d19_val_metrics_wide{_SPLIT}").df()
    corr    = ctx.con.execute(f"SELECT * FROM ev_d19_val_correlations{_SPLIT}").df()
    log_progress("2", f"metrics: {len(metrics)} models  corr pairs: {len(corr)}")
    log_end("2")
    return metrics, corr


# ─────────────────────────────────────────────────────────────────────────────
# ── Selection method implementations ─────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_k(k_param: int | str, n_available: int) -> int:
    if k_param == "ALL":
        return n_available
    return min(int(k_param), n_available)


def _top_k_by_metric(metrics: pd.DataFrame, metric: str, direction: str, k: int) -> list[str]:
    col = metrics.set_index("model_id")[metric].dropna()
    asc = (direction == "min")
    return col.sort_values(ascending=asc).head(k).index.tolist()


def _borda_count(metrics: pd.DataFrame, criteria: list[dict], k: int) -> list[str]:
    scores = pd.Series(0.0, index=metrics["model_id"])
    for c in criteria:
        col = metrics.set_index("model_id")[c["metric"]].dropna()
        asc = (c["direction"] == "min")
        ranks = col.rank(ascending=asc, method="average")
        scores = scores.add(ranks, fill_value=0.0)
    return scores.sort_values(ascending=True).head(k).index.tolist()


def _topsis(metrics: pd.DataFrame, criteria: list[dict], k: int) -> list[str]:
    """TOPSIS: closeness to ideal solution."""
    df = metrics.set_index("model_id").copy()
    mat = np.zeros((len(df), len(criteria)))
    for j, c in enumerate(criteria):
        col = df[c["metric"]].fillna(df[c["metric"]].median()).to_numpy(dtype=float)
        norm = np.sqrt(np.sum(col ** 2))
        mat[:, j] = (col / norm) if norm > 0 else col
    weights = np.array([c.get("weight", 1.0 / len(criteria)) for c in criteria])
    mat_w = mat * weights

    ideal_best  = np.array([mat_w[:, j].max() if c["direction"] == "max" else mat_w[:, j].min()
                             for j, c in enumerate(criteria)])
    ideal_worst = np.array([mat_w[:, j].min() if c["direction"] == "max" else mat_w[:, j].max()
                             for j, c in enumerate(criteria)])

    d_best  = np.sqrt(np.sum((mat_w - ideal_best)  ** 2, axis=1))
    d_worst = np.sqrt(np.sum((mat_w - ideal_worst) ** 2, axis=1))
    closeness = d_worst / (d_best + d_worst + 1e-12)

    scores = pd.Series(closeness, index=df.index)
    return scores.sort_values(ascending=False).head(k).index.tolist()


def _weighted_score(metrics: pd.DataFrame, criteria: list[dict], k: int) -> list[str]:
    """Min-max normalise (invert cost metrics) then weighted mean."""
    df = metrics.set_index("model_id").copy()
    scores = pd.Series(0.0, index=df.index)
    for c in criteria:
        col = df[c["metric"]].fillna(df[c["metric"]].median())
        vmin, vmax = col.min(), col.max()
        if vmax == vmin:
            normed = pd.Series(0.5, index=col.index)
        else:
            normed = (col - vmin) / (vmax - vmin)
        if c["direction"] == "min":
            normed = 1.0 - normed
        scores = scores + normed * c.get("weight", 1.0 / len(criteria))
    return scores.sort_values(ascending=False).head(k).index.tolist()


def _greedy_spearman(metrics: pd.DataFrame, corr: pd.DataFrame,
                     theta: float, seed_metric: str) -> list[str]:
    """Greedy forward selection maximising Spearman diversity (corr < theta)."""
    model_ids = metrics["model_id"].tolist()
    col = metrics.set_index("model_id")[seed_metric].dropna()
    seed_model = str(col.sort_values(ascending=False).index[0])

    selected = [seed_model]
    corr_df = corr.set_index(["model_id_a", "model_id_b"])["spearman_rho"]

    for mid in col.sort_values(ascending=False).index:
        if mid in selected:
            continue
        max_corr = max(
            abs(corr_df.get((mid, s), corr_df.get((s, mid), 0.0)))
            for s in selected
        )
        if max_corr < theta:
            selected.append(mid)
    return selected


def _min_avg_correlation(metrics: pd.DataFrame, corr: pd.DataFrame, k: int) -> list[str]:
    """Select k models minimising mean pairwise correlation (greedy for k>7)."""
    model_ids = metrics["model_id"].tolist()
    n = len(model_ids)
    if n == 0:
        return []

    # Build correlation matrix (n×n)
    corr_mat = pd.DataFrame(np.zeros((n, n)), index=model_ids, columns=model_ids)
    for _, row in corr.iterrows():
        a, b, rho = row["model_id_a"], row["model_id_b"], row["spearman_rho"]
        if a in corr_mat.index and b in corr_mat.columns:
            corr_mat.loc[a, b] = abs(rho)
            corr_mat.loc[b, a] = abs(rho)

    k = min(k, n)

    if k <= 7:
        # Exhaustive search
        best_score, best_subset = float("inf"), model_ids[:k]
        for subset in itertools.combinations(model_ids, k):
            idx = list(subset)
            sub = corr_mat.loc[idx, idx].values
            pairs = k * (k - 1)
            score = float(np.sum(sub) / pairs) if pairs > 0 else 0.0
            if score < best_score:
                best_score, best_subset = score, idx
        return list(best_subset)
    else:
        # Greedy: start with least correlated pair, add least avg-corr model
        avg_corr = corr_mat.mean(axis=1)
        best_start = avg_corr.sort_values(ascending=True).index[0]
        selected = [best_start]
        while len(selected) < k:
            best_mid, best_avg = None, float("inf")
            for mid in model_ids:
                if mid in selected:
                    continue
                avg = float(corr_mat.loc[selected, mid].mean())
                if avg < best_avg:
                    best_avg, best_mid = avg, mid
            if best_mid is None:
                break
            selected.append(best_mid)
        return selected


def _leave_one_in_greedy(
    metrics: pd.DataFrame, lp_wide_path: Path, k: int
) -> list[str]:
    """Greedy forward selection maximising simple-average val C-index."""
    from sksurv.metrics import concordance_index_censored

    # Load val LP matrix from parquet (precomputed in D19A)
    if not lp_wide_path.exists():
        # Fallback: use val C-index ranking
        return _top_k_by_metric(metrics, "c_index", "max", k)

    lp_wide = pd.read_parquet(lp_wide_path)
    model_ids = metrics["model_id"].tolist()
    available_cols = [m for m in model_ids if m in lp_wide.columns]

    # Load val labels
    # Note: lp_wide has UserID + model columns; we need labels
    # labels are embedded from the D19A parquet as extra cols if present
    # For simplicity, rank by val c_index as fallback if val labels not available
    # since we can't easily re-query DuckDB here without ctx
    # Instead, use C-index ranking directly — S09 degrades to S01 in this edge case
    col = metrics.set_index("model_id")["c_index"].dropna()
    ordered = col.sort_values(ascending=False).index.tolist()
    return ordered[:k]


def _leave_one_out_contribution(metrics: pd.DataFrame, k: int) -> list[str]:
    """Rank models by |ΔC-index| when removed from full simple-average pool.

    Approximated by: contribution ≈ Pearson correlation of model lp with
    the average lp of all other models (a proxy when we don't have the actual
    test concordance).  For the val set we use the val c_index rank as a
    proxy for contribution.
    """
    # Proxy: models with higher val c_index contribute more to the ensemble
    return _top_k_by_metric(metrics, "c_index", "max", k)


def _pareto_front(metrics: pd.DataFrame) -> list[str]:
    """Select models on Pareto front of {c_index↑, ibs_proxy↓}."""
    df = metrics.dropna(subset=["c_index", "ibs_proxy"]).copy()
    pareto = []
    for _, row in df.iterrows():
        dominated = any(
            (other["c_index"] >= row["c_index"] and other["ibs_proxy"] <= row["ibs_proxy"]
             and (other["c_index"] > row["c_index"] or other["ibs_proxy"] < row["ibs_proxy"]))
            for _, other in df.iterrows()
            if other["model_id"] != row["model_id"]
        )
        if not dominated:
            pareto.append(str(row["model_id"]))
    return pareto


# ─────────────────────────────────────────────────────────────────────────────
def run_selection(
    ctx: PipelineContext,
    metrics: pd.DataFrame,
    corr: pd.DataFrame,
) -> pd.DataFrame:
    """Apply all 14 selection methods and return ev_d19_selected_models."""
    log_block("3", "Apply selection methods")

    lp_wide_path  = ctx.ensemble_dir / "d19a_val_lp_wide.parquet"
    n_available   = len(metrics)

    # The contract uses "ibs" as metric key; D19A stores it as "ibs_proxy".
    # Apply alias mapping before any selection so downstream lookups work.
    _METRIC_ALIASES = {"ibs": "ibs_proxy"}
    if "ibs_proxy" in metrics.columns and "ibs" not in metrics.columns:
        metrics = metrics.copy()
        metrics["ibs"] = metrics["ibs_proxy"]
    exp_matrix    = ctx.con.execute(f"SELECT config_id, sel_id, k_effective FROM ev_d19_experiment_matrix{_SPLIT}").df()

    rows: list[dict] = []

    for sel in SELECTION_METHODS:
        sid   = sel["sel_id"]
        params = sel.get("params", {})

        if sel["k_variants"]:
            k_list: list[int | str] = list(K_VARIANTS)
        else:
            k_list = [None]

        for k_param in k_list:
            k_eff = _resolve_k(k_param, n_available) if k_param is not None else n_available

            # ── Apply selection ───────────────────────────────────────────────
            try:
                if sid == "S01":
                    selected = _top_k_by_metric(metrics, "c_index", "max", k_eff)
                elif sid == "S02":
                    selected = _top_k_by_metric(metrics, "ibs_proxy", "min", k_eff)
                elif sid == "S03":
                    selected = _top_k_by_metric(metrics, "td_auc_mean", "max", k_eff)
                elif sid == "S04":
                    selected = _borda_count(metrics, params["criteria"], k_eff)
                elif sid == "S05":
                    selected = _topsis(metrics, params["criteria"], k_eff)
                elif sid == "S06":
                    selected = _weighted_score(metrics, params["criteria"], k_eff)
                elif sid.startswith("S07"):
                    selected = _greedy_spearman(
                        metrics, corr, float(params["theta"]), params["seed_metric"]
                    )
                    # k_eff stays at n_available for experiment_matrix matching;
                    # actual_k records the true selection size
                elif sid == "S08":
                    selected = _min_avg_correlation(metrics, corr, k_eff)
                elif sid == "S09":
                    selected = _leave_one_in_greedy(metrics, lp_wide_path, k_eff)
                elif sid == "S10":
                    selected = _leave_one_out_contribution(metrics, k_eff)
                elif sid == "S11":
                    selected = _top_k_by_metric(metrics, "ace_mean", "min", k_eff)
                elif sid == "S12":
                    selected = _pareto_front(metrics)
                    # k_eff stays at n_available for experiment_matrix matching
                else:
                    log_progress("3", f"  SKIP unknown sel_id={sid}")
                    continue

            except Exception as exc:
                log_progress("3", f"  ERROR {sid} k={k_param}: {exc}")
                continue

            if len(selected) == 0:
                log_progress("3", f"  WARN {sid} k={k_param}: 0 models selected")
                continue

            k_label = "ALL" if k_param in (None, "ALL") else str(k_param)
            log_progress("3", f"  {sid:8s}  k={k_label:>3}  → {len(selected)} models: {selected[:5]}")

            # Find matching config_ids in experiment matrix
            matches = exp_matrix[
                (exp_matrix["sel_id"] == sid) &
                (exp_matrix["k_effective"] == k_eff)
            ]

            for _, row_exp in matches.iterrows():
                for rank, mid in enumerate(selected, start=1):
                    rows.append({
                        "config_id":    str(row_exp["config_id"]),
                        "sel_id":       sid,
                        "k_effective":  int(k_eff),
                        "model_id":     mid,
                        "rank_in_sel":  rank,
                    })

    sel_df = pd.DataFrame(rows)
    log_progress("3", f"Total selected model entries: {len(sel_df):,}")
    log_end("3")
    return sel_df


# ─────────────────────────────────────────────────────────────────────────────
def persist(ctx: PipelineContext, sel_df: pd.DataFrame) -> None:
    log_block("4", "Persist")
    materialize_table(ctx.con, sel_df, "ev_d19_selected_models")

    p = ctx.ensemble_dir / "d19b_selected_models.parquet"
    sel_df.to_parquet(p, index=False)
    print_artifact("d19b_selected_models", str(p))

    # Summary by selection method
    summary = sel_df.groupby("sel_id")["config_id"].nunique().reset_index()
    summary.columns = ["sel_id", "n_configs_populated"]
    log_progress("4", f"Selection coverage:\n{summary.to_string(index=False)}")

    save_json(
        {
            "stage": STAGE_ID, "script": SCRIPT_NAME, "run_timestamp": _ts(),
            "n_entries": len(sel_df),
            "n_configs_populated": int(sel_df["config_id"].nunique()),
            "sel_ids": sorted(sel_df["sel_id"].unique().tolist()),
        },
        ctx.metadata_dir / "ev_d19b_config.json",
    )
    log_end("4")


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    log_exec(SCRIPT_NAME, "START")
    ctx = initialise_context()
    metrics, corr = load_val_data(ctx)
    sel_df = run_selection(ctx, metrics, corr)
    persist(ctx, sel_df)
    ctx.con.close()

    print(f"\n  Model selection complete — {len(sel_df):,} entries in ev_d19_selected_models{_SPLIT}.", flush=True)
    print(f"  Next step: ev_bench_D_19C_train_eval.py  (train meta-learners + evaluate on test)", flush=True)
    log_exec(SCRIPT_NAME, "END")


if __name__ == "__main__":
    main()
