from __future__ import annotations

"""Stage D19E — Ensemble benchmark summary for paper (G04 source of truth).

Reads materialized outputs from D19A–D19D and produces paper-ready artifacts:

  E1  Selection catalog      (14 methods × tier × k_variants × n_configs)
  E2  Ensemble method catalog (6 methods × trained flag × params summary)
  E3  Best per ensemble method (6 rows — one winner per E1–E6)
  E4  Best per selection tier  (5 rows — one winner per T1–T5)
  E5  Top-20 ensembles table  (with actual member list, Δ vs best base)
  E6  Scalar summary JSON     (counts, winner, gaps, distribution statistics)

DuckDB output tables
--------------------
  ev_d19e_selection_catalog   — 14 rows
  ev_d19e_ensemble_catalog    —  6 rows
  ev_d19e_top_ensembles       — 20 rows
  ev_d19e_best_per_method     —  6 rows
  ev_d19e_best_per_tier       —  5 rows

CSV / JSON outputs (outputs_ev/ensemble/)
-----------------------------------------
  d19e_selection_catalog.csv
  d19e_ensemble_catalog.csv
  d19e_top20_ensembles.csv
  d19e_best_per_method.csv
  d19e_best_per_tier.csv
  d19e_config_summary.json

G04 consumer
------------
  Artifacts are consumed by ev_bench_G_04_paper_source.py builders:
    build_table_d3_selection_methods
    build_table_d4_ensemble_methods
    build_table_d5_top_ensembles
    build_table_d6_best_per_method
    build_ensemble_experiment_summary
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from ev_exec_log import log_exec

if sys.version_info >= (3, 11):
    import tomllib as toml_reader
else:
    import tomli as toml_reader

from ev_bench_D_19_ensemble_contract import (
    ENSEMBLE_METHODS,
    SELECTION_METHODS,
)

# ─────────────────────────────────────────────────────────────────────────────
STAGE_ID    = "D19E"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"

import os as _os
_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")

_TIER_NAMES = {
    1: "Single-metric baselines",
    2: "Multi-criteria aggregation",
    3: "Diversity-based",
    4: "Marginal contribution",
    5: "Calibration & Pareto",
}


# ─────────────────────────────────────────────────────────────────────────────
def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _log(section: str, msg: str) -> None:
    print(f"  [{section}] {msg}", flush=True)


def _log_block(section: str, title: str) -> None:
    print(f"\n[START] {STAGE_ID}.{section} — {_ts()}", flush=True)
    print(f"# {'='*62}", flush=True)
    print(f"# {section} — {title}", flush=True)
    print(f"# {'='*62}", flush=True)


def _log_end(section: str) -> None:
    print(f"[END]   {STAGE_ID}.{section} — {_ts()}", flush=True)


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  ARTIFACT | {path.name:50s} | {path}", flush=True)


def _write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"  ARTIFACT | {path.name:50s} | {path}", flush=True)


def _materialize(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, table: str) -> None:
    table = f"{table}{_SPLIT}"
    con.execute(f"DROP TABLE IF EXISTS {table}")
    con.register("_tmp", df)
    con.execute(f"CREATE TABLE {table} AS SELECT * FROM _tmp")
    con.unregister("_tmp")
    n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    print(f"    → {table}: {n} rows", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
def bootstrap() -> tuple[duckdb.DuckDBPyConnection, Path]:
    _log_block("1", "Bootstrap")
    with open(PROJECT_ROOT / SHARED_CONFIG_FILE, "rb") as f:
        shared_cfg = toml_reader.load(f)
    paths = shared_cfg["paths"]
    output_dir = PROJECT_ROOT / paths["output_dir"]
    ensemble_dir = output_dir / "ensemble"
    ensemble_dir.mkdir(parents=True, exist_ok=True)
    duckdb_path = output_dir / paths["duckdb_filename"]
    if not duckdb_path.exists():
        raise FileNotFoundError(f"{STAGE_ID}: DuckDB not found at {duckdb_path}")
    con = duckdb.connect(str(duckdb_path))
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    for req in (f"ev_d19_config_results{_SPLIT}", f"ev_d19_final_leaderboard{_SPLIT}",
                f"ev_d19_selected_models{_SPLIT}", f"ev_d19_val_metrics_wide{_SPLIT}",
                f"ev_d19_base_model_test_metrics{_SPLIT}"):
        if req not in tables:
            raise RuntimeError(f"{STAGE_ID}: required table {req} missing — run D19A–D19D first.")
    _log("1", f"DuckDB: {duckdb_path}")
    _log_end("1")
    return con, ensemble_dir


# ─────────────────────────────────────────────────────────────────────────────
def build_selection_catalog(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    _log_block("2", "Selection catalog — 14 methods")

    # Count configs per sel_id from experiment matrix
    cfg_counts = con.execute(
        "SELECT sel_id, COUNT(*) AS n_configs "
        f"FROM ev_d19_experiment_matrix{_SPLIT} GROUP BY sel_id"
    ).df().set_index("sel_id")["n_configs"].to_dict()

    # Actual k (number of models selected) per sel_id from ev_d19_selected_models{_SPLIT}
    actual_k = con.execute(
        "SELECT sel_id, COUNT(DISTINCT model_id) AS actual_k "
        f"FROM ev_d19_selected_models{_SPLIT} GROUP BY sel_id"
    ).df().set_index("sel_id")["actual_k"].to_dict()

    # Actual member list per sel_id (comma-separated, sorted by rank)
    member_rows = con.execute(
        "SELECT sel_id, model_id "
        f"FROM ev_d19_selected_models{_SPLIT} "
        "ORDER BY sel_id, rank_in_sel"
    ).df()
    members_by_sel: dict[str, list[str]] = {}
    for sid, grp in member_rows.groupby("sel_id"):
        members_by_sel[str(sid)] = grp["model_id"].tolist()

    rows = []
    for s in SELECTION_METHODS:
        sid = s["sel_id"]
        tier = s["tier"]
        n_cfg = cfg_counts.get(sid, 0)
        a_k = actual_k.get(sid, None)
        mems = members_by_sel.get(sid, [])
        # Truncate member list for readability (show unique; S12 has only 2)
        unique_mems = list(dict.fromkeys(mems))
        rows.append({
            "sel_id":          sid,
            "tier":            tier,
            "tier_name":       _TIER_NAMES[tier],
            "name":            s["name"],
            "description_short": s["description"][:120].replace("\n", " ").strip(),
            "k_variants":      s["k_variants"],
            "n_configs":       n_cfg,
            "actual_k":        int(a_k) if a_k is not None else None,
            "members_selected": ", ".join(unique_mems) if unique_mems else "—",
        })

    df = pd.DataFrame(rows)
    _log("2", f"Selection catalog: {len(df)} rows")
    for _, r in df.iterrows():
        _log("2", f"  {r.sel_id:8s}  T{r.tier}  n_configs={r.n_configs:3d}  actual_k={r.actual_k}")
    _log_end("2")
    return df


# ─────────────────────────────────────────────────────────────────────────────
def build_ensemble_catalog(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    _log_block("3", "Ensemble method catalog — 6 methods")

    # Count evaluated configs per ens_id
    ens_counts = con.execute(
        "SELECT ens_id, "
        "  COUNT(*) AS n_configs_evaluated, "
        "  SUM(CASE WHEN status='done' THEN 1 ELSE 0 END) AS n_done "
        f"FROM ev_d19_config_results{_SPLIT} GROUP BY ens_id"
    ).df().set_index("ens_id")

    rows = []
    for e in ENSEMBLE_METHODS:
        eid = e["ens_id"]
        stats = ens_counts.loc[eid] if eid in ens_counts.index else None
        params = e.get("params", {})

        if eid == "E4":
            params_str = f"l1_ratio={params.get('l1_ratio', 1e-4):.0e}, n_alphas={params.get('n_alphas', 20)}, cv={params.get('cv_folds', 3)}-fold"
            meta_learner = "CoxnetSurvivalAnalysis (sksurv)"
        elif eid == "E5":
            params_str = f"l1_ratio={params.get('l1_ratio', 0.5)}, n_alphas={params.get('n_alphas', 20)}, cv={params.get('cv_folds', 3)}-fold"
            meta_learner = "CoxnetSurvivalAnalysis (sksurv)"
        elif eid == "E2":
            params_str = "weights ∝ exp(val_cindex); softmax-normalized"
            meta_learner = "—"
        elif eid == "E3":
            params_str = "weights ∝ 1/rank(val_cindex)"
            meta_learner = "—"
        elif eid == "E6":
            params_str = f"Boltzmann T={params.get('temperature', 0.1)}; w ∝ exp(ci/T)"
            meta_learner = "—"
        else:  # E1
            params_str = "unweighted mean"
            meta_learner = "—"

        rows.append({
            "ens_id":              eid,
            "name":                e["name"],
            "trained":             e["trained"],
            "meta_learner":        meta_learner,
            "params_summary":      params_str,
            "description_short":   e["description"][:120].replace("\n", " ").strip(),
            "n_configs_evaluated": int(stats["n_configs_evaluated"]) if stats is not None else 0,
            "n_configs_done":      int(stats["n_done"]) if stats is not None else 0,
        })

    df = pd.DataFrame(rows)
    _log("3", f"Ensemble catalog: {len(df)} rows")
    for _, r in df.iterrows():
        trained_str = "trained" if r.trained else "no-train"
        _log("3", f"  {r.ens_id}  {str(r['name']):30s}  {trained_str}  evaluated={r.n_configs_done}/{r.n_configs_evaluated}")
    _log_end("3")
    return df


# ─────────────────────────────────────────────────────────────────────────────
def build_top_ensembles(
    con: duckdb.DuckDBPyConnection,
    n: int = 20,
) -> pd.DataFrame:
    _log_block("4", f"Top-{n} ensembles table")

    # Full leaderboard — ensemble entries only
    lb = con.execute(
        "SELECT leaderboard_rank, config_id, sel_id, k_effective, ens_id, "
        "       c_index, delta_vs_best_base "
        f"FROM ev_d19_final_leaderboard{_SPLIT} "
        "WHERE entry_type = 'ensemble' "
        "ORDER BY leaderboard_rank "
        f"LIMIT {n}"
    ).df()

    # Actual members per config_id (from selected_models)
    sel_df = con.execute(
        "SELECT config_id, model_id "
        f"FROM ev_d19_selected_models{_SPLIT} "
        "ORDER BY config_id, rank_in_sel"
    ).df()
    members_by_config: dict[str, list[str]] = {}
    for cid, grp in sel_df.groupby("config_id"):
        members_by_config[str(cid)] = grp["model_id"].tolist()

    # Build human-readable lookup maps
    sel_name_map   = {s["sel_id"]: s["name"]   for s in SELECTION_METHODS}
    sel_tier_map   = {s["sel_id"]: s["tier"]   for s in SELECTION_METHODS}
    ens_name_map   = {e["ens_id"]: e["name"]   for e in ENSEMBLE_METHODS}
    ens_trained_map = {e["ens_id"]: e["trained"] for e in ENSEMBLE_METHODS}

    rows = []
    for _, row in lb.iterrows():
        cid = str(row["config_id"]) if row["config_id"] else ""
        sid = str(row["sel_id"])
        eid = str(row["ens_id"])
        mems = members_by_config.get(cid, [])
        # Deduplicate while preserving rank order
        unique_mems = list(dict.fromkeys(mems))
        rows.append({
            "leaderboard_rank":  int(row["leaderboard_rank"]),
            "config_id":         cid,
            "sel_id":            sid,
            "sel_tier":          sel_tier_map.get(sid, "?"),
            "sel_name":          sel_name_map.get(sid, sid),
            "k_effective":       int(row["k_effective"]),
            "actual_k":          len(unique_mems),
            "actual_members":    ", ".join(unique_mems) if unique_mems else "—",
            "ens_id":            eid,
            "ens_name":          ens_name_map.get(eid, eid),
            "trained":           ens_trained_map.get(eid, False),
            "c_index":           round(float(row["c_index"]), 6),
            "delta_vs_best_base": round(float(row["delta_vs_best_base"]), 6),
        })

    df = pd.DataFrame(rows)
    _log("4", f"Top-{n} table: {len(df)} rows")
    for _, r in df.iterrows():
        _log("4", f"  #{r.leaderboard_rank:3d}  {r.config_id:20s}  members={r.actual_members}  c_index={r.c_index:.4f}  Δ={r.delta_vs_best_base:+.4f}")
    _log_end("4")
    return df


# ─────────────────────────────────────────────────────────────────────────────
def build_best_per_method(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    _log_block("5", "Best ensemble per method (E1–E6)")
    ens_name_map = {e["ens_id"]: e["name"] for e in ENSEMBLE_METHODS}
    sel_name_map = {s["sel_id"]: s["name"] for s in SELECTION_METHODS}

    df = con.execute(
        "SELECT ens_id, "
        "  arg_min(leaderboard_rank, leaderboard_rank) AS best_rank, "
        "  arg_min(config_id, leaderboard_rank)        AS best_config_id, "
        "  arg_min(sel_id, leaderboard_rank)           AS best_sel_id, "
        "  arg_min(k_effective, leaderboard_rank)      AS best_k, "
        "  MAX(c_index)                                AS best_c_index, "
        "  MAX(delta_vs_best_base)                     AS best_delta "
        f"FROM ev_d19_final_leaderboard{_SPLIT} "
        "WHERE entry_type = 'ensemble' "
        "GROUP BY ens_id "
        "ORDER BY best_c_index DESC"
    ).df()

    df["ens_name"] = df["ens_id"].map(ens_name_map)
    df["sel_name"] = df["best_sel_id"].map(sel_name_map)
    df = df.rename(columns={
        "best_rank": "leaderboard_rank",
        "best_config_id": "config_id",
        "best_sel_id": "sel_id",
        "best_k": "k_effective",
        "best_c_index": "c_index",
        "best_delta": "delta_vs_best_base",
    })
    col_order = ["ens_id", "ens_name", "leaderboard_rank", "config_id",
                 "sel_id", "sel_name", "k_effective", "c_index", "delta_vs_best_base"]
    df = df[col_order]

    _log("5", f"Best per method: {len(df)} rows")
    for _, r in df.iterrows():
        _log("5", f"  {r.ens_id}  {r.ens_name:30s}  rank=#{r.leaderboard_rank:3d}  c_index={r.c_index:.4f}  Δ={r.delta_vs_best_base:+.4f}")
    _log_end("5")
    return df


# ─────────────────────────────────────────────────────────────────────────────
def build_best_per_tier(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    _log_block("6", "Best ensemble per selection tier (T1–T5)")
    sel_tier_map = {s["sel_id"]: s["tier"] for s in SELECTION_METHODS}
    sel_name_map = {s["sel_id"]: s["name"] for s in SELECTION_METHODS}
    ens_name_map = {e["ens_id"]: e["name"] for e in ENSEMBLE_METHODS}

    lb = con.execute(
        "SELECT leaderboard_rank, config_id, sel_id, ens_id, k_effective, "
        "       c_index, delta_vs_best_base "
        f"FROM ev_d19_final_leaderboard{_SPLIT} "
        "WHERE entry_type = 'ensemble' "
        "ORDER BY leaderboard_rank"
    ).df()
    lb["tier"] = lb["sel_id"].map(sel_tier_map)

    rows = []
    for tier in sorted(lb["tier"].dropna().unique()):
        grp = lb[lb["tier"] == tier]
        best = grp.nsmallest(1, "leaderboard_rank").iloc[0]
        rows.append({
            "tier":            int(tier),
            "tier_name":       _TIER_NAMES.get(int(tier), "?"),
            "leaderboard_rank": int(best["leaderboard_rank"]),
            "config_id":       str(best["config_id"]),
            "sel_id":          str(best["sel_id"]),
            "sel_name":        sel_name_map.get(str(best["sel_id"]), str(best["sel_id"])),
            "ens_id":          str(best["ens_id"]),
            "ens_name":        ens_name_map.get(str(best["ens_id"]), str(best["ens_id"])),
            "k_effective":     int(best["k_effective"]),
            "c_index":         round(float(best["c_index"]), 6),
            "delta_vs_best_base": round(float(best["delta_vs_best_base"]), 6),
        })

    df = pd.DataFrame(rows)
    _log("6", f"Best per tier: {len(df)} rows")
    for _, r in df.iterrows():
        _log("6", f"  T{r.tier} {r.tier_name:30s}  best={r.config_id}  c_index={r.c_index:.4f}  Δ={r.delta_vs_best_base:+.4f}")
    _log_end("6")
    return df


# ─────────────────────────────────────────────────────────────────────────────
def build_summary_json(con: duckdb.DuckDBPyConnection) -> dict:
    _log_block("7", "Scalar summary JSON")

    # ── Experiment counts ─────────────────────────────────────────────────────
    n_configs_total = int(con.execute(f"SELECT COUNT(*) FROM ev_d19_config_results{_SPLIT}").fetchone()[0])
    n_done  = int(con.execute(f"SELECT COUNT(*) FROM ev_d19_config_results{_SPLIT} WHERE status='done'").fetchone()[0])
    n_fail  = n_configs_total - n_done

    # ── Split sizes ──────────────────────────────────────────────────────────
    n_val  = int(con.execute(f"SELECT COUNT(*) FROM ev_enrollment_static_val{_SPLIT}").fetchone()[0])
    n_test = int(con.execute(f"SELECT COUNT(*) FROM ev_enrollment_static_test{_SPLIT}").fetchone()[0])
    n_train = int(con.execute(f"SELECT COUNT(*) FROM ev_enrollment_static_train{_SPLIT}").fetchone()[0])

    # ── Best base model ──────────────────────────────────────────────────────
    best_base = con.execute(
        f"SELECT model_id, c_index FROM ev_d19_base_model_test_metrics{_SPLIT} "
        "ORDER BY c_index DESC LIMIT 1"
    ).df().iloc[0]
    # Label from contract
    from ev_bench_D_19_ensemble_contract import MODEL_POOL
    model_label_map = {m["model_id"]: m["label"] for m in MODEL_POOL}

    # ── Best ensemble ────────────────────────────────────────────────────────
    best_ens = con.execute(
        "SELECT leaderboard_rank, config_id, sel_id, k_effective, ens_id, "
        "       c_index, delta_vs_best_base "
        f"FROM ev_d19_final_leaderboard{_SPLIT} "
        "WHERE entry_type='ensemble' "
        "ORDER BY leaderboard_rank LIMIT 1"
    ).df().iloc[0]

    # Actual members for best ensemble
    best_members = con.execute(
        f"SELECT model_id FROM ev_d19_selected_models{_SPLIT} "
        "WHERE config_id = ? ORDER BY rank_in_sel",
        [str(best_ens["config_id"])],
    ).df()["model_id"].tolist()
    unique_best_members = list(dict.fromkeys(best_members))

    # S12 Pareto front members (independent of config_id)
    s12_members = con.execute(
        f"SELECT DISTINCT model_id FROM ev_d19_selected_models{_SPLIT} "
        "WHERE sel_id='S12' ORDER BY model_id"
    ).df()["model_id"].tolist()

    # ── N ensembles beating best base ────────────────────────────────────────
    n_beat = int(con.execute(
        f"SELECT COUNT(*) FROM ev_d19_final_leaderboard{_SPLIT} "
        "WHERE entry_type='ensemble' AND c_index > ("
        f"  SELECT MAX(c_index) FROM ev_d19_final_leaderboard{_SPLIT} "
        "  WHERE entry_type='base' AND c_index IS NOT NULL)"
    ).fetchone()[0])
    n_ens_total = int(con.execute(
        f"SELECT COUNT(*) FROM ev_d19_final_leaderboard{_SPLIT} WHERE entry_type='ensemble'"
    ).fetchone()[0])

    # ── C-index distribution across all 324 ensembles ────────────────────────
    cvals = con.execute(
        f"SELECT c_index FROM ev_d19_config_results{_SPLIT} WHERE status='done'"
    ).df()["c_index"].dropna().values
    ci_dist = {
        "mean":   round(float(np.mean(cvals)), 4),
        "std":    round(float(np.std(cvals)), 4),
        "min":    round(float(np.min(cvals)), 4),
        "q25":    round(float(np.percentile(cvals, 25)), 4),
        "median": round(float(np.percentile(cvals, 50)), 4),
        "q75":    round(float(np.percentile(cvals, 75)), 4),
        "max":    round(float(np.max(cvals)), 4),
    }

    # ── Best ensemble per ens_id (for paper text) ────────────────────────────
    best_per_ens = {}
    for e in ENSEMBLE_METHODS:
        row = con.execute(
            f"SELECT c_index FROM ev_d19_final_leaderboard{_SPLIT} "
            "WHERE entry_type='ensemble' AND ens_id=? "
            "ORDER BY leaderboard_rank LIMIT 1",
            [e["ens_id"]],
        ).df()
        best_per_ens[e["ens_id"]] = round(float(row.iloc[0]["c_index"]), 4) if len(row) else None

    sel_name_map = {s["sel_id"]: s["name"] for s in SELECTION_METHODS}
    ens_name_map = {e["ens_id"]: e["name"] for e in ENSEMBLE_METHODS}

    payload = {
        "stage":              STAGE_ID,
        "generated_at":       _ts(),
        # ── Experiment design ────────────────────────────────────────────────
        "experiment_design": {
            "n_pool_models":        20,
            "n_selection_methods":  14,
            "n_selection_tiers":    5,
            "n_k_variants":         5,
            "n_ensemble_methods":   6,
            "n_configs_total":      n_configs_total,
            "n_configs_done":       n_done,
            "n_configs_failed":     n_fail,
            "n_trained_ensemble_methods": 2,
            "n_untrained_ensemble_methods": 4,
            "train_val_test_split": "55% / 15% / 30%",
            "n_train_users":        n_train,
            "n_val_users":          n_val,
            "n_test_users":         n_test,
            "meta_learner_fit_on":  "val set only",
            "evaluation_set":       "test set (held-out, never seen during selection or fitting)",
        },
        # ── Best base model ──────────────────────────────────────────────────
        "best_base_model": {
            "model_id":  str(best_base["model_id"]),
            "label":     model_label_map.get(str(best_base["model_id"]), str(best_base["model_id"])),
            "c_index":   round(float(best_base["c_index"]), 4),
        },
        # ── Best ensemble ────────────────────────────────────────────────────
        "best_ensemble": {
            "config_id":          str(best_ens["config_id"]),
            "sel_id":             str(best_ens["sel_id"]),
            "sel_name":           sel_name_map.get(str(best_ens["sel_id"]), ""),
            "ens_id":             str(best_ens["ens_id"]),
            "ens_name":           ens_name_map.get(str(best_ens["ens_id"]), ""),
            "k_effective_field":  int(best_ens["k_effective"]),
            "actual_k":           len(unique_best_members),
            "actual_members":     unique_best_members,
            "c_index":            round(float(best_ens["c_index"]), 4),
            "delta_vs_best_base": round(float(best_ens["delta_vs_best_base"]), 4),
            "leaderboard_rank":   int(best_ens["leaderboard_rank"]),
        },
        # ── S12 Pareto front ─────────────────────────────────────────────────
        "s12_pareto_front": {
            "members":  s12_members,
            "size":     len(s12_members),
            "note":     "Pareto-optimal set on {val c_index↑, val ibs↓}; selected on val set only",
        },
        # ── Leaderboard dominance ────────────────────────────────────────────
        "leaderboard_dominance": {
            "n_ensembles_total":           n_ens_total,
            "n_ensembles_beating_best_base": n_beat,
            "pct_ensembles_beating_best_base": round(100 * n_beat / n_ens_total, 1),
            "best_base_c_index":           round(float(best_base["c_index"]), 4),
        },
        # ── C-index distribution ─────────────────────────────────────────────
        "cindex_distribution_all_ensembles": ci_dist,
        # ── Best c_index per ensemble method ────────────────────────────────
        "best_cindex_per_ensemble_method": best_per_ens,
    }

    _log("7", "Scalar summary:")
    _log("7", f"  n_configs: {n_configs_total} done={n_done} fail={n_fail}")
    _log("7", f"  best_base: {best_base['model_id']}  c_index={best_base['c_index']:.4f}")
    _log("7", f"  best_ens:  {best_ens['config_id']}  c_index={best_ens['c_index']:.4f}  Δ={best_ens['delta_vs_best_base']:+.4f}")
    _log("7", f"  n_ensembles_beating_best_base: {n_beat}/{n_ens_total} ({100*n_beat/n_ens_total:.1f}%)")
    _log("7", f"  S12 Pareto members: {s12_members}")
    _log("7", f"  C-index distribution: mean={ci_dist['mean']}  std={ci_dist['std']}  [{ci_dist['min']}, {ci_dist['max']}]")
    _log_end("7")
    return payload


# ─────────────────────────────────────────────────────────────────────────────
def persist(
    con: duckdb.DuckDBPyConnection,
    ensemble_dir: Path,
    sel_catalog: pd.DataFrame,
    ens_catalog: pd.DataFrame,
    top_ensembles: pd.DataFrame,
    best_per_method: pd.DataFrame,
    best_per_tier: pd.DataFrame,
    summary: dict,
) -> None:
    _log_block("8", "Persist — DuckDB tables + CSV + JSON")

    _materialize(con, sel_catalog,   "ev_d19e_selection_catalog")
    _materialize(con, ens_catalog,   "ev_d19e_ensemble_catalog")
    _materialize(con, top_ensembles, "ev_d19e_top_ensembles")
    _materialize(con, best_per_method, "ev_d19e_best_per_method")
    _materialize(con, best_per_tier,   "ev_d19e_best_per_tier")

    _write_csv(sel_catalog,    ensemble_dir / "d19e_selection_catalog.csv")
    _write_csv(ens_catalog,    ensemble_dir / "d19e_ensemble_catalog.csv")
    _write_csv(top_ensembles,  ensemble_dir / "d19e_top20_ensembles.csv")
    _write_csv(best_per_method, ensemble_dir / "d19e_best_per_method.csv")
    _write_csv(best_per_tier,   ensemble_dir / "d19e_best_per_tier.csv")
    _write_json(summary,        ensemble_dir / "d19e_config_summary.json")

    _log_end("8")


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    log_exec(SCRIPT_NAME, "START")
    con, ensemble_dir = bootstrap()

    sel_catalog    = build_selection_catalog(con)
    ens_catalog    = build_ensemble_catalog(con)
    top_ensembles  = build_top_ensembles(con, n=20)
    best_per_method = build_best_per_method(con)
    best_per_tier   = build_best_per_tier(con)
    summary         = build_summary_json(con)

    persist(con, ensemble_dir,
            sel_catalog, ens_catalog, top_ensembles,
            best_per_method, best_per_tier, summary)

    con.close()

    print("\n" + "="*60)
    print("  D19E complete — summary:")
    best = summary["best_ensemble"]
    base = summary["best_base_model"]
    print(f"  Best base:     {base['model_id']} ({base['label']})  C-index={base['c_index']:.4f}")
    print(f"  Best ensemble: {best['config_id']}  members={best['actual_members']}")
    print(f"                 C-index={best['c_index']:.4f}  Δ={best['delta_vs_best_base']:+.4f}")
    n_beat = summary["leaderboard_dominance"]["n_ensembles_beating_best_base"]
    n_tot  = summary["leaderboard_dominance"]["n_ensembles_total"]
    print(f"  Ensembles > best base: {n_beat}/{n_tot} ({100*n_beat/n_tot:.1f}%)")
    print("="*60)
    log_exec(SCRIPT_NAME, "END")


if __name__ == "__main__":
    main()
