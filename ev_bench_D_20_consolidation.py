from __future__ import annotations

"""Stage D20 — Grand Benchmark Consolidation.

Reads all *_primary_metrics tables from DuckDB, produces a unified ranked leaderboard,
computes relative improvements, identifies best model per metric, and updates
next_paper.md with the final results table.

Also aggregates:
  - ev_d20_leaderboard           — all models ranked by C-index
  - ev_d20_brier_comparison      — IBS per model
  - ev_d20_horizon_secondary_metrics — AUC/td-AUC per horizon per model
  - ev_d20_calibration_summary   — mean ACE per model per horizon
  - ev_d20_consolidation_audit

Files:
  outputs_ev/metadata/ev_d20_consolidation.json
  next_paper.md  (updated results section)
"""

import json
import os as _os
import re
import sys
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

# ---------------------------------------------------------------------------
STAGE_ID = "D20"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"
CONTRACT_FILE = "benchmark_modeling_contract_ev.toml"

STAGE_LABELS: dict[str, str] = {
    "ev_d02a": "D02A — DTH Linear (Família A)",
    "ev_d02b": "D02B — DTH Linear Sensibility (Família A)",
    "ev_d03a": "D03A — Neural DTH (Família A)",
    "ev_d03b": "D03B — Neural DTH Sensibility (Família A)",
    "ev_d03c": "D03c — PCHazard (Família A)",
    "ev_d04":  "D04  — Cox PH Static (Família B)",
    "ev_d04b": "D04b — Stratified Cox PH (Família B)",
    "ev_d04c": "D04c — TV-Cox Andersen-Gill (Família A)",
    "ev_d05":  "D05  — DeepSurv (Família B)",
    "ev_d06a": "D06A — Piecewise Exponential (Família A)",
    "ev_d06b": "D06B — Piecewise Exponential Sensibility (Família A)",
    "ev_d07a": "D07A — GB Weekly Hazard (Família A)",
    "ev_d07b": "D07B — GB Weekly Hazard Sensibility (Família A)",
    "ev_d08a": "D08A — CatBoost Weekly Hazard (Família A)",
    "ev_d08b": "D08B — CatBoost Weekly Hazard Sensibility (Família A)",
    "ev_d09":  "D09  — Random Survival Forest (Família B)",
    "ev_d10":  "D10  — GradBoost Cox (Família B)",
    "ev_d11":  "D11  — Weibull AFT (Família B)",
    "ev_d12":  "D12  — Royston-Parmár SPH (Família B)",
    "ev_d13":  "D13  — XGBoost AFT (Família B)",
    "ev_d14":  "D14  — Neural MTLR (Família B)",
    "ev_d15":  "D15  — DeepHit (Família B)",
    "ev_d17":  "D17  — Cure Mixture (Família B)",
    "ev_d18":  "D18  — Fine & Gray CS-Cox (Família B)",
    "ev_d19_e1": "D19  — Simple Average Ensemble (E1)",
    "ev_d19_e2": "D19  — C-index Weighted Ensemble (E2)",
    "ev_d19_e3": "D19  — Rank-Weighted Ensemble (E3)",
    "ev_d19_e4": "D19  — Ridge-Cox Ensemble (E4)",
    "ev_d19_e5": "D19  — ElasticNet-Cox Ensemble (E5) ★",
    "ev_d19_e6": "D19  — Bayesian MA Ensemble (E6)",
}


_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")

def _ts() -> str: return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
def log_block(b, t): print(f"\n[START] {STAGE_ID}.{b} — {_ts()}\n# {'='*62}\n# {b} — {t}\n# {'='*62}", flush=True)
def log_end(b): print(f"[END]   {STAGE_ID}.{b} — {_ts()}", flush=True)
def log_progress(b, msg): print(f"  [{b}] {msg}", flush=True)
def print_artifact(label, location): print(f"  ARTIFACT | {label:45s} | {location}", flush=True)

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


def load_context():
    log_block("1", "Bootstrap")
    with open(PROJECT_ROOT / SHARED_CONFIG_FILE, "rb") as f: shared_cfg = toml_reader.load(f)
    with open(PROJECT_ROOT / CONTRACT_FILE, "rb") as f: mc = toml_reader.load(f)
    paths = shared_cfg["paths"]
    output_dir = PROJECT_ROOT / paths["output_dir"]
    metadata_dir = output_dir / paths["metadata_subdir"]
    duckdb_path = output_dir / paths["duckdb_filename"]
    metadata_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(duckdb_path))
    horizons = [int(h) for h in mc["benchmark"]["benchmark_horizons"]]
    log_progress("1", f"DuckDB: {duckdb_path}")
    log_end("1")
    return con, output_dir, metadata_dir, horizons


def collect_metrics(con) -> pd.DataFrame:
    log_block("2", "Collect primary metrics from all DuckDB tables")
    tables = con.execute("SHOW TABLES").fetchdf()["name"].tolist()
    metric_tables = [t for t in tables if t.endswith(f"_primary_metrics{_SPLIT}")]
    log_progress("2", f"Found {len(metric_tables)} primary_metrics tables")
    rows = []
    for tbl in sorted(metric_tables):
        model_id = tbl.replace(f"_primary_metrics{_SPLIT}", "")
        label = STAGE_LABELS.get(model_id, model_id)
        try:
            mdf = con.execute(f"SELECT metric_name, metric_value FROM {tbl}").fetchdf()
            row = {"model_id": model_id, "stage_label": label}
            for _, mr in mdf.iterrows():
                row[mr["metric_name"]] = float(mr["metric_value"]) if mr["metric_value"] is not None else float("nan")
            rows.append(row)
        except Exception as e:
            log_progress("2", f"  WARNING: {tbl}: {e}")
    # Collect D19 ensemble best-per-method
    try:
        ens_df = con.execute(f"""
            SELECT b.ens_id, b.ens_name, b.c_index, l.ibs_proxy
            FROM ev_d19e_best_per_method{_SPLIT} b
            JOIN ev_d19_final_leaderboard{_SPLIT} l ON b.config_id = l.config_id
        """).fetchdf()
        for _, r in ens_df.iterrows():
            model_id = f"ev_d19_{r['ens_id'].lower()}"
            label = STAGE_LABELS.get(model_id, f"D19 — {r['ens_name']} Ensemble")
            rows.append({
                "model_id": model_id,
                "stage_label": label,
                "c_index": float(r["c_index"]),
                "ibs": float(r["ibs_proxy"]) if r["ibs_proxy"] is not None and not pd.isna(r["ibs_proxy"]) else float("nan"),
            })
        log_progress("2", f"  + {len(ens_df)} ensemble entries from D19")
    except Exception as e:
        log_progress("2", f"  WARNING: D19 ensemble metrics not available: {e}")

    df = pd.DataFrame(rows)
    if df.empty:
        log_progress("2", "  WARNING: No primary metrics found in DuckDB"); return df
    for col in ["c_index", "ibs"]:
        if col not in df.columns: df[col] = float("nan")
    df = df.sort_values("c_index", ascending=False, na_position="last").reset_index(drop=True)
    df["rank_c_index"] = range(1, len(df) + 1)
    df_ibs = df.dropna(subset=["ibs"]).sort_values("ibs", ascending=True).reset_index(drop=True)
    rank_ibs = {row["model_id"]: i + 1 for i, row in df_ibs.iterrows()}
    df["rank_ibs"] = df["model_id"].map(rank_ibs).fillna(float("nan"))
    log_progress("2", f"Collected metrics for {len(df)} models")
    log_end("2")
    return df


def collect_secondary(con, horizons: list[int]) -> pd.DataFrame:
    tables = con.execute("SHOW TABLES").fetchdf()["name"].tolist()
    sec_tables = [t for t in tables if t.endswith(f"_secondary_metrics{_SPLIT}")]
    rows = []
    for tbl in sorted(sec_tables):
        model_id = tbl.replace(f"_secondary_metrics{_SPLIT}", "")
        try:
            mdf = con.execute(f"SELECT horizon_week, metric_name, metric_value FROM {tbl}").fetchdf()
            mdf["model_id"] = model_id
            rows.append(mdf)
        except: pass
    if not rows: return pd.DataFrame(columns=["model_id", "horizon_week", "metric_name", "metric_value"])
    return pd.concat(rows, ignore_index=True)


def collect_calibration(con) -> pd.DataFrame:
    tables = con.execute("SHOW TABLES").fetchdf()["name"].tolist()
    cal_tables = [t for t in tables if t.endswith(f"_calibration_summary{_SPLIT}")]
    rows = []
    for tbl in sorted(cal_tables):
        model_id = tbl.replace(f"_calibration_summary{_SPLIT}", "")
        try:
            cdf = con.execute(f"SELECT horizon_week, mean_ace FROM {tbl}").fetchdf()
            cdf["model_id"] = model_id
            rows.append(cdf)
        except: pass
    if not rows: return pd.DataFrame(columns=["model_id", "horizon_week", "mean_ace"])
    return pd.concat(rows, ignore_index=True)


def print_leaderboard(df: pd.DataFrame) -> None:
    log_block("3", "Leaderboard Summary")
    if df.empty: log_progress("3", "No metrics available"); return
    header = f"{'Rank':>4}  {'Stage':50s}  {'C-index':>8}  {'IBS':>8}  {'Rank IBS':>8}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for _, row in df.iterrows():
        ci_s = f"{row['c_index']:.4f}" if pd.notna(row.get('c_index')) else "  n/a  "
        ibs_s = f"{row['ibs']:.4f}" if pd.notna(row.get('ibs')) else "  n/a  "
        rank_ibs_s = f"{int(row['rank_ibs'])}" if pd.notna(row.get('rank_ibs')) else "-"
        print(f"  {int(row['rank_c_index']):>2}  {row['stage_label'][:50]:50s}  {ci_s:>8}  {ibs_s:>8}  {rank_ibs_s:>8}", flush=True)
    log_end("3")


def update_next_paper(leaderboard_df: pd.DataFrame, output_dir: Path) -> None:
    log_block("4", "Update next_paper.md with leaderboard")
    paper_path = PROJECT_ROOT / "next_paper.md"
    if not paper_path.exists():
        log_progress("4", "next_paper.md not found — skipping update"); return
    txt = paper_path.read_text(encoding="utf-8")

    # Build the results table
    lines = ["## D — Survival Model Leaderboard (D20 Consolidation)", "",
             f"*Generated: {_ts()}*", "",
             "| Rank | Stage | C-index | IBS | Rank (IBS) |", "|------|-------|---------|-----|------------|"]
    if leaderboard_df.empty:
        lines.append("| —    | (no results yet) | — | — | — |")
    else:
        for _, row in leaderboard_df.iterrows():
            ci_s = f"{row['c_index']:.4f}" if pd.notna(row.get('c_index')) else "—"
            ibs_s = f"{row['ibs']:.4f}" if pd.notna(row.get('ibs')) else "—"
            rank_ibs_s = f"{int(row['rank_ibs'])}" if pd.notna(row.get('rank_ibs')) else "—"
            lines.append(f"| {int(row['rank_c_index'])} | {row['stage_label']} | {ci_s} | {ibs_s} | {rank_ibs_s} |")
    new_section = "\n".join(lines) + "\n"

    # Replace or append leaderboard section
    anchor_start = "## D — Survival Model Leaderboard"
    anchor_end_re = re.compile(r"^## [A-Z]", re.MULTILINE)
    if anchor_start in txt:
        start_pos = txt.index(anchor_start)
        remainder = txt[start_pos + len(anchor_start):]
        m = anchor_end_re.search(remainder)
        if m: end_pos = start_pos + len(anchor_start) + m.start()
        else: end_pos = len(txt)
        txt = txt[:start_pos] + new_section + "\n" + txt[end_pos:]
    else:
        txt = txt.rstrip() + "\n\n" + new_section

    paper_path.write_text(txt, encoding="utf-8")
    log_progress("4", f"Updated {paper_path}")
    log_end("4")


def compare_splits(con) -> None:
    """Compare C1 (user-stratified) vs C2 (chronological) split results.
    Runs unconditionally; skips gracefully if C2 tables are not yet available.
    Produces ev_d20_split_comparison (no _SPLIT suffix — joint cross-split table).
    """
    log_block("5", "Dual-split comparison (C1 user-stratified vs C2 chronological)")
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}

    # Check C2 primary_metrics tables exist
    c2_pm = [t for t in tables if t.endswith("_primary_metrics_c2")]
    if not c2_pm:
        log_progress("5", "No C2 _primary_metrics_c2 tables found — skipping comparison")
        log_end("5")
        return

    def _read_cindex(suffix: str) -> pd.DataFrame:
        """Read c_index from *_primary_metrics{suffix} tables + D19 ensemble."""
        sfx = suffix  # e.g. "" for C1, "_c2" for C2
        pm_tables = [t for t in tables if t.endswith(f"_primary_metrics{sfx}")
                     and not t.endswith(f"_primary_metrics{sfx}_c2")]  # avoid double-suffix
        rows = []
        for tbl in sorted(pm_tables):
            mid = tbl[: -len(f"_primary_metrics{sfx}")]
            try:
                mdf = con.execute(
                    f"SELECT metric_value FROM {tbl} WHERE metric_name='c_index'"
                ).fetchdf()
                if not mdf.empty:
                    rows.append({"model_id": mid, f"c_index{sfx}": float(mdf.iloc[0]["metric_value"])})
            except Exception:
                pass
        # D19 ensemble
        e_tbl = f"ev_d19e_best_per_method{sfx}"
        if e_tbl in tables:
            try:
                edf = con.execute(f"SELECT ens_id, c_index FROM {e_tbl}").fetchdf()
                for _, r in edf.iterrows():
                    rows.append({"model_id": f"ev_d19_{r['ens_id'].lower()}",
                                 f"c_index{sfx}": float(r["c_index"])})
            except Exception:
                pass
        return pd.DataFrame(rows).set_index("model_id") if rows else pd.DataFrame()

    df_c1 = _read_cindex("")
    df_c2 = _read_cindex("_c2")
    if df_c1.empty or df_c2.empty:
        log_progress("5", "Insufficient data in one or both splits — skipping")
        log_end("5")
        return

    cmp = df_c1.join(df_c2, how="inner")
    # Rename columns for clarity
    cmp.columns = ["c_index_c1", "c_index_c2"]
    cmp["delta_c2_minus_c1"] = cmp["c_index_c2"] - cmp["c_index_c1"]
    cmp = cmp.sort_values("c_index_c1", ascending=False).reset_index()
    cmp["label"] = cmp["model_id"].map(STAGE_LABELS).fillna(cmp["model_id"])

    log_progress("5", f"  {len(cmp)} models in common across C1 and C2")
    for _, r in cmp.iterrows():
        log_progress("5", f"  {r['model_id']:30s}  C1={r['c_index_c1']:.4f}  C2={r['c_index_c2']:.4f}  Δ={r['delta_c2_minus_c1']:+.4f}")

    con.execute("DROP TABLE IF EXISTS ev_d20_split_comparison")
    con.register("_cmp_df", cmp)
    con.execute("CREATE TABLE ev_d20_split_comparison AS SELECT * FROM _cmp_df")
    con.unregister("_cmp_df")
    n = con.execute("SELECT COUNT(*) FROM ev_d20_split_comparison").fetchone()[0]
    log_progress("5", f"  → ev_d20_split_comparison: {n} rows")
    log_end("5")


def main() -> None:
    log_block("0", f"{STAGE_ID} — Grand Consolidation")
    con, output_dir, metadata_dir, horizons = load_context()

    leaderboard_df = collect_metrics(con)
    secondary_df = collect_secondary(con, horizons)
    calibration_df = collect_calibration(con)

    materialize_table(con, leaderboard_df if not leaderboard_df.empty else pd.DataFrame(), "ev_d20_leaderboard")
    materialize_table(con, secondary_df, "ev_d20_horizon_secondary_metrics")
    materialize_table(con, calibration_df, "ev_d20_calibration_summary")

    # Best model summary
    best_ci_row = leaderboard_df.loc[leaderboard_df["c_index"].idxmax()] if not leaderboard_df.empty and "c_index" in leaderboard_df else None
    best_ibs_df = leaderboard_df.dropna(subset=["ibs"]) if not leaderboard_df.empty else pd.DataFrame()
    best_ibs_row = best_ibs_df.loc[best_ibs_df["ibs"].idxmin()] if not best_ibs_df.empty else None
    audit_rows = [
        {"key": "stage", "value": STAGE_ID},
        {"key": "run_timestamp", "value": _ts()},
        {"key": "n_models_collected", "value": str(len(leaderboard_df)) if not leaderboard_df.empty else "0"},
        {"key": "best_c_index_model", "value": str(best_ci_row["model_id"] if best_ci_row is not None else "n/a")},
        {"key": "best_c_index_value", "value": str(f"{best_ci_row['c_index']:.4f}" if best_ci_row is not None else "n/a")},
        {"key": "best_ibs_model", "value": str(best_ibs_row["model_id"] if best_ibs_row is not None else "n/a")},
        {"key": "best_ibs_value", "value": str(f"{best_ibs_row['ibs']:.4f}" if best_ibs_row is not None else "n/a")},
    ]
    materialize_table(con, pd.DataFrame(audit_rows), "ev_d20_consolidation_audit")

    print_leaderboard(leaderboard_df)
    update_next_paper(leaderboard_df, output_dir)
    compare_splits(con)  # GRP-4: produces ev_d20_split_comparison if both splits available

    meta = {"stage": STAGE_ID, "script": SCRIPT_NAME, "run_timestamp": _ts(),
            "n_models_collected": int(len(leaderboard_df)) if not leaderboard_df.empty else 0,
            "best_c_index_model": str(best_ci_row["model_id"] if best_ci_row is not None else "n/a"),
            "best_c_index_value": float(best_ci_row["c_index"] if best_ci_row is not None else float("nan")),
            "best_ibs_model": str(best_ibs_row["model_id"] if best_ibs_row is not None else "n/a"),
            "best_ibs_value": float(best_ibs_row["ibs"] if best_ibs_row is not None else float("nan"))}
    save_json(meta, metadata_dir / "ev_d20_consolidation.json")
    print_artifact("ev_d20_consolidation.json", str(metadata_dir / "ev_d20_consolidation.json"))

    con.close()
    log_block("FIN", f"{STAGE_ID} finished — see ev_d20_leaderboard in DuckDB")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
