#!/usr/bin/env python3
"""ev_bench_C2_chron_split.py — Stage C2: Chronological Split (temporal robustness check).

Complementary to ev_bench_C_split_and_audit.py (user-stratified C1 split).

Split rule (CRT-004 decision):
  Cutoff = percentil 70 de first_session_date em ev_enrollment_static.
  - Usuários com first_session_date ≤ p70  → treino + val  (70%)
  - Usuários com first_session_date > p70  → teste         (30%)
  Val é extraído do conjunto treino+val via train_test_split(
      test_size = 15/70 ≈ 21.4%, stratify=delta, seed=42).

Escreve no mesmo DuckDB com sufixo _c2:
  ev_train_ids_c2, ev_val_ids_c2, ev_test_ids_c2
  ev_enrollment_static_train_c2, ev_enrollment_static_val_c2, ev_enrollment_static_test_c2
  ev_panel_weekly_c2  (view of panel filtered to all C2 users — shared by train+val+test)
  ev_panel_weekly_train_c2, ev_panel_weekly_val_c2, ev_panel_weekly_test_c2

Auditoria:
  - Churn rate, mediana event_time, n_users por split
  - Corte p70 (data) e range de first_session_date por split
  - Sem vazamento (UserID disjoint entre splits)
  - Outputs: outputs_ev/metadata/ev_c2_split_audit.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from ev_exec_log import log_exec

SCRIPT_NAME = Path(__file__).name
SPLIT_SUFFIX = "_c2"
SEED = 42
VAL_FRAC_OF_TRAINVAL = 15 / 70  # ≈ 0.2143  (15% val out of 70% trainval)
CHRONOLOGICAL_PERCENTILE = 0.70  # cutoff for first_session_date

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        print("ERROR: tomllib (Python ≥ 3.11) or tomli required. pip install tomli")
        sys.exit(1)

ROOT = Path(__file__).resolve().parent
SHARED_CFG_PATH = ROOT / "benchmark_shared_config_ev.toml"


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log(msg: str) -> None:
    print(f"  [C2] {msg}", flush=True)


# ---------------------------------------------------------------------------
def load_config() -> dict:
    with open(SHARED_CFG_PATH, "rb") as fh:
        return tomllib.load(fh)


def open_db(cfg: dict) -> duckdb.DuckDBPyConnection:
    paths = cfg["paths"]
    db_path = ROOT / paths["output_dir"] / paths["duckdb_filename"]
    if not db_path.exists():
        print(f"ERROR: DuckDB not found at {db_path}. Run Stages A, B, C first.")
        sys.exit(1)
    return duckdb.connect(str(db_path))


# ---------------------------------------------------------------------------
def make_chronological_split(
    df: pd.DataFrame,
    percentile: float = CHRONOLOGICAL_PERCENTILE,
    val_frac: float = VAL_FRAC_OF_TRAINVAL,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split users chronologically by first_session_date percentile.

    Returns (train_df, val_df, test_df, cutoff_date).
    """
    fsd = pd.to_datetime(df["first_session_date"])
    cutoff = fsd.quantile(percentile)
    log(f"first_session_date p{percentile*100:.0f} cutoff: {cutoff.date()}")
    log(f"  min={fsd.min().date()}  max={fsd.max().date()}")

    trainval_mask = fsd <= cutoff
    trainval_df = df[trainval_mask].reset_index(drop=True)
    test_df     = df[~trainval_mask].reset_index(drop=True)

    log(f"trainval: {len(trainval_df):,} users  ({trainval_mask.mean():.1%})")
    log(f"test:     {len(test_df):,} users  ({(~trainval_mask).mean():.1%})")

    # Carve val from trainval — stratify by delta only (no location_group,
    # because chronological users may not cover all groups equally)
    strat = trainval_df["delta"].astype(str)
    # Collapse any stratum with <2 members
    vc = strat.value_counts()
    small = vc[vc < 2].index.tolist()
    if small:
        log(f"  Collapsing {len(small)} small strata for val split")
        strat = strat.where(~strat.isin(small), "0")

    train_df, val_df = train_test_split(
        trainval_df,
        test_size=val_frac,
        random_state=seed,
        stratify=strat,
    )
    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)

    log(f"train: {len(train_df):,}  val: {len(val_df):,}  test: {len(test_df):,}")
    return train_df, val_df, test_df, cutoff


# ---------------------------------------------------------------------------
def audit_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> dict:
    log("Auditing C2 split ...")

    # Leakage check
    tid = set(train_df["UserID"]); vid = set(val_df["UserID"]); teid = set(test_df["UserID"])
    overlaps = {
        "train∩val":  len(tid & vid),
        "train∩test": len(tid & teid),
        "val∩test":   len(vid & teid),
    }
    if any(v > 0 for v in overlaps.values()):
        print(f"  ❌ LEAKAGE: {overlaps}")
        sys.exit(1)
    log(f"  ✅ No UserID leakage: {overlaps}")

    rows = []
    for label, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        n = len(df)
        churn = int(df["delta"].sum())
        fsd = pd.to_datetime(df["first_session_date"])
        rows.append({
            "split": label,
            "n_users": n,
            "n_churned": churn,
            "churn_rate": round(churn / n, 4) if n > 0 else None,
            "median_event_time_weeks": round(float(df["event_time_weeks"].median()), 2),
            "first_session_date_min": str(fsd.min().date()),
            "first_session_date_max": str(fsd.max().date()),
        })
        log(f"  {label:<6}: n={n:>6,}  churn={churn/n:.1%}  "
            f"fsd=[{fsd.min().date()}, {fsd.max().date()}]")

    return {
        "split_type": "chronological",
        "cutoff_date": str(cutoff.date()),
        "cutoff_percentile": CHRONOLOGICAL_PERCENTILE,
        "seed": SEED,
        "splits": rows,
        "leakage_check": "pass",
    }


# ---------------------------------------------------------------------------
def materialise(
    con: duckdb.DuckDBPyConnection,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: dict,
) -> None:
    log("Materialising C2 splits to DuckDB ...")
    s = SPLIT_SUFFIX

    # ID tables
    for tbl, df in [
        (f"ev_train_ids{s}", train_df[["UserID"]]),
        (f"ev_val_ids{s}",   val_df[["UserID"]]),
        (f"ev_test_ids{s}",  test_df[["UserID"]]),
    ]:
        con.execute(f"DROP TABLE IF EXISTS {tbl}")
        con.register("_tmp", df)
        con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM _tmp")
        con.unregister("_tmp")
        n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        log(f"  {tbl:<38} {n:>8,} rows")

    # Enrollment static tables
    for tbl, df in [
        (f"ev_enrollment_static_train{s}", train_df),
        (f"ev_enrollment_static_val{s}",   val_df),
        (f"ev_enrollment_static_test{s}",  test_df),
    ]:
        con.execute(f"DROP TABLE IF EXISTS {tbl}")
        con.register("_tmp", df)
        con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM _tmp")
        con.unregister("_tmp")
        n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        log(f"  {tbl:<38} {n:>8,} rows")

    # Panel weekly tables
    log("  Splitting ev_panel_weekly by C2 user sets ...")
    train_ids = set(train_df["UserID"].astype(str))
    val_ids   = set(val_df["UserID"].astype(str))
    test_ids  = set(test_df["UserID"].astype(str))

    panel = con.execute("SELECT * FROM ev_panel_weekly").fetchdf()
    panel_uid = panel["UserID"].astype(str)

    panel_train = panel[panel_uid.isin(train_ids)].reset_index(drop=True)
    panel_val   = panel[panel_uid.isin(val_ids)].reset_index(drop=True)
    panel_test  = panel[panel_uid.isin(test_ids)].reset_index(drop=True)

    for tbl, df in [
        (f"ev_panel_weekly_train{s}", panel_train),
        (f"ev_panel_weekly_val{s}",   panel_val),
        (f"ev_panel_weekly_test{s}",  panel_test),
    ]:
        con.execute(f"DROP TABLE IF EXISTS {tbl}")
        con.register("_tmp", df)
        con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM _tmp")
        con.unregister("_tmp")
        n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        log(f"  {tbl:<38} {n:>8,} rows")

    # Unified panel view (all C2 users) — used by panel-level D scripts via PANEL_TABLE
    all_c2_ids = train_ids | val_ids | test_ids
    panel_c2 = panel[panel_uid.isin(all_c2_ids)].reset_index(drop=True)
    tbl = f"ev_panel_weekly{s}"
    con.execute(f"DROP TABLE IF EXISTS {tbl}")
    con.register("_tmp", panel_c2)
    con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM _tmp")
    con.unregister("_tmp")
    n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    log(f"  {tbl:<38} {n:>8,} rows  (train+val+test unified)")

    # CSV exports
    paths = cfg["paths"]
    out_dir = ROOT / paths["output_dir"] / paths.get("data_output_subdir", "data")
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, df in [
        ("ev_enrollment_static_train_c2.csv", train_df),
        ("ev_enrollment_static_val_c2.csv",   val_df),
        ("ev_enrollment_static_test_c2.csv",  test_df),
    ]:
        df.to_csv(out_dir / fname, index=False)
        log(f"  CSV: {fname}  ({len(df):,} rows)")


# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 70)
    print(f"ev_bench_C2_chron_split.py — Stage C2: Chronological Split — {_ts()}")
    print("=" * 70)

    cfg = load_config()
    con = open_db(cfg)

    log("Loading ev_enrollment_static ...")
    static = con.execute("SELECT * FROM ev_enrollment_static").fetchdf()
    static["first_session_date"] = pd.to_datetime(static["first_session_date"])
    log(f"  {len(static):,} users")

    train_df, val_df, test_df, cutoff = make_chronological_split(static)
    audit = audit_split(train_df, val_df, test_df, cutoff)
    materialise(con, train_df, val_df, test_df, cfg)

    # Write audit JSON
    paths = cfg["paths"]
    meta_dir = ROOT / paths["output_dir"] / paths["metadata_subdir"]
    meta_dir.mkdir(parents=True, exist_ok=True)
    audit_path = meta_dir / "ev_c2_split_audit.json"
    audit_path.write_text(
        json.dumps({"generated_at": _ts(), **audit}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    log(f"Audit JSON → {audit_path}")

    con.close()
    print()
    print("=" * 70)
    print("[C2] Stage C2 complete.")
    print(f"     Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,} users")
    print(f"     Cutoff: p70 first_session_date = {cutoff.date()}")
    print(f"     DuckDB suffix: '{SPLIT_SUFFIX}'")
    print("=" * 70)


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
