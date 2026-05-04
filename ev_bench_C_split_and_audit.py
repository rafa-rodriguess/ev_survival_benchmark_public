#!/usr/bin/env python3
"""
ev_bench_C_split_and_audit.py — Stage C: Train / Val / Test Split and Audit.

MUST run after ev_bench_B_feature_engineering.py.

Responsibilities:
  1. Stratified 3-way split (55% train / 15% val / 30% test) on ev_enrollment_static.
     Stage 1: same 70/30 split as before (seed=42) → test set is IDENTICAL to historical.
     Stage 2: train-val 70% is split 55/15% (val_frac = 15/70 ≈ 21.4%).
     Stratification key: delta × location_group (joint stratum).
  2. COVID-period subgroup flag (first_session_date in Q1-2020)
  3. Audit: event rate, feature distributions, and stratum balance per split
  4. Write split indices as DuckDB tables: ev_train_ids, ev_val_ids, ev_test_ids
  5. Write ev_enrollment_static_{train,val,test}.csv
  6. Write ev_panel_weekly_{train,val,test}.csv
     (panel filtered to each user set)
  7. Append locked split metadata to outputs_ev/metadata/ev_split_audit.json
  8. Report baseline survival statistics per split and stratum

Output files:
  outputs_ev/data/ev_enrollment_static_train.csv
  outputs_ev/data/ev_enrollment_static_val.csv
  outputs_ev/data/ev_enrollment_static_test.csv
  outputs_ev/data/ev_panel_weekly_train.csv
  outputs_ev/data/ev_panel_weekly_val.csv
  outputs_ev/data/ev_panel_weekly_test.csv
  outputs_ev/metadata/ev_split_audit.json
  DuckDB tables: ev_train_ids, ev_val_ids, ev_test_ids,
                 ev_enrollment_static_train, ev_enrollment_static_val, ev_enrollment_static_test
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

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        print("ERROR: tomllib (Python ≥ 3.11) or tomli required. pip install tomli")
        sys.exit(1)

# ---------------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
SHARED_CFG_PATH = ROOT / "benchmark_shared_config_ev.toml"
MODELING_CFG_PATH = ROOT / "benchmark_modeling_contract_ev.toml"

COVID_Q1_START = pd.Timestamp("2020-01-01")
COVID_Q1_END   = pd.Timestamp("2020-03-31")


def load_configs() -> tuple[dict, dict]:
    with open(SHARED_CFG_PATH, "rb") as fh:
        shared = tomllib.load(fh)
    with open(MODELING_CFG_PATH, "rb") as fh:
        modeling = tomllib.load(fh)
    return shared, modeling


def open_db(shared_cfg: dict) -> duckdb.DuckDBPyConnection:
    paths = shared_cfg["paths"]
    db_path = ROOT / paths["output_dir"] / paths["duckdb_filename"]
    if not db_path.exists():
        print(f"ERROR: DuckDB not found at {db_path}. Run Stages A and B first.")
        sys.exit(1)
    return duckdb.connect(str(db_path))


def data_dir(shared_cfg: dict) -> Path:
    paths = shared_cfg["paths"]
    return ROOT / paths["output_dir"] / paths["data_output_subdir"]


def meta_dir(shared_cfg: dict) -> Path:
    paths = shared_cfg["paths"]
    return ROOT / paths["output_dir"] / paths["metadata_subdir"]


# ---------------------------------------------------------------------------
# Step 1 — Load enrollment static table
# ---------------------------------------------------------------------------

def load_static(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    print("[C] Loading ev_enrollment_static ...")
    df = con.execute("SELECT * FROM ev_enrollment_static").df()
    df["first_session_date"] = pd.to_datetime(df["first_session_date"])
    print(f"    {len(df):,} users  |  columns: {list(df.columns)}")
    return df


# ---------------------------------------------------------------------------
# Step 2 — COVID-period subgroup flag
# ---------------------------------------------------------------------------

def add_covid_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Mark users whose first session falls within Q1-2020 (COVID entry cohort)."""
    df = df.copy()
    df["covid_entry_cohort"] = (
        (df["first_session_date"] >= COVID_Q1_START) &
        (df["first_session_date"] <= COVID_Q1_END)
    ).astype(int)
    n_covid = df["covid_entry_cohort"].sum()
    print(f"[C] COVID Q1-2020 entry cohort: {n_covid:,} users "
          f"({n_covid / len(df):.1%} of total)")
    return df


# ---------------------------------------------------------------------------
# Step 3 — Stratified split
# ---------------------------------------------------------------------------

def _collapse_small_strata(df: pd.DataFrame, col: str = "_stratum") -> pd.DataFrame:
    """Fold strata with <2 members into delta-only stratum for safe splitting."""
    stratum_counts = df[col].value_counts()
    small_strata = stratum_counts[stratum_counts < 2].index.tolist()
    if small_strata:
        print(f"    ⚠  {len(small_strata)} strata with <2 members → collapsed to delta-only stratum")
        df = df.copy()
        df.loc[df[col].isin(small_strata), col] = (
            df.loc[df[col].isin(small_strata), "delta"].astype(str)
        )
    return df


def make_three_way_split(
    df: pd.DataFrame,
    test_size: float,
    val_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified 3-way split: train (≈55%) / val (≈15%) / test (30%).

    Stage 1 reproduces the original 70/30 split (same seed) so the test set
    is IDENTICAL to the historical benchmark.  Stage 2 carves a validation
    set from the 70% pool: val_frac = val_size / (1 - test_size).
    Stratification key: delta × location_group (joint stratum).
    """
    print(f"\n[C] 3-way stratified split "
          f"(test={test_size:.0%}, val={val_size:.0%}, seed={seed}) ...")
    print(     "    Stratification key: delta × location_group")

    df = df.copy()
    df["_stratum"] = df["delta"].astype(str) + "_" + df["location_group"].astype(str)
    df = _collapse_small_strata(df)

    # ── Stage 1: trainval vs test (reproduces original split) ────────────
    trainval_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["_stratum"],
    )

    # ── Stage 2: trainval → train + val ──────────────────────────────────
    val_frac = val_size / (1.0 - test_size)
    trainval_df = _collapse_small_strata(trainval_df)
    train_df, val_df = train_test_split(
        trainval_df,
        test_size=val_frac,
        random_state=seed,
        stratify=trainval_df["_stratum"],
    )

    train_df = train_df.drop(columns=["_stratum"]).reset_index(drop=True)
    val_df   = val_df.drop(columns=["_stratum"]).reset_index(drop=True)
    test_df  = test_df.drop(columns=["_stratum"]).reset_index(drop=True)

    print(f"    Train: {len(train_df):,}  |  Val: {len(val_df):,}  |  Test: {len(test_df):,}")
    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# Step 4 — Audit: balance checks
# ---------------------------------------------------------------------------

def _stratum_summary(df: pd.DataFrame, label: str) -> dict:
    n = len(df)
    n_churn = int(df["delta"].sum())
    return {
        "split": label,
        "n_users": n,
        "n_churned": n_churn,
        "churn_rate": round(n_churn / n, 4) if n > 0 else None,
        "median_event_time_weeks": round(float(df["event_time_weeks"].median()), 2),
        "n_covid_q1": int(df["covid_entry_cohort"].sum()),
        "pct_covid_q1": round(df["covid_entry_cohort"].mean(), 4),
    }


def audit_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame,
) -> dict:
    print("\n[C] Auditing 3-way split ...")

    # ── Global balance ─────────────────────────────────────────────────────
    overall = {}
    for label, df in [("train", train_df), ("val", val_df), ("test", test_df), ("full", full_df)]:
        overall[label] = _stratum_summary(df, label)
        print(f"    {label:<6}: n={overall[label]['n_users']:>6,}  "
              f"churn={overall[label]['churn_rate']:.1%}  "
              f"medT={overall[label]['median_event_time_weeks']:.1f}w  "
              f"covid_q1={overall[label]['n_covid_q1']:,}")

    # ── Stratum balance by location_group ──────────────────────────────────
    print("\n    Churn rate by location_group:")
    print(f"    {'Group':<25}  {'Train':>7}  {'Val':>7}  {'Test':>7}  {'Δmax':>6}")
    group_audit = []
    for grp in sorted(full_df["location_group"].unique()):
        tr = train_df[train_df["location_group"] == grp]["delta"].mean()
        va = val_df[val_df["location_group"] == grp]["delta"].mean()
        te = test_df[test_df["location_group"] == grp]["delta"].mean()
        delta = max(abs(tr - te), abs(tr - va), abs(va - te))
        flag = "⚠" if delta > 0.05 else " "
        print(f"    {grp:<25}  {tr:>6.1%}  {va:>6.1%}  {te:>6.1%}  {delta:>5.3f} {flag}")
        group_audit.append({
            "location_group": grp,
            "train_churn_rate": round(float(tr), 4),
            "val_churn_rate":   round(float(va), 4),
            "test_churn_rate":  round(float(te), 4),
            "abs_delta_max": round(float(delta), 4),
            "imbalanced": delta > 0.05,
        })

    # ── User-level leakage check ────────────────────────────────────────────
    train_ids = set(train_df["UserID"])
    val_ids   = set(val_df["UserID"])
    test_ids  = set(test_df["UserID"])
    overlaps = {
        "train∩val":  len(train_ids & val_ids),
        "train∩test": len(train_ids & test_ids),
        "val∩test":   len(val_ids & test_ids),
    }
    any_overlap = any(v > 0 for v in overlaps.values())
    if any_overlap:
        print(f"\n    ❌ LEAKAGE detected: {overlaps}")
        sys.exit(1)
    else:
        print(f"\n    ✅ No UserID overlap across all 3 splits. {overlaps}")

    # ── Feature distribution check (numeric features) ──────────────────────
    numeric_cols = [
        "kwh_first_4_weeks", "sessions_first_4_weeks",
        "avg_temp_first_4_weeks", "fault_rate_first_4_weeks",
        "event_time_weeks",
    ]
    print("\n    Feature mean comparison (train vs val vs test):")
    feat_audit = []
    for col in numeric_cols:
        if col not in train_df.columns:
            continue
        tr_mean = float(train_df[col].mean())
        va_mean = float(val_df[col].mean())
        te_mean = float(test_df[col].mean())
        pct_diff = max(
            abs(tr_mean - te_mean) / (abs(tr_mean) + 1e-9) * 100,
            abs(tr_mean - va_mean) / (abs(tr_mean) + 1e-9) * 100,
        )
        flag = "⚠" if pct_diff > 5 else " "
        print(f"    {col:<40}  train={tr_mean:>8.3f}  val={va_mean:>8.3f}  test={te_mean:>8.3f}  "
              f"Δmax={pct_diff:.2f}% {flag}")
        feat_audit.append({
            "feature": col,
            "train_mean": round(tr_mean, 4),
            "val_mean":   round(va_mean, 4),
            "test_mean":  round(te_mean, 4),
            "pct_diff_max": round(pct_diff, 2),
            "flagged": pct_diff > 5,
        })

    # ── delta_cr balance ───────────────────────────────────────────────────
    print("\n    Competing-risk split (delta_cr):")
    cr_audit = []
    for split_label, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        for cr_val in [0, 1, 2]:
            n = int((df["delta_cr"] == cr_val).sum())
            pct = n / len(df)
            print(f"    {split_label}  δ_cr={cr_val}: {n:>6,}  ({pct:.1%})")
            cr_audit.append({"split": split_label, "delta_cr": cr_val,
                             "n": n, "pct": round(pct, 4)})

    return {
        "overall": overall,
        "by_location_group": group_audit,
        "feature_distribution": feat_audit,
        "competing_risk": cr_audit,
        "leakage_check": "pass",
    }


# ---------------------------------------------------------------------------
# Step 5 — Baseline survival statistics per split × stratum
# ---------------------------------------------------------------------------

def baseline_stats(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> list:
    """Median survival time and event rate per split for each location_group."""
    print("\n[C] Baseline survival statistics by split × location_group:")
    print(f"    {'Group':<25}  {'Train medT':>10}  {'Val medT':>9}  {'Test medT':>9}  "
          f"{'Train evt%':>10}  {'Val evt%':>8}  {'Test evt%':>9}")

    stats = []
    for grp in sorted(train_df["location_group"].unique()):
        tr = train_df[train_df["location_group"] == grp]
        va = val_df[val_df["location_group"] == grp]
        te = test_df[test_df["location_group"] == grp]
        tr_medT = float(tr["event_time_weeks"].median())
        va_medT = float(va["event_time_weeks"].median())
        te_medT = float(te["event_time_weeks"].median())
        tr_evt  = float(tr["delta"].mean())
        va_evt  = float(va["delta"].mean())
        te_evt  = float(te["delta"].mean())
        print(f"    {grp:<25}  {tr_medT:>9.1f}w  {va_medT:>8.1f}w  {te_medT:>8.1f}w  "
              f"{tr_evt:>9.1%}  {va_evt:>7.1%}  {te_evt:>8.1%}")
        stats.append({
            "location_group": grp,
            "train_median_T": round(tr_medT, 2),
            "val_median_T":   round(va_medT, 2),
            "test_median_T":  round(te_medT, 2),
            "train_churn_rate": round(tr_evt, 4),
            "val_churn_rate":   round(va_evt, 4),
            "test_churn_rate":  round(te_evt, 4),
        })
    return stats


# ---------------------------------------------------------------------------
# Step 6 — Materialise splits to DuckDB and CSV
# ---------------------------------------------------------------------------

def materialise_splits(
    con: duckdb.DuckDBPyConnection,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    shared_cfg: dict,
) -> None:
    print("\n[C] Materialising 3-way splits to DuckDB ...")

    out_dir = data_dir(shared_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ID tables (used by all D-stage scripts to filter panel/static)
    for tbl, df in [("ev_train_ids", train_df[["UserID"]]),
                    ("ev_val_ids",   val_df[["UserID"]]),
                    ("ev_test_ids",  test_df[["UserID"]])]:
        con.execute(f"DROP TABLE IF EXISTS {tbl}")
        con.register("_tmp", df)
        con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM _tmp")
        con.unregister("_tmp")
        n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        print(f"    {tbl:<32} {n:>8,} rows")

    # Full static tables with covid_entry_cohort flag
    for tbl, df in [("ev_enrollment_static_train", train_df),
                    ("ev_enrollment_static_val",   val_df),
                    ("ev_enrollment_static_test",  test_df)]:
        con.execute(f"DROP TABLE IF EXISTS {tbl}")
        con.register("_tmp", df)
        con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM _tmp")
        con.unregister("_tmp")
        n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        print(f"    {tbl:<32} {n:>8,} rows")

    print("[C] Exporting static CSVs ...")
    train_df.to_csv(out_dir / "ev_enrollment_static_train.csv", index=False)
    val_df.to_csv(out_dir   / "ev_enrollment_static_val.csv",   index=False)
    test_df.to_csv(out_dir  / "ev_enrollment_static_test.csv",  index=False)
    print(f"    ev_enrollment_static_train.csv  ({len(train_df):,} rows)")
    print(f"    ev_enrollment_static_val.csv    ({len(val_df):,} rows)")
    print(f"    ev_enrollment_static_test.csv   ({len(test_df):,} rows)")

    # Panel splits — filter ev_panel_weekly by user set
    print("[C] Splitting panel (ev_panel_weekly) ...")
    train_ids = set(train_df["UserID"])
    val_ids   = set(val_df["UserID"])
    test_ids  = set(test_df["UserID"])

    panel = con.execute("SELECT * FROM ev_panel_weekly").df()
    panel_train = panel[panel["UserID"].isin(train_ids)].reset_index(drop=True)
    panel_val   = panel[panel["UserID"].isin(val_ids)].reset_index(drop=True)
    panel_test  = panel[panel["UserID"].isin(test_ids)].reset_index(drop=True)

    panel_train.to_csv(out_dir / "ev_panel_weekly_train.csv", index=False)
    panel_val.to_csv(out_dir   / "ev_panel_weekly_val.csv",   index=False)
    panel_test.to_csv(out_dir  / "ev_panel_weekly_test.csv",  index=False)
    print(f"    ev_panel_weekly_train.csv  ({len(panel_train):,} rows)")
    print(f"    ev_panel_weekly_val.csv    ({len(panel_val):,} rows)")
    print(f"    ev_panel_weekly_test.csv   ({len(panel_test):,} rows)")


# ---------------------------------------------------------------------------
# Step 7 — Write split audit JSON
# ---------------------------------------------------------------------------

def write_audit_json(
    audit: dict,
    baseline: list,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    shared_cfg: dict,
    modeling_cfg: dict,
) -> None:
    out_path = meta_dir(shared_cfg) / "ev_split_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = {
        "pipeline_stage": "C_split_and_audit",
        "generated_at":   datetime.now(timezone.utc).isoformat(),
        "split_parameters": {
            "test_size":           modeling_cfg["benchmark"]["test_size"],
            "val_size":            modeling_cfg["benchmark"].get("val_size", 0.15),
            "seed":                modeling_cfg["benchmark"]["seed"],
            "stratification_key": "delta × location_group",
            "n_train":             len(train_df),
            "n_val":               len(val_df),
            "n_test":              len(test_df),
        },
        "covid_q1_2020": {
            "definition": "first_session_date in [2020-01-01, 2020-03-31]",
            "n_train":  int(train_df["covid_entry_cohort"].sum()),
            "n_val":    int(val_df["covid_entry_cohort"].sum()),
            "n_test":   int(test_df["covid_entry_cohort"].sum()),
        },
        "audit": audit,
        "baseline_by_group": baseline,
    }

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, default=str)
    print(f"\n[C] Split audit written → {out_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("ev_bench_C_split_and_audit.py — Stage C: Split & Audit")
    print("=" * 70)

    shared_cfg, modeling_cfg = load_configs()
    con = open_db(shared_cfg)
    seed      = int(modeling_cfg["benchmark"]["seed"])
    test_size = float(modeling_cfg["benchmark"]["test_size"])
    val_size  = float(modeling_cfg["benchmark"].get("val_size", 0.15))

    # Load enrollment static
    static = load_static(con)

    # Add COVID flag
    static = add_covid_flag(static)

    # 3-way stratified split
    train_df, val_df, test_df = make_three_way_split(static, test_size, val_size, seed)

    # Audit
    audit = audit_split(train_df, val_df, test_df, static)

    # Baseline stats
    baseline = baseline_stats(train_df, val_df, test_df)

    # Materialise
    materialise_splits(con, train_df, val_df, test_df, shared_cfg)

    # Write JSON
    write_audit_json(audit, baseline, train_df, val_df, test_df, shared_cfg, modeling_cfg)

    con.close()

    print()
    print("=" * 70)
    print("[C] Stage C complete.")
    print(f"    Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,} users")
    print(f"    Outputs in: {data_dir(shared_cfg)}")
    print("=" * 70)


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
