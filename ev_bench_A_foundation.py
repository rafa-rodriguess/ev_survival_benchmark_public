#!/usr/bin/env python3
"""
ev_bench_A_foundation.py — Stage A: Dataset ingestion, validation, and enrollment backbone.

Responsibilities:
  1. Wipe and recreate outputs_ev/ directory tree
  2. Download Dataset.zip from Figshare if raw CSVs are absent
  3. Load all 3 CSVs with encoding='gbk'
  4. Parse datetime columns; derive charging_duration_min
  5. Apply location_group mapping (13 raw values → 6 groups)
  6. Validate schema, row counts, users, posts, location groups
  7. Materialise to DuckDB: raw_transactions, raw_weather, raw_tou_price
  8. Apply cohort filter (first session >= cohort_start)
  9. Build ev_enrollment_backbone (one row per user: churn event + time in weeks)
 10. Materialise ev_enrollment_backbone to DuckDB; export to CSV
 11. Write outputs_ev/metadata/ev_dataset_setup.json

Run:
    python ev_bench_A_foundation.py

Dataset source:
    Zhang et al. (2025). Figshare DOI: 10.6084/m9.figshare.28182251.v3
    Download URL: https://ndownloader.figshare.com/files/52886138

Output tables (DuckDB):
    raw_transactions        — all 441,077 charging sessions (with derived columns)
    raw_weather             — 2,232 daily weather records
    raw_tou_price           — 7 TOU price tier rows
    ev_enrollment_backbone  — 1 row per cohort user; churn event (delta, event_time_weeks)

Output files:
    outputs_ev/data/ev_enrollment_backbone.csv
    outputs_ev/metadata/ev_dataset_setup.json
    outputs_ev/ev_benchmark.duckdb
"""

from __future__ import annotations

import json
import shutil
import sys
import urllib.request
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        print("ERROR: tomllib (Python 3.11+) or tomli package required. Install: pip install tomli")
        sys.exit(1)

from ev_exec_log import log_exec

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
SHARED_CFG_PATH = ROOT / "benchmark_shared_config_ev.toml"
SCRIPT_NAME = Path(__file__).name

# ---------------------------------------------------------------------------
# Figshare download
# ---------------------------------------------------------------------------
FIGSHARE_DOWNLOAD_URL = "https://ndownloader.figshare.com/files/52886138"
DATASET_ZIP_NAME = "Dataset.zip"

# ---------------------------------------------------------------------------
# Expected dataset characteristics (confirmed from raw data inspection)
# ---------------------------------------------------------------------------
EXPECTED_ROWS = 441_077
EXPECTED_COLS = 24
EXPECTED_USERS = 56_115
EXPECTED_POSTS = 92

REQUIRED_COLS = [
    "UserID",
    "Charging Post ID",
    "Location Information",
    "District Name",
    "Order creation time",
    "Transaction power/kwh",
    "Start Time",
    "End Time",
    "Payment time",
    "end_cause",
    "is_full_charge",
    "is_user_stop",
    "is_nonsystem_fault",
    "is_system_issue",
    "is_EV_fault",
    "is_other_fault",
    "is_abnormal",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_shared_config() -> dict:
    with open(SHARED_CFG_PATH, "rb") as fh:
        return tomllib.load(fh)


# ---------------------------------------------------------------------------
# Directory management
# ---------------------------------------------------------------------------

def setup_output_dirs(cfg: dict) -> tuple[dict[str, Path], str]:
    paths_cfg = cfg["paths"]
    output_dir = ROOT / paths_cfg["output_dir"]

    # Wipe outputs_ev (includes ev_benchmark.duckdb)
    print(f"[A] Wiping output directory: {output_dir}")
    if output_dir.exists():
        shutil.rmtree(output_dir)

    # Wipe run_logs/
    run_logs_dir = ROOT / "run_logs"
    if run_logs_dir.exists():
        print(f"[A] Wiping run logs: {run_logs_dir}")
        shutil.rmtree(run_logs_dir)

    # Wipe .runner_state/
    runner_state_dir = ROOT / ".runner_state"
    if runner_state_dir.exists():
        print(f"[A] Wiping runner state: {runner_state_dir}")
        shutil.rmtree(runner_state_dir)

    subdirs: dict[str, Path] = {
        "root":     output_dir,
        "tables":   output_dir / paths_cfg["tables_subdir"],
        "figures":  output_dir / paths_cfg["figures_subdir"],
        "models":   output_dir / paths_cfg["models_subdir"],
        "metadata": output_dir / paths_cfg["metadata_subdir"],
        "data":     output_dir / paths_cfg["data_output_subdir"],
        "ensemble": output_dir / "ensemble",
        "eda":      output_dir / "eda",
    }
    for p in subdirs.values():
        p.mkdir(parents=True, exist_ok=True)

    # Generate unique run identifier
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = f"run-{ts}-{uuid.uuid4().hex[:6]}"
    (output_dir / ".run_id").write_text(run_id)

    # Write execution log header
    log_file = output_dir / "execution_log.txt"
    header = (
        f"# EV Survival Benchmark — Execution Log\n"
        f"# RUN_ID : {run_id}\n"
        f"# Started: {datetime.now(timezone.utc).isoformat()}\n"
        f"# Format : HH:MM:SS UTC  |  RUN_ID  |  script  |  ACTION\n"
        f"# {'─' * 72}\n"
    )
    log_file.write_text(header, encoding="utf-8")

    print(f"[A] Output directories created under {output_dir}")
    print(f"[A] RUN_ID: {run_id}")
    return subdirs, run_id


# ---------------------------------------------------------------------------
# Raw data — download and extract
# ---------------------------------------------------------------------------

def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded / total_size * 100, 100)
        mb_done = downloaded / 1024 / 1024
        mb_total = total_size / 1024 / 1024
        print(f"\r    {pct:5.1f}%  ({mb_done:.1f} MB / {mb_total:.1f} MB)", end="", flush=True)


def ensure_raw_data(cfg: dict) -> Path:
    """Return the data directory path. Download + extract Dataset.zip if CSVs are absent."""
    paths_cfg = cfg["paths"]
    data_dir = ROOT / paths_cfg["data_dir"]
    charging_path = data_dir / cfg["raw_data"]["charging_file"]

    if charging_path.exists():
        print(f"[A] Raw data found at {data_dir} — skipping download.")
        return data_dir

    # Raw data missing — download from Figshare
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir.parent / DATASET_ZIP_NAME

    print(f"[A] Downloading dataset from Figshare...")
    print(f"    URL : {FIGSHARE_DOWNLOAD_URL}")
    print(f"    Dest: {zip_path}")
    urllib.request.urlretrieve(FIGSHARE_DOWNLOAD_URL, zip_path, reporthook=_progress_hook)
    print()  # newline after progress bar

    print(f"[A] Extracting {zip_path.name} → {data_dir.parent}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir.parent)

    # The zip may extract into a folder named differently; locate the CSV
    if not charging_path.exists():
        candidates = list(data_dir.parent.glob("**/Charging_Data.csv"))
        if not candidates:
            raise FileNotFoundError(
                f"Charging_Data.csv not found after extraction of {zip_path}. "
                "Please inspect the archive structure and update data_dir in the TOML."
            )
        extracted_dir = candidates[0].parent
        if extracted_dir != data_dir:
            extracted_dir.rename(data_dir)
            print(f"[A] Renamed {extracted_dir.name} → {data_dir.name}")

    print(f"[A] Dataset ready at {data_dir}")
    return data_dir


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def load_charging_data(data_dir: Path, cfg: dict) -> pd.DataFrame:
    path = data_dir / cfg["raw_data"]["charging_file"]
    enc = cfg["raw_data"]["csv_encoding"]
    print(f"[A] Loading {path.name}  (encoding={enc}) ...")
    df = pd.read_csv(path, encoding=enc, low_memory=False)
    print(f"    Rows: {len(df):,}   Columns: {len(df.columns)}")
    return df


def load_weather_data(data_dir: Path, cfg: dict) -> pd.DataFrame:
    path = data_dir / cfg["raw_data"]["weather_file"]
    enc = cfg["raw_data"]["csv_encoding"]
    print(f"[A] Loading {path.name} ...")
    df = pd.read_csv(path, encoding=enc)
    print(f"    Rows: {len(df):,}")
    return df


def load_tou_data(data_dir: Path, cfg: dict) -> pd.DataFrame:
    path = data_dir / cfg["raw_data"]["tou_file"]
    enc = cfg["raw_data"]["csv_encoding"]
    print(f"[A] Loading {path.name} ...")
    df = pd.read_csv(path, encoding=enc)
    print(f"    Rows: {len(df):,}")
    return df


# ---------------------------------------------------------------------------
# Datetime parsing and duration derivation
# ---------------------------------------------------------------------------

def parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the 4 datetime-string columns to pandas Timestamp. Coerce errors to NaT."""
    dt_cols = ["Order creation time", "Start Time", "End Time", "Payment time"]
    for col in dt_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def derive_duration(df: pd.DataFrame) -> pd.DataFrame:
    """
    Insert charging_duration_min = (End Time - Start Time) in minutes.
    Negative durations (data error) are set to NaN.
    """
    dur = (df["End Time"] - df["Start Time"]).dt.total_seconds() / 60.0
    dur = dur.where(dur >= 0, other=np.nan)
    # Insert immediately after End Time column for readability
    insert_pos = df.columns.get_loc("End Time") + 1
    df.insert(insert_pos, "charging_duration_min", dur)
    return df


# ---------------------------------------------------------------------------
# Location group mapping
# ---------------------------------------------------------------------------

def build_location_group_map(cfg: dict) -> dict[str, str]:
    """
    Invert [location_groups] from the TOML:
        group_name → [location_value, ...] becomes location_value → group_name
    """
    mapping: dict[str, str] = {}
    for group, values in cfg.get("location_groups", {}).items():
        for v in values:
            mapping[v] = group
    return mapping


def apply_location_group(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Add 'location_group' column (6-level taxonomy) derived from 'Location Information'.

    Strips leading/trailing whitespace from 'Location Information' before mapping
    to handle data-entry artefacts in the raw CSV (e.g. trailing tab characters).
    """
    df = df.copy()
    df["Location Information"] = df["Location Information"].str.strip()
    df["location_group"] = df["Location Information"].map(mapping).fillna("Unknown")
    return df


# ---------------------------------------------------------------------------
# Schema and data validation
# ---------------------------------------------------------------------------

def validate_charging(df: pd.DataFrame) -> None:
    """Print validation results. Warnings do not halt the pipeline."""
    warnings: list[str] = []

    if len(df) != EXPECTED_ROWS:
        warnings.append(f"Row count: expected {EXPECTED_ROWS:,}, got {len(df):,}")

    # -1 for charging_duration_min and +1 for location_group added post-load
    # Actual expected col count after derive_duration and apply_location_group
    expected_cols_enriched = EXPECTED_COLS + 2  # +charging_duration_min, +location_group
    if len(df.columns) != expected_cols_enriched:
        warnings.append(
            f"Column count: expected {expected_cols_enriched} (incl. derived columns), got {len(df.columns)}"
        )

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        warnings.append(f"Missing required columns: {missing}")

    n_users = df["UserID"].nunique()
    if n_users != EXPECTED_USERS:
        warnings.append(f"Unique users: expected {EXPECTED_USERS:,}, got {n_users:,}")

    n_posts = df["Charging Post ID"].nunique()
    if n_posts != EXPECTED_POSTS:
        warnings.append(f"Unique charging posts: expected {EXPECTED_POSTS}, got {n_posts}")

    unmapped = df.loc[df["location_group"] == "Unknown", "Location Information"].unique()
    if len(unmapped) > 0:
        warnings.append(f"Unmapped Location Information values (→ 'Unknown'): {sorted(unmapped)}")

    nat_ts = df["Order creation time"].isna().sum()
    if nat_ts > 0:
        warnings.append(f"NaT in 'Order creation time': {nat_ts:,} sessions — these will be excluded from backbone")

    if warnings:
        print("[A] VALIDATION — warnings:")
        for w in warnings:
            print(f"    ⚠  {w}")
    else:
        print("[A] Validation passed: rows, columns, users, posts, location groups all match expectations.")

    # Informational summary (always printed)
    print(f"    Date range : {df['Order creation time'].min().date()} → {df['Order creation time'].max().date()}")
    print(f"    Abnormal % : {df['is_abnormal'].mean() * 100:.1f}%")
    print(f"    Districts  : {sorted(df['District Name'].unique())}")
    print(f"    Loc groups : {sorted(df['location_group'].unique())}")


# ---------------------------------------------------------------------------
# DuckDB materialisation
# ---------------------------------------------------------------------------

def materialise_to_duckdb(
    db_path: Path,
    charging_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    tou_df: pd.DataFrame,
) -> None:
    """Write the three raw tables to DuckDB. Drops and recreates each table."""
    print(f"[A] Materialising raw tables → DuckDB: {db_path.name}")
    con = duckdb.connect(str(db_path))

    tables = {
        "raw_transactions": charging_df,
        "raw_weather":      weather_df,
        "raw_tou_price":    tou_df,
    }
    for tbl_name, frame in tables.items():
        con.execute(f"DROP TABLE IF EXISTS {tbl_name}")
        con.register("_tmp", frame)
        con.execute(f"CREATE TABLE {tbl_name} AS SELECT * FROM _tmp")
        con.unregister("_tmp")
        n = con.execute(f"SELECT COUNT(*) FROM {tbl_name}").fetchone()[0]
        print(f"    {tbl_name:<22} {n:>9,} rows")

    con.close()


# ---------------------------------------------------------------------------
# Cohort filter
# ---------------------------------------------------------------------------

def apply_cohort_filter(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Keep only users whose first session is on or after cohort_start.
    Users pre-dating the cohort are excluded entirely (not censored).
    """
    cohort_start = pd.Timestamp(cfg["cohort"]["cohort_start"])
    # Drop sessions with no valid timestamp before computing first-session
    df_valid = df.dropna(subset=["Order creation time"])
    first_session = df_valid.groupby("UserID")["Order creation time"].min()
    cohort_users = first_session.index[first_session >= cohort_start]
    df_filtered = df_valid[df_valid["UserID"].isin(cohort_users)].copy()

    n_excluded = df_valid["UserID"].nunique() - len(cohort_users)
    print(
        f"[A] Cohort filter [{cohort_start.date()} – ]: "
        f"{len(cohort_users):,} users kept, {n_excluded:,} excluded"
    )
    return df_filtered


# ---------------------------------------------------------------------------
# Enrollment backbone + churn event construction
# ---------------------------------------------------------------------------

def build_enrollment_backbone(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Construct one row per user with:
      - Enrollment metadata: first/last session dates, total sessions
      - Most-frequent location_group, district_name
      - first_session_month (seasonality at entry)
      - Early-window aggregates: kwh_first_4_weeks, sessions_first_4_weeks
      - Survival outcome: event_time_weeks (T_i), delta (0=censored, 1=churned)
      - churn_date (Timestamp of the last session before the churn gap; NaT if censored)

    Churn rule (Framing B):
      A user is defined as churned if there exists a gap > churn_gap_days between
      any two consecutive sessions, or between the last session and cohort_end.
      The event time T_i = (churn_date − first_session_date) in weeks.
      If no such gap exists, the user is right-censored at cohort_end.
    """
    churn_gap = int(cfg["churn"]["churn_gap_days"])
    cohort_end = pd.Timestamp(cfg["cohort"]["cohort_end"])
    early_window_weeks = int(cfg["benchmark"]["early_window_weeks"])

    print(
        f"[A] Building enrollment backbone  "
        f"(churn_gap={churn_gap}d, cohort_end={cohort_end.date()}, "
        f"early_window={early_window_weeks}w) ..."
    )

    df_s = df.sort_values(["UserID", "Order creation time"]).copy()

    # ------------------------------------------------------------------
    # 1. Per-user scalar aggregates
    # ------------------------------------------------------------------
    user_agg = (
        df_s.groupby("UserID")
        .agg(
            first_session_ts=("Order creation time", "min"),
            last_session_ts=("Order creation time", "max"),
            total_sessions=("Order creation time", "count"),
            location_group=("location_group", lambda x: x.mode().iat[0]),
            district_name=("District Name", lambda x: x.mode().iat[0]),
        )
        .reset_index()
    )

    # ------------------------------------------------------------------
    # 2. Early-window aggregates (first N weeks from first session)
    # ------------------------------------------------------------------
    user_first = user_agg.set_index("UserID")["first_session_ts"]
    df_s["_early_cutoff"] = df_s["UserID"].map(user_first) + pd.Timedelta(weeks=early_window_weeks)
    early_mask = df_s["Order creation time"] <= df_s["_early_cutoff"]

    early_agg = (
        df_s.loc[early_mask]
        .groupby("UserID")
        .agg(
            kwh_first_4_weeks=("Transaction power/kwh", "sum"),
            sessions_first_4_weeks=("Order creation time", "count"),
        )
        .reset_index()
    )

    # ------------------------------------------------------------------
    # 3. Churn event detection — vectorised gap analysis
    #
    # For each session, gap_days = days until next session.
    # For the LAST session of each user, gap_days = cohort_end − last_session.
    # Churn occurs at the first session where gap_days > churn_gap.
    # ------------------------------------------------------------------
    df_s["_next_ts"] = df_s.groupby("UserID")["Order creation time"].shift(-1)
    df_s["_next_ts"] = df_s["_next_ts"].fillna(cohort_end)
    df_s["_gap_days"] = (df_s["_next_ts"] - df_s["Order creation time"]).dt.days

    churn_sessions = df_s.loc[df_s["_gap_days"] > churn_gap, ["UserID", "Order creation time", "_gap_days"]]
    churn_first = (
        churn_sessions.groupby("UserID")["Order creation time"]
        .min()
        .rename("churn_session_ts")
        .reset_index()
    )

    # ------------------------------------------------------------------
    # 4. Assemble backbone
    # ------------------------------------------------------------------
    backbone = (
        user_agg
        .merge(early_agg, on="UserID", how="left")
        .merge(churn_first, on="UserID", how="left")
    )

    has_churn = backbone["churn_session_ts"].notna()
    backbone["delta"] = has_churn.astype(int)
    backbone["churn_date"] = backbone["churn_session_ts"].where(has_churn)

    backbone["event_time_weeks"] = np.where(
        has_churn,
        (backbone["churn_session_ts"] - backbone["first_session_ts"]).dt.days / 7.0,
        (cohort_end - backbone["first_session_ts"]).dt.days / 7.0,
    )
    backbone["event_time_weeks"] = backbone["event_time_weeks"].clip(lower=0.0).round(4)

    backbone["first_session_date"]  = backbone["first_session_ts"].dt.normalize()
    backbone["last_session_date"]   = backbone["last_session_ts"].dt.normalize()
    backbone["first_session_month"] = backbone["first_session_ts"].dt.month
    backbone["kwh_first_4_weeks"]   = backbone["kwh_first_4_weeks"].round(4)

    # ------------------------------------------------------------------
    # 5. Final column order — consistent with feature contract TOML
    # ------------------------------------------------------------------
    cols = [
        "UserID",
        "first_session_date",
        "last_session_date",
        "total_sessions",
        "location_group",
        "district_name",
        "first_session_month",
        "kwh_first_4_weeks",
        "sessions_first_4_weeks",
        "event_time_weeks",
        "delta",
        "churn_date",
    ]
    backbone = backbone[cols].reset_index(drop=True)

    n_churned   = int((backbone["delta"] == 1).sum())
    n_censored  = int((backbone["delta"] == 0).sum())
    churn_rate  = n_churned / len(backbone) * 100
    med_t       = backbone["event_time_weeks"].median()

    print(f"[A] Backbone built: {len(backbone):,} users")
    print(f"    Churned  : {n_churned:,} ({churn_rate:.1f}%)")
    print(f"    Censored : {n_censored:,}")
    print(f"    Median T : {med_t:.1f} weeks")
    print(f"    Location group distribution:")
    grp_counts = backbone["location_group"].value_counts()
    for grp, cnt in grp_counts.items():
        print(f"        {grp:<25} {cnt:>6,}")

    return backbone


# ---------------------------------------------------------------------------
# Materialise backbone to DuckDB
# ---------------------------------------------------------------------------

def materialise_backbone(backbone: pd.DataFrame, db_path: Path) -> None:
    print(f"[A] Writing ev_enrollment_backbone → DuckDB ...")
    con = duckdb.connect(str(db_path))
    con.execute("DROP TABLE IF EXISTS ev_enrollment_backbone")
    con.register("_tmp", backbone)
    con.execute("CREATE TABLE ev_enrollment_backbone AS SELECT * FROM _tmp")
    con.unregister("_tmp")
    n = con.execute("SELECT COUNT(*) FROM ev_enrollment_backbone").fetchone()[0]
    print(f"    ev_enrollment_backbone: {n:,} rows")
    con.close()


# ---------------------------------------------------------------------------
# Metadata JSON
# ---------------------------------------------------------------------------

def write_metadata(
    backbone: pd.DataFrame,
    charging_df: pd.DataFrame,
    subdirs: dict[str, Path],
    cfg: dict,
    run_id: str = "UNKNOWN",
) -> None:
    meta_path = subdirs["metadata"] / "ev_dataset_setup.json"
    print(f"[A] Writing {meta_path.name} ...")

    n_churned  = int((backbone["delta"] == 1).sum())
    n_users    = len(backbone)
    min_date   = charging_df["Order creation time"].min()
    max_date   = charging_df["Order creation time"].max()

    cohort_user_ids = set(backbone["UserID"])
    sessions_in_cohort = int(charging_df["UserID"].isin(cohort_user_ids).sum())

    metadata = {
        "pipeline_stage": "A_foundation",
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "figshare_doi":           "10.6084/m9.figshare.28182251.v3",
            "total_sessions":         int(len(charging_df)),
            "total_users_raw":        int(charging_df["UserID"].nunique()),
            "total_charging_posts":   int(charging_df["Charging Post ID"].nunique()),
            "date_range_start":       str(min_date.date()) if pd.notna(min_date) else None,
            "date_range_end":         str(max_date.date()) if pd.notna(max_date) else None,
            "abnormal_session_rate":  round(float(charging_df["is_abnormal"].mean()), 4),
            "csv_encoding":           cfg["raw_data"]["csv_encoding"],
            "districts":              sorted(charging_df["District Name"].dropna().unique().tolist()),
        },
        "cohort": {
            "cohort_start":        cfg["cohort"]["cohort_start"],
            "cohort_end":          cfg["cohort"]["cohort_end"],
            "users_in_cohort":     n_users,
            "sessions_in_cohort":  sessions_in_cohort,
        },
        "churn_event": {
            "churn_gap_days":          cfg["churn"]["churn_gap_days"],
            "n_churned":               n_churned,
            "n_censored":              n_users - n_churned,
            "churn_rate":              round(n_churned / n_users, 4) if n_users > 0 else None,
            "median_event_time_weeks": round(float(backbone["event_time_weeks"].median()), 2),
        },
        "location_groups": {
            grp: int(cnt)
            for grp, cnt in backbone["location_group"].value_counts().items()
        },
        "benchmark_config": {
            "seed":                cfg["benchmark"]["seed"],
            "test_size":           cfg["benchmark"]["test_size"],
            "early_window_weeks":  cfg["benchmark"]["early_window_weeks"],
        },
    }

    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, default=str)

    print(f"    Written: {meta_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("ev_bench_A_foundation.py — Stage A: Ingestion & Enrollment Backbone")
    print("=" * 70)

    cfg = load_shared_config()
    paths_cfg = cfg["paths"]

    # 1. Wipe outputs and recreate directory tree; generate RUN_ID
    subdirs, run_id = setup_output_dirs(cfg)
    db_path = subdirs["root"] / paths_cfg["duckdb_filename"]

    log_exec(SCRIPT_NAME, "START")

    # 2. Ensure raw CSVs are present (download + extract if needed)
    data_dir = ensure_raw_data(cfg)

    # 3. Load all 3 CSVs
    charging_raw = load_charging_data(data_dir, cfg)
    weather_df   = load_weather_data(data_dir, cfg)
    tou_df       = load_tou_data(data_dir, cfg)

    # 4. Parse datetimes and derive charging duration
    charging_raw = parse_datetimes(charging_raw)
    charging_raw = derive_duration(charging_raw)

    # 5. Apply location group mapping
    loc_map = build_location_group_map(cfg)
    charging_raw = apply_location_group(charging_raw, loc_map)

    # 6. Validate schema and key statistics
    validate_charging(charging_raw)

    # 7. Materialise raw tables to DuckDB
    materialise_to_duckdb(db_path, charging_raw, weather_df, tou_df)

    # 8. Cohort filter
    charging_cohort = apply_cohort_filter(charging_raw, cfg)

    # 9. Build enrollment backbone with churn events
    backbone = build_enrollment_backbone(charging_cohort, cfg)

    # 10. Materialise backbone to DuckDB and export CSV
    materialise_backbone(backbone, db_path)
    backbone_csv = subdirs["data"] / "ev_enrollment_backbone.csv"
    backbone.to_csv(backbone_csv, index=False)
    print(f"[A] Enrollment backbone CSV: {backbone_csv}")

    # 11. Write metadata JSON (includes run_id)
    write_metadata(backbone, charging_raw, subdirs, cfg, run_id)

    log_exec(SCRIPT_NAME, "END")

    # Summary
    print()
    print("=" * 70)
    print(f"[A] Stage A complete.  RUN_ID: {run_id}")
    print(f"    DuckDB  : {db_path}")
    print(f"    Tables  : raw_transactions, raw_weather, raw_tou_price, ev_enrollment_backbone")
    print(f"    CSV     : {backbone_csv}")
    print(f"    Metadata: {subdirs['metadata'] / 'ev_dataset_setup.json'}")
    print(f"    ExecLog : {subdirs['root'] / 'execution_log.txt'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
