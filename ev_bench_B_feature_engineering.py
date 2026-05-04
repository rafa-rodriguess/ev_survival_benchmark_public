#!/usr/bin/env python3
"""
ev_bench_B_feature_engineering.py — Stage B: Person-Period Panel Construction.

MUST run after ev_bench_A5_eda.py and before ev_bench_C_split_and_audit.py.

Builds two output artefacts:
  1. ev_panel_weekly.csv / DuckDB table  — full person-period panel
     One row per (UserID, week_since_first_session) for all weeks the user
     was in the risk set (i.e., from week 1 up to and including the event/
     censoring week).

  2. ev_enrollment_static.csv / DuckDB table — enrollment-level feature set
     One row per user, joining the backbone churn outcome with:
       - Static features (location_group, district_name, first_session_month)
       - Early-window aggregates (kwh_first_4_weeks, sessions_first_4_weeks,
         avg_temp_first_4_weeks, fault_rate_first_4_weeks, is_user_stop_rate_first_4_weeks)
       - Competing-risk event indicator (delta_cr: 0=censored, 1=volitional, 2=structural)

Features built per (UserID, week):
  Session-behaviour:
    n_sessions_week, total_kwh_week, avg_session_duration_min,
    has_fault_week, fault_rate_week,
    nonsystem_fault_rate_week, system_issue_rate_week,
    ev_fault_rate_week, other_fault_rate_week,
    is_user_stop_rate, log_kwh

  Longitudinal / trajectory:
    recency, streak, cumulative_sessions, avg_kwh_session

  Pricing:
    tou_peak_fraction, tou_super_peak_fraction

  Weather (joined from raw_weather by district × week):
    avg_temp_week

  Derived:
    log_kwh = log(1 + total_kwh_week)

Competing-risk coding (δ_cr):
  For each user, look at all sessions in the last active week before churn.
  If the dominant end_cause is user-initiated    → δ_cr = 1 (volitional)
  If the dominant end_cause is fault-driven      → δ_cr = 2 (structural)
  If censored                                    → δ_cr = 0

Output files:
  outputs_ev/data/ev_panel_weekly.csv
  outputs_ev/data/ev_enrollment_static.csv
  DuckDB tables: ev_panel_weekly, ev_enrollment_static
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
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

SECONDS_PER_DAY = 86_400.0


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
        print(f"ERROR: DuckDB not found at {db_path}. Run Stage A first.")
        sys.exit(1)
    return duckdb.connect(str(db_path))


# ---------------------------------------------------------------------------
# TOU tier classification
# ---------------------------------------------------------------------------

def classify_tou_tier(hour: int, minute: int) -> str:
    """
    Return 'off_peak', 'peak', or 'super_peak' based on session start time.
    TOU windows (confirmed from Time-of-use_Price.csv):
      off_peak:   00:00-08:00, 11:00-13:00, 22:00-23:59
      peak:       08:00-11:00, 13:00-19:00, 21:00-22:00
      super_peak: 19:00-21:00
    """
    t = hour * 60 + minute  # minutes since midnight
    if (0 <= t < 480) or (660 <= t < 780) or (1320 <= t <= 1439):
        return "off_peak"
    elif (780 <= t < 660 + 120) or (780 <= t < 1140) or (1260 <= t < 1320):
        # Redo with cleaner boundaries
        pass
    # Cleaner implementation using explicit ranges
    super_peak = (1140 <= t < 1260)   # 19:00–21:00
    off_peak = (
        (0    <= t < 480)  or   # 00:00–08:00
        (660  <= t < 780)  or   # 11:00–13:00
        (1320 <= t <= 1439)      # 22:00–23:59
    )
    if super_peak:
        return "super_peak"
    elif off_peak:
        return "off_peak"
    else:
        return "peak"


def add_tou_tier_column(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorised TOU tier assignment based on 'start_ts' column."""
    st = pd.to_datetime(df["start_ts"], errors="coerce")
    t_min = st.dt.hour * 60 + st.dt.minute

    conditions = [
        (t_min >= 1140) & (t_min < 1260),                          # super_peak 19-21
        (t_min < 480) | ((t_min >= 660) & (t_min < 780)) | (t_min >= 1320),  # off_peak
    ]
    choices = ["super_peak", "off_peak"]
    df = df.copy()
    df["tou_tier"] = np.select(conditions, choices, default="peak")
    return df


# ---------------------------------------------------------------------------
# Load raw data from DuckDB
# ---------------------------------------------------------------------------

def load_raw(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw_transactions, raw_weather, ev_enrollment_backbone from DuckDB."""
    print("[B] Loading raw tables from DuckDB ...")

    tx = con.execute("""
        SELECT
            "UserID", "Charging Post ID",
            "Location Information", "District Name",
            CAST("Order creation time" AS TIMESTAMP) AS order_ts,
            CAST("Start Time"          AS TIMESTAMP) AS start_ts,
            CAST("End Time"            AS TIMESTAMP) AS end_ts,
            "Transaction power/kwh"  AS kwh,
            "charging_duration_min",
            "location_group",
            "end_cause",
            "is_full_charge", "is_user_stop",
            "is_nonsystem_fault", "is_system_issue",
            "is_EV_fault", "is_other_fault",
            "is_abnormal"
        FROM raw_transactions
        WHERE "Order creation time" IS NOT NULL
    """).df()
    tx["order_ts"] = pd.to_datetime(tx["order_ts"])
    tx["start_ts"] = pd.to_datetime(tx["start_ts"])
    print(f"    raw_transactions: {len(tx):,} rows")

    weather = con.execute("""
        SELECT "District Name" AS district_name,
               STRPTIME(CAST("Date" AS VARCHAR), '%Y%m%d') AS date,
               "Temperature(℃)" AS temperature_c
        FROM raw_weather
    """).df()
    weather["date"] = pd.to_datetime(weather["date"])
    print(f"    raw_weather:      {len(weather):,} rows")

    backbone = con.execute("""
        SELECT UserID, first_session_date, last_session_date,
               total_sessions, location_group, district_name,
               first_session_month, kwh_first_4_weeks,
               sessions_first_4_weeks, event_time_weeks, delta, churn_date
        FROM ev_enrollment_backbone
    """).df()
    backbone["first_session_date"] = pd.to_datetime(backbone["first_session_date"])
    backbone["churn_date"]         = pd.to_datetime(backbone["churn_date"])
    print(f"    ev_enrollment_backbone: {len(backbone):,} users")

    return tx, weather, backbone


# ---------------------------------------------------------------------------
# TOU tier assignment on full transaction table
# ---------------------------------------------------------------------------

def enrich_tou(tx: pd.DataFrame) -> pd.DataFrame:
    print("[B] Assigning TOU tiers ...")
    tx = add_tou_tier_column(tx)
    return tx


# ---------------------------------------------------------------------------
# Weather weekly aggregation: avg temp per district per iso-week
# ---------------------------------------------------------------------------

def build_weekly_weather(weather: pd.DataFrame) -> pd.DataFrame:
    """Build district × iso-week average temperature lookup."""
    print("[B] Building weekly weather lookup ...")
    weather["iso_year"]  = weather["date"].dt.isocalendar().year.astype(int)
    weather["iso_week"]  = weather["date"].dt.isocalendar().week.astype(int)
    weekly_w = (
        weather
        .groupby(["district_name", "iso_year", "iso_week"], as_index=False)
        .agg(avg_temp_c=("temperature_c", "mean"))
    )
    print(f"    Weekly weather rows: {len(weekly_w):,}")
    return weekly_w


# ---------------------------------------------------------------------------
# Person-period panel construction
# ---------------------------------------------------------------------------

def _week_index(event_ts: pd.Series, origin_ts: pd.Timestamp) -> pd.Series:
    """Zero-based week index since origin (first session date)."""
    return ((event_ts - origin_ts).dt.days // 7).clip(lower=0)


def build_panel(
    tx: pd.DataFrame,
    backbone: pd.DataFrame,
    weekly_weather: pd.DataFrame,
    shared_cfg: dict,
) -> pd.DataFrame:
    """
    Construct the full person-period panel.

    Algorithm:
    1. For every user, determine their risk-set weeks: week 0 .. ceil(event_time_weeks)
    2. For each week, aggregate all sessions that fall in that week window
    3. Compute longitudinal features (recency, streak, cumulative)
    4. Join weather by district × calendar iso-week of that week's Monday
    5. Return one row per (UserID, week)
    """
    print("[B] Building person-period panel ...")
    cohort_end = pd.Timestamp(shared_cfg["cohort"]["cohort_end"])

    # Keep only cohort users
    cohort_users = set(backbone["UserID"])
    tx_cohort = tx[tx["UserID"].isin(cohort_users)].copy()

    # Add week-of-user index to each transaction
    user_origin = backbone.set_index("UserID")["first_session_date"]
    tx_cohort["origin"] = tx_cohort["UserID"].map(user_origin)
    tx_cohort["week"] = (
        (tx_cohort["order_ts"] - tx_cohort["origin"]).dt.days // 7
    ).clip(lower=0).astype(int)

    # Add iso-week calendar key for weather join
    tx_cohort["iso_year"] = tx_cohort["order_ts"].dt.isocalendar().year.astype(int)
    tx_cohort["iso_week"] = tx_cohort["order_ts"].dt.isocalendar().week.astype(int)

    # Add iso-week key from district for weather join
    tx_cohort["district_name_tx"] = tx_cohort["District Name"].str.strip()

    # ── Weekly session aggregation ──────────────────────────────────────────
    print("    Aggregating weekly session features ...")
    n_sess = tx_cohort["kwh"].notna().astype(int)  # noqa: F841 – just for count

    weekly_agg = (
        tx_cohort
        .groupby(["UserID", "week"], sort=False)
        .agg(
            n_sessions_week          = ("order_ts",         "count"),
            total_kwh_week           = ("kwh",              "sum"),
            avg_session_duration_min = ("charging_duration_min", "mean"),
            has_fault_week           = ("is_abnormal",      "max"),
            fault_rate_week          = ("is_abnormal",      "mean"),
            nonsystem_fault_rate_week= ("is_nonsystem_fault","mean"),
            system_issue_rate_week   = ("is_system_issue",  "mean"),
            ev_fault_rate_week       = ("is_EV_fault",      "mean"),
            other_fault_rate_week    = ("is_other_fault",   "mean"),
            is_user_stop_rate        = ("is_user_stop",     "mean"),
            last_session_ts          = ("order_ts",         "max"),
            # TOU: fraction in each tier (computed via counts below)
            n_peak                   = ("tou_tier",         lambda x: (x == "peak").sum()),
            n_super_peak             = ("tou_tier",         lambda x: (x == "super_peak").sum()),
            # iso-week representative (use max, same week)
            iso_year                 = ("iso_year",         "max"),
            iso_week                 = ("iso_week",         "max"),
            district_name_tx         = ("district_name_tx", "first"),
        )
        .reset_index()
    )

    weekly_agg["tou_peak_fraction"]       = weekly_agg["n_peak"]       / weekly_agg["n_sessions_week"]
    weekly_agg["tou_super_peak_fraction"] = weekly_agg["n_super_peak"] / weekly_agg["n_sessions_week"]
    weekly_agg["log_kwh"]                 = np.log1p(weekly_agg["total_kwh_week"])
    weekly_agg.drop(columns=["n_peak", "n_super_peak"], inplace=True)

    # ── Longitudinal trajectory features ────────────────────────────────────
    print("    Computing longitudinal features (recency, streak, cumulative) ...")
    weekly_agg = weekly_agg.sort_values(["UserID", "week"]).reset_index(drop=True)

    # recency: days since last session at the START of the next week
    # (i.e., the gap a model would "see" at the beginning of the following week)
    weekly_agg["week_start_next"] = (
        weekly_agg["UserID"].map(user_origin)
        + pd.to_timedelta(weekly_agg["week"] * 7 + 7, unit="D")
    )
    weekly_agg["recency"] = (
        weekly_agg["week_start_next"] - weekly_agg["last_session_ts"]
    ).dt.days.clip(lower=0)
    weekly_agg.drop(columns=["week_start_next", "last_session_ts"], inplace=True)

    # cumulative sessions (expanding sum within user)
    weekly_agg["cumulative_sessions"] = (
        weekly_agg.groupby("UserID")["n_sessions_week"].cumsum()
    )

    # avg_kwh_session: cumulative kWh / cumulative sessions
    weekly_agg["cumulative_kwh"] = (
        weekly_agg.groupby("UserID")["total_kwh_week"].cumsum()
    )
    weekly_agg["avg_kwh_session"] = (
        weekly_agg["cumulative_kwh"] / weekly_agg["cumulative_sessions"]
    ).round(4)
    weekly_agg.drop(columns=["cumulative_kwh"], inplace=True)

    # streak: consecutive weeks with ≥ 1 session
    # Reset to 0 when a week with 0 sessions appears — but the panel only has
    # weeks WITH sessions. We compute streak as the length of the current
    # consecutive run ending at each row.
    def _streak(df_user: pd.DataFrame) -> pd.Series:
        weeks = df_user["week"].values
        streak_vals = np.ones(len(weeks), dtype=np.int32)
        for i in range(1, len(weeks)):
            if weeks[i] == weeks[i - 1] + 1:
                streak_vals[i] = streak_vals[i - 1] + 1
            else:
                streak_vals[i] = 1
        return pd.Series(streak_vals, index=df_user.index)

    weekly_agg["streak"] = weekly_agg.groupby("UserID", group_keys=False).apply(
        lambda df: _streak(df), include_groups=False
    )

    # ── Expand to full risk-set weeks ───────────────────────────────────────
    # Each user's risk set runs from week 0 to floor(event_time_weeks).
    # Weeks with no sessions exist as rows with 0 activity.
    print("    Expanding to full risk-set weeks (including zero-session weeks) ...")

    user_max_week = backbone.set_index("UserID")["event_time_weeks"].apply(
        lambda t: max(0, int(np.floor(t)))
    )

    # Build skeleton: all (UserID, week) pairs in risk set
    records = []
    for uid, max_w in user_max_week.items():
        for w in range(0, max_w + 1):
            records.append((uid, w))
    skeleton = pd.DataFrame(records, columns=["UserID", "week"])

    # Left-join skeleton onto weekly_agg
    panel = skeleton.merge(weekly_agg, on=["UserID", "week"], how="left")

    # Fill zero-activity weeks
    zero_fill_cols = [
        "n_sessions_week", "total_kwh_week", "has_fault_week",
        "fault_rate_week", "nonsystem_fault_rate_week", "system_issue_rate_week",
        "ev_fault_rate_week", "other_fault_rate_week", "is_user_stop_rate",
        "tou_peak_fraction", "tou_super_peak_fraction", "log_kwh",
    ]
    for col in zero_fill_cols:
        if col in panel.columns:
            panel[col] = panel[col].fillna(0.0)

    # avg_session_duration_min: 0 when no sessions
    panel["avg_session_duration_min"] = panel["avg_session_duration_min"].fillna(0.0)

    # streak: 0 on inactive weeks
    panel["streak"] = panel["streak"].fillna(0).astype(int)

    # cumulative_sessions / avg_kwh_session: forward-fill within user
    panel = panel.sort_values(["UserID", "week"])
    for col in ["cumulative_sessions", "avg_kwh_session"]:
        panel[col] = (
            panel.groupby("UserID")[col]
            .transform(lambda s: s.ffill().fillna(0))
        )

    # recency: on inactive weeks, recency = days since last activity
    # Recompute from cumulative perspective: find last active week, then gap in days
    # (simpler: ffill last_session_ts placeholder — we don't have it post-merge)
    # Use streak reset as proxy: if streak==0, recency = 7 * (week - last_active_week + 1)
    # Forward-fill recency from last active row, then add 7 days per inactive week
    def _fix_recency(df_user: pd.DataFrame) -> pd.Series:
        recency = df_user["recency"].copy()
        last_known = np.nan
        last_week = -1
        for idx in df_user.index:
            w = df_user.loc[idx, "week"]
            if not np.isnan(df_user.loc[idx, "recency"]) and df_user.loc[idx, "n_sessions_week"] > 0:
                last_known = df_user.loc[idx, "recency"]
                last_week = w
            elif last_week >= 0:
                delta_w = w - last_week
                recency.loc[idx] = last_known + delta_w * 7
            else:
                recency.loc[idx] = (w + 1) * 7  # before any session
        return recency

    panel["recency"] = panel.groupby("UserID", group_keys=False).apply(
        lambda df: _fix_recency(df), include_groups=False
    )

    # ── Weather join ─────────────────────────────────────────────────────────
    print("    Joining weather features ...")

    # For each user × week, derive the calendar week (iso) from first_session_date + week*7
    user_origin_full = backbone.set_index("UserID")["first_session_date"]
    panel["_week_date"] = (
        panel["UserID"].map(user_origin_full)
        + pd.to_timedelta(panel["week"] * 7, unit="D")
    )
    panel["_iso_year"] = panel["_week_date"].dt.isocalendar().year.astype(int)
    panel["_iso_week"] = panel["_week_date"].dt.isocalendar().week.astype(int)

    # Use user's district_name from backbone (consistent, not tx-level)
    user_district = backbone.set_index("UserID")["district_name"]
    panel["_district"] = panel["UserID"].map(user_district)

    panel = panel.merge(
        weekly_weather.rename(columns={
            "district_name": "_district",
            "iso_year": "_iso_year",
            "iso_week": "_iso_week",
            "avg_temp_c": "avg_temp_week",
        }),
        on=["_district", "_iso_year", "_iso_week"],
        how="left",
    )
    panel.drop(columns=["_week_date", "_iso_year", "_iso_week", "_district",
                        "iso_year", "iso_week", "district_name_tx"], inplace=True,
               errors="ignore")

    # Fill any missing weather (e.g., boundary weeks without weather data)
    panel["avg_temp_week"] = panel["avg_temp_week"].fillna(panel["avg_temp_week"].median())

    # ── Survival outcome columns ─────────────────────────────────────────────
    # Join backbone columns needed for person-period modelling
    outcome_cols = backbone[["UserID", "location_group", "district_name",
                             "first_session_month", "event_time_weeks", "delta"]]
    panel = panel.merge(outcome_cols, on="UserID", how="left")

    # Person-period outcome: churn indicator at this week
    # event_week = floor(event_time_weeks)
    panel["event_week"] = panel["event_time_weeks"].apply(lambda t: max(0, int(np.floor(t))))
    panel["event_at_week"] = (
        (panel["delta"] == 1) & (panel["week"] == panel["event_week"])
    ).astype(int)

    # Sort final panel
    panel = panel.sort_values(["UserID", "week"]).reset_index(drop=True)

    # ── v2: Lag-1, delta, and rolling 4-week features ───────────────────────
    print("    Computing lag, delta, and rolling features (v2) ...")
    grp = panel.groupby("UserID", sort=False)

    # Lag-1: previous week's snapshot value (0 for first week per user)
    for src, dst in [
        ("n_sessions_week",  "lag1_n_sessions"),
        ("total_kwh_week",   "lag1_total_kwh"),
        ("fault_rate_week",  "lag1_fault_rate"),
        ("recency",          "lag1_recency"),
        ("avg_kwh_session",  "lag1_avg_kwh_session"),
        ("is_user_stop_rate","lag1_user_stop_rate"),
    ]:
        panel[dst] = grp[src].shift(1).fillna(0.0)

    # Delta: trend = current - lag-1 (0 for first row per user)
    for src, lag, dst in [
        ("n_sessions_week", "lag1_n_sessions", "delta_n_sessions"),
        ("total_kwh_week",  "lag1_total_kwh",  "delta_total_kwh"),
        ("fault_rate_week", "lag1_fault_rate", "delta_fault_rate"),
        ("recency",         "lag1_recency",    "delta_recency"),
    ]:
        panel[dst] = (panel[src] - panel[lag]).fillna(0.0)

    # Rolling 4-week trailing mean / std (min 1 observation)
    for src, dst in [
        ("n_sessions_week", "roll4w_mean_n_sessions"),
        ("total_kwh_week",  "roll4w_mean_kwh"),
        ("fault_rate_week", "roll4w_mean_fault_rate"),
    ]:
        panel[dst] = grp[src].transform(
            lambda s: s.rolling(4, min_periods=1).mean()
        )
    panel["roll4w_std_n_sessions"] = grp["n_sessions_week"].transform(
        lambda s: s.rolling(4, min_periods=1).std().fillna(0.0)
    )

    # weeks_since_enroll: alias — week is already 0-indexed from first session
    panel["weeks_since_enroll"] = panel["week"]

    print(f"    Panel shape: {panel.shape}  ({panel['UserID'].nunique():,} users × weeks)")
    print(f"    Memory: {panel.memory_usage(deep=True).sum() / 1e6:.1f} MB")

    return panel


# ---------------------------------------------------------------------------
# Competing-risk event coding (δ_cr)
# ---------------------------------------------------------------------------

def build_competing_risk_indicator(
    tx: pd.DataFrame,
    backbone: pd.DataFrame,
    shared_cfg: dict,
) -> pd.Series:
    """
    For each churned user, determine whether churn was volitional (δ_cr=1)
    or structural (δ_cr=2) based on dominant end_cause in the last active week
    before the churn gap.

    Volitional: is_user_stop dominates (most common end_cause in last week)
    Structural: is_EV_fault or is_nonsystem_fault dominates
    Censored  : δ_cr = 0

    Returns a Series indexed by UserID.
    """
    print("[B] Computing competing-risk delta (δ_cr) ...")

    churn_gap = int(shared_cfg["churn"]["churn_gap_days"])
    churned = backbone[backbone["delta"] == 1][["UserID", "churn_date"]].copy()
    churned["churn_date"] = pd.to_datetime(churned["churn_date"])

    # Get session in the week before the churn gap starts
    tx_merged = tx.merge(churned, on="UserID", how="inner")
    tx_merged["order_ts"] = pd.to_datetime(tx_merged["order_ts"])

    # Window: sessions within 7 days before churn_date
    window_start = tx_merged["churn_date"] - pd.Timedelta(days=7)
    mask = (
        (tx_merged["order_ts"] >= window_start) &
        (tx_merged["order_ts"] <= tx_merged["churn_date"])
    )
    last_week_sessions = tx_merged[mask].copy()

    if len(last_week_sessions) == 0:
        # Fall back to all sessions in last 30 days
        window_start = tx_merged["churn_date"] - pd.Timedelta(days=30)
        mask = (
            (tx_merged["order_ts"] >= window_start) &
            (tx_merged["order_ts"] <= tx_merged["churn_date"])
        )
        last_week_sessions = tx_merged[mask].copy()

    def _dominant_cause(df_user: pd.DataFrame) -> int:
        n = len(df_user)
        if n == 0:
            return 1  # default: volitional if no data
        user_stop = df_user["is_user_stop"].sum()
        structural = (df_user["is_EV_fault"].sum() + df_user["is_nonsystem_fault"].sum())
        if structural > user_stop:
            return 2
        return 1

    delta_cr_churned = (
        last_week_sessions
        .groupby("UserID")
        .apply(_dominant_cause, include_groups=False)
        .rename("delta_cr")
    )

    # Build full series: 0 for censored, 1/2 for churned
    delta_cr = pd.Series(0, index=backbone["UserID"], name="delta_cr", dtype=int)
    delta_cr.index = backbone["UserID"]

    for uid, val in delta_cr_churned.items():
        if uid in delta_cr.index:
            delta_cr.loc[uid] = val

    n1 = (delta_cr == 1).sum()
    n2 = (delta_cr == 2).sum()
    n0 = (delta_cr == 0).sum()
    print(f"    δ_cr=0 (censored): {n0:,}  |  δ_cr=1 (volitional): {n1:,}  |  δ_cr=2 (structural): {n2:,}")

    return delta_cr


# ---------------------------------------------------------------------------
# Enrollment static table
# ---------------------------------------------------------------------------

def build_enrollment_static(
    backbone: pd.DataFrame,
    tx: pd.DataFrame,
    weather: pd.DataFrame,
    delta_cr: pd.Series,
    shared_cfg: dict,
    modeling_cfg: dict,
) -> pd.DataFrame:
    """
    Build enrollment-level static feature table.
    One row per user with:
      - static features
      - early-window aggregates (incl. avg_temp_first_4_weeks)
      - survival outcome (delta, event_time_weeks)
      - competing-risk indicator (delta_cr)
    """
    print("[B] Building enrollment static table ...")

    early_window_weeks = int(modeling_cfg["benchmark"]["early_window_weeks"])
    cohort_end = pd.Timestamp(shared_cfg["cohort"]["cohort_end"])

    static = backbone.copy()
    static["delta_cr"] = static["UserID"].map(delta_cr).fillna(0).astype(int)

    # ── avg_temp_first_4_weeks ───────────────────────────────────────────────
    # Join daily weather for each user's district over first 4 weeks
    cohort_users = backbone[["UserID", "first_session_date", "district_name"]].copy()
    cohort_users["first_session_date"] = pd.to_datetime(cohort_users["first_session_date"])
    cohort_users["cutoff"] = cohort_users["first_session_date"] + pd.Timedelta(weeks=early_window_weeks)

    weather["date"] = pd.to_datetime(weather["date"])

    # Cross-join via merge + filter
    early_weather = cohort_users.merge(
        weather.rename(columns={"district_name": "district_name", "date": "date"}),
        left_on="district_name",
        right_on="district_name",
        how="left",
    )
    early_mask = (
        (early_weather["date"] >= early_weather["first_session_date"]) &
        (early_weather["date"] <  early_weather["cutoff"])
    )
    avg_temp_early = (
        early_weather[early_mask]
        .groupby("UserID")["temperature_c"]
        .mean()
        .round(2)
        .rename("avg_temp_first_4_weeks")
    )
    static = static.merge(avg_temp_early, on="UserID", how="left")
    static["avg_temp_first_4_weeks"] = static["avg_temp_first_4_weeks"].fillna(
        static["avg_temp_first_4_weeks"].median()
    )

    # ── fault_rate_first_4_weeks, is_user_stop_rate_first_4_weeks ────────────
    cohort_users2 = backbone[["UserID", "first_session_date"]].copy()
    cohort_users2["first_session_date"] = pd.to_datetime(cohort_users2["first_session_date"])
    cohort_users2["cutoff"] = cohort_users2["first_session_date"] + pd.Timedelta(weeks=early_window_weeks)

    tx_with_cutoff = tx.merge(cohort_users2, on="UserID", how="inner")
    tx_with_cutoff["order_ts"] = pd.to_datetime(tx_with_cutoff["order_ts"])
    early_tx_mask = (
        (tx_with_cutoff["order_ts"] >= tx_with_cutoff["first_session_date"]) &
        (tx_with_cutoff["order_ts"] <  tx_with_cutoff["cutoff"])
    )
    early_agg2 = (
        tx_with_cutoff[early_tx_mask]
        .groupby("UserID")
        .agg(
            fault_rate_first_4_weeks         = ("is_abnormal",   "mean"),
            is_user_stop_rate_first_4_weeks  = ("is_user_stop",  "mean"),
        )
        .round(4)
        .reset_index()
    )
    static = static.merge(early_agg2, on="UserID", how="left")
    for col in ["fault_rate_first_4_weeks", "is_user_stop_rate_first_4_weeks"]:
        static[col] = static[col].fillna(0.0)

    # ── Final column order ────────────────────────────────────────────────────
    cols = [
        "UserID",
        "location_group",
        "district_name",
        "first_session_month",
        "kwh_first_4_weeks",
        "sessions_first_4_weeks",
        "avg_temp_first_4_weeks",
        "fault_rate_first_4_weeks",
        "is_user_stop_rate_first_4_weeks",
        "total_sessions",
        "first_session_date",
        "last_session_date",
        "event_time_weeks",
        "delta",
        "delta_cr",
    ]
    static = static[[c for c in cols if c in static.columns]]

    print(f"    Enrollment static table: {static.shape[0]:,} users × {static.shape[1]} features")
    print(f"    delta_cr distribution: " +
          "  ".join(f"δ_cr={v}: {(static['delta_cr']==v).sum():,}" for v in [0, 1, 2]))

    return static


# ---------------------------------------------------------------------------
# Materialise to DuckDB
# ---------------------------------------------------------------------------

def materialise(
    con: duckdb.DuckDBPyConnection,
    panel: pd.DataFrame,
    static: pd.DataFrame,
    shared_cfg: dict,
) -> None:
    paths = shared_cfg["paths"]
    data_dir = ROOT / paths["output_dir"] / paths["data_output_subdir"]
    data_dir.mkdir(parents=True, exist_ok=True)

    print("[B] Materialising to DuckDB ...")
    for tbl_name, df in [("ev_panel_weekly", panel), ("ev_enrollment_static", static)]:
        con.execute(f"DROP TABLE IF EXISTS {tbl_name}")
        con.register("_tmp", df)
        con.execute(f"CREATE TABLE {tbl_name} AS SELECT * FROM _tmp")
        con.unregister("_tmp")
        n = con.execute(f"SELECT COUNT(*) FROM {tbl_name}").fetchone()[0]
        print(f"    {tbl_name:<25} {n:>10,} rows")

    print("[B] Exporting CSVs ...")
    panel_path  = data_dir / "ev_panel_weekly.csv"
    static_path = data_dir / "ev_enrollment_static.csv"
    panel.to_csv(panel_path,  index=False)
    static.to_csv(static_path, index=False)
    print(f"    {panel_path}")
    print(f"    {static_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("ev_bench_B_feature_engineering.py — Stage B: Feature Engineering")
    print("=" * 70)

    shared_cfg, modeling_cfg = load_configs()
    con = open_db(shared_cfg)

    # ── Load raw tables
    tx, weather_raw, backbone = load_raw(con)

    # ── TOU tier enrichment
    tx = enrich_tou(tx)

    # ── Weekly weather lookup
    weekly_weather = build_weekly_weather(weather_raw)

    # ── Person-period panel
    panel = build_panel(tx, backbone, weekly_weather, shared_cfg)

    # ── Competing-risk indicator
    delta_cr = build_competing_risk_indicator(tx, backbone, shared_cfg)

    # ── Enrollment static table
    static = build_enrollment_static(
        backbone, tx, weather_raw, delta_cr, shared_cfg, modeling_cfg
    )

    # ── v2: Enrollment anchor features in panel ─────────────────────────────
    # Join 5 enrollment-level summaries into every panel row so that Família A
    # models have the same "who is this user at baseline" context as Família B.
    print("[B] Joining enrollment anchor into panel (v2) ...")
    anchor_cols = ["UserID", "kwh_first_4_weeks", "sessions_first_4_weeks",
                   "avg_temp_first_4_weeks", "fault_rate_first_4_weeks",
                   "is_user_stop_rate_first_4_weeks"]
    avail_anchor = [c for c in anchor_cols if c in static.columns]
    panel = panel.merge(static[avail_anchor], on="UserID", how="left")
    print(f"    Panel after anchor join: {panel.shape[0]:,} rows × {panel.shape[1]} cols")

    # ── Materialise to DuckDB + CSV
    materialise(con, panel, static, shared_cfg)

    con.close()

    print()
    print("=" * 70)
    print("[B] Stage B complete.")
    print(f"    Panel:  outputs_ev/data/ev_panel_weekly.csv")
    print(f"    Static: outputs_ev/data/ev_enrollment_static.csv")
    print("=" * 70)


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
