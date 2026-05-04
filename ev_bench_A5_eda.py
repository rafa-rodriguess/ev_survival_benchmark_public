#!/usr/bin/env python3
"""
ev_bench_A5_eda.py — Stage A.5: Pre-Modeling EDA and Design-Decision Gates.

MUST run after ev_bench_A_foundation.py and before ev_bench_B_feature_engineering.py.

Seven analyses:
  1. Inter-session gap distribution → finalises churn_gap_days, computes revisit rate
  2. Kaplan-Meier by location_group + log-rank test
  3. KM global cure fraction detection → gates D17
  4. COVID stationarity test (weekly volume + Chow breakpoint test)
  5. Univariate C-index ranking of candidate features
  6. Kendall correlation matrix of weekly-level features
  7. Event rate and censoring summary by location_group and district_name

Output contract:
  outputs_ev/eda/gap_distribution.png
  outputs_ev/eda/km_by_location_group.png
  outputs_ev/eda/km_global_cure_fraction.png
  outputs_ev/eda/weekly_volume_covid.png
  outputs_ev/eda/univariate_cindex_ranking.csv
  outputs_ev/eda/kendall_correlation_heatmap.png
  outputs_ev/eda/eda_summary.json         ← consumed by ev_bench_D_17_cure_mixture.py
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from ev_exec_log import log_exec
SCRIPT_NAME = Path(__file__).name

matplotlib.use("Agg")  # non-interactive backend — safe for headless execution

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        print("ERROR: tomllib (Python ≥ 3.11) or tomli required. pip install tomli")
        sys.exit(1)

try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test, multivariate_logrank_test
    from lifelines.utils import concordance_index
except ImportError:
    print("ERROR: lifelines required. pip install lifelines")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
SHARED_CFG_PATH = ROOT / "benchmark_shared_config_ev.toml"
MODELING_CFG_PATH = ROOT / "benchmark_modeling_contract_ev.toml"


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
        print(f"ERROR: DuckDB not found at {db_path}. Run ev_bench_A_foundation.py first.")
        sys.exit(1)
    return duckdb.connect(str(db_path))


def eda_dir(shared_cfg: dict) -> Path:
    return ROOT / shared_cfg["paths"]["output_dir"] / "eda"


# ---------------------------------------------------------------------------
# Analysis 1 — Inter-session gap distribution
# ---------------------------------------------------------------------------

def analysis_gap_distribution(
    con: duckdb.DuckDBPyConnection,
    cfg: dict,
    out_dir: Path,
) -> dict:
    """
    Compute per-user inter-session gaps; plot empirical CDF; estimate revisit rate.
    A revisit is when a user returns after a gap > churn_gap_days (absorbing event candidate).
    """
    print("\n[A5-1] Inter-session gap distribution ...")
    churn_gap = int(cfg["churn"]["churn_gap_days"])
    sensitivity_gaps = cfg["churn"].get("churn_gap_sensitivity_days", [60, 90, 120])

    # Compute consecutive session gaps from raw_transactions
    sql = """
        SELECT
            UserID,
            CAST("Order creation time" AS TIMESTAMP) AS ts
        FROM raw_transactions
        WHERE "Order creation time" IS NOT NULL
        ORDER BY UserID, ts
    """
    sessions = con.execute(sql).df()
    sessions["ts"] = pd.to_datetime(sessions["ts"])
    sessions = sessions.sort_values(["UserID", "ts"])
    sessions["prev_ts"] = sessions.groupby("UserID")["ts"].shift(1)
    sessions["gap_days"] = (sessions["ts"] - sessions["prev_ts"]).dt.days
    gaps = sessions["gap_days"].dropna()

    # Revisit: user has a gap > churn_gap BUT then has another session
    after_gap = sessions.loc[sessions["gap_days"] > churn_gap, "UserID"].unique()
    after_gap_set = set(after_gap)
    # Confirm they have a session AFTER the gap (i.e., the shift-1 gives them a next ts)
    # Since we drop prev_ts=NaN, all gap_days rows have a "current" session after the gap
    total_users = sessions["UserID"].nunique()
    revisit_rate = len(after_gap_set) / total_users if total_users > 0 else 0.0

    # Quantiles
    quantiles = {}
    for q_days in sensitivity_gaps + [180]:
        pct = float((gaps <= q_days).mean() * 100)
        quantiles[f"pct_gaps_le_{q_days}d"] = round(pct, 2)

    print(f"    Total inter-session gaps: {len(gaps):,}")
    print(f"    Revisit rate (gap > {churn_gap}d then return): {revisit_rate:.1%}  ({len(after_gap_set):,} users)")
    for k, v in quantiles.items():
        print(f"    {k}: {v}%")

    # Plot: empirical CDF of gaps up to 365 days
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.sort(gaps.values)
    x = x[x <= 365]
    y = np.arange(1, len(x) + 1) / len(gaps)
    ax.plot(x, y, lw=1.5, color="#1f77b4", label="Empirical CDF")

    colours = ["#d62728", "#ff7f0e", "#2ca02c", "#9467bd"]
    for c, d in zip(colours, sorted(set(sensitivity_gaps + [180]))):
        pct_val = float((gaps <= d).mean())
        ax.axvline(d, color=c, linestyle="--", lw=1.2, label=f"{d}d  ({pct_val:.1%})")

    ax.set_xlabel("Gap between consecutive sessions (days)", fontsize=11)
    ax.set_ylabel("Empirical CDF", fontsize=11)
    ax.set_title("Inter-session gap distribution (EV charging users)", fontsize=12)
    ax.legend(fontsize=9)
    ax.set_xlim(0, 365)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = out_dir / "gap_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"    Saved: {out_path.name}")

    return {
        "revisit_rate": round(revisit_rate, 4),
        "n_revisit_users": len(after_gap_set),
        "total_users": int(total_users),
        "gap_quantiles": quantiles,
        "churn_gap_days_used": churn_gap,
    }


# ---------------------------------------------------------------------------
# Analysis 2 — Kaplan-Meier by location_group + log-rank
# ---------------------------------------------------------------------------

def analysis_km_by_group(
    con: duckdb.DuckDBPyConnection,
    out_dir: Path,
) -> dict:
    """Estimate KM survival curves per location_group; run multivariate log-rank test."""
    print("\n[A5-2] Kaplan-Meier by location_group ...")

    bb = con.execute(
        "SELECT event_time_weeks, delta, location_group FROM ev_enrollment_backbone"
    ).df()

    # Filter users with event_time_weeks > 0 (single-session users would be T=0)
    bb_valid = bb[bb["event_time_weeks"] > 0].copy()
    n_dropped = len(bb) - len(bb_valid)
    if n_dropped > 0:
        print(f"    ⚠  {n_dropped:,} users with event_time_weeks=0 excluded from KM (single-session)")

    groups = sorted(bb_valid["location_group"].unique())
    colours = plt.cm.tab10(np.linspace(0, 0.8, len(groups)))

    fig, ax = plt.subplots(figsize=(10, 6))
    lr_durations, lr_events, lr_groups = [], [], []

    for grp, col in zip(groups, colours):
        mask = bb_valid["location_group"] == grp
        sub = bb_valid[mask]
        kmf = KaplanMeierFitter()
        kmf.fit(sub["event_time_weeks"], sub["delta"], label=f"{grp} (n={len(sub):,})")
        kmf.plot_survival_function(ax=ax, ci_show=False, color=col)
        lr_durations.extend(sub["event_time_weeks"].tolist())
        lr_events.extend(sub["delta"].tolist())
        lr_groups.extend([grp] * len(sub))

    # Multivariate log-rank
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr_result = multivariate_logrank_test(lr_durations, lr_groups, lr_events)
    lr_pval = float(lr_result.p_value)
    lr_stat = float(lr_result.test_statistic)

    ax.set_title(
        f"KM survival by location_group\n(log-rank χ²={lr_stat:.1f}, p={lr_pval:.2e})",
        fontsize=12,
    )
    ax.set_xlabel("Weeks since first session", fontsize=11)
    ax.set_ylabel("S(t) — P(not churned)", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = out_dir / "km_by_location_group.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"    Log-rank p-value: {lr_pval:.2e}  (stat={lr_stat:.1f})")
    print(f"    Saved: {out_path.name}")

    return {
        "logrank_stat": round(lr_stat, 4),
        "logrank_pval": round(lr_pval, 6),
        "logrank_significant": bool(lr_pval < 0.05),
        "n_valid_users": int(len(bb_valid)),
        "n_zero_time_excluded": int(n_dropped),
    }


# ---------------------------------------------------------------------------
# Analysis 3 — KM cure fraction detection
# ---------------------------------------------------------------------------

def analysis_cure_fraction(
    con: duckdb.DuckDBPyConnection,
    cfg_eda: dict,
    out_dir: Path,
) -> dict:
    """
    Fit global KM; estimate cure fraction from right-tail plateau.
    Gates D17 (cure mixture model).
    """
    print("\n[A5-3] KM cure fraction detection ...")

    bb = con.execute(
        "SELECT event_time_weeks, delta FROM ev_enrollment_backbone WHERE event_time_weeks > 0"
    ).df()

    threshold = float(cfg_eda.get("cure_fraction_min_threshold", 0.05))

    kmf = KaplanMeierFitter()
    kmf.fit(bb["event_time_weeks"], bb["delta"], label="Global KM")

    # Plateau estimate: KM value at the latest observed time
    km_table = kmf.survival_function_
    km_plateau = float(km_table.iloc[-1].values[0])
    # Also check the 90th percentile of event times for a more stable estimate
    t90 = float(bb["event_time_weeks"].quantile(0.90))
    km_at_t90 = float(kmf.predict(t90))

    activate_d17 = km_plateau >= threshold

    fig, ax = plt.subplots(figsize=(9, 5))
    kmf.plot_survival_function(ax=ax, ci_show=True, color="#1f77b4")
    ax.axhline(km_plateau, color="#d62728", linestyle="--", lw=1.2,
               label=f"Plateau ≈ {km_plateau:.3f}")
    ax.axhline(threshold, color="#ff7f0e", linestyle=":", lw=1.2,
               label=f"Cure gate threshold = {threshold:.2f}")
    ax.set_title(
        f"Global KM — cure fraction detection\n"
        f"Plateau~{km_plateau:.3f}  |  cure gate threshold = {threshold:.2f}",
        fontsize=12,
    )
    ax.set_xlabel("Weeks since first session", fontsize=11)
    ax.set_ylabel("S(t) — P(not churned)", fontsize=11)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = out_dir / "km_global_cure_fraction.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"    KM plateau (S at t_max): {km_plateau:.4f}")
    print(f"    KM at 90th pct time ({t90:.1f}w): {km_at_t90:.4f}")
    print(f"    Cure gate threshold: {threshold}")
    print(f"    D17 activated: {activate_d17}")
    print(f"    Saved: {out_path.name}")

    return {
        "km_plateau": round(km_plateau, 4),
        "km_at_t90": round(km_at_t90, 4),
        "cure_fraction_estimate": round(km_plateau, 4),
        "cure_gate_threshold": threshold,
        "d17_activated": activate_d17,
    }


# ---------------------------------------------------------------------------
# Analysis 4 — COVID stationarity test
# ---------------------------------------------------------------------------

def analysis_covid_stationarity(
    con: duckdb.DuckDBPyConnection,
    cfg_eda: dict,
    out_dir: Path,
) -> dict:
    """
    Plot weekly session volume; run Chow structural-break test at COVID breakpoint date.
    Chow test: compare RSS of full model vs two separate OLS regressions (time trend).
    """
    print("\n[A5-4] COVID stationarity test ...")

    breakpoint_date = pd.Timestamp(cfg_eda.get("covid_breakpoint_date", "2020-01-23"))
    chow_alpha = float(cfg_eda.get("covid_chow_alpha", 0.05))

    sql = """
        SELECT
            DATE_TRUNC('week', CAST("Order creation time" AS TIMESTAMP)) AS week_start,
            COUNT(*) AS n_sessions
        FROM raw_transactions
        WHERE "Order creation time" IS NOT NULL
        GROUP BY week_start
        ORDER BY week_start
    """
    weekly = con.execute(sql).df()
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])
    weekly = weekly.sort_values("week_start").reset_index(drop=True)
    weekly["t"] = np.arange(len(weekly))

    bp_idx = int((weekly["week_start"] < breakpoint_date).sum())
    breakpoint_actual = weekly.loc[bp_idx, "week_start"] if bp_idx < len(weekly) else weekly["week_start"].iloc[-1]

    # Chow test via F-statistic
    # Pooled OLS: n_sessions ~ t
    Y = weekly["n_sessions"].values
    X = np.column_stack([np.ones(len(Y)), weekly["t"].values])
    beta_full, rss_full, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    if rss_full.size == 0:
        rss_full = float(np.sum((Y - X @ beta_full) ** 2))
    else:
        rss_full = float(rss_full[0])

    pre = weekly.iloc[:bp_idx]
    post = weekly.iloc[bp_idx:]

    def _ols_rss(df_sub: pd.DataFrame) -> float:
        if len(df_sub) < 2:
            return 0.0
        y = df_sub["n_sessions"].values
        x = np.column_stack([np.ones(len(y)), df_sub["t"].values])
        b, r, _, _ = np.linalg.lstsq(x, y, rcond=None)
        if r.size == 0:
            r = float(np.sum((y - x @ b) ** 2))
        else:
            r = float(r[0])
        return r

    rss_pre = _ols_rss(pre)
    rss_post = _ols_rss(post)
    rss_restricted = rss_pre + rss_post
    k = 2  # intercept + slope
    n = len(weekly)

    if rss_restricted > 0 and n > 2 * k:
        f_stat = ((rss_full - rss_restricted) / k) / (rss_restricted / (n - 2 * k))
        chow_pval = float(1 - stats.f.cdf(f_stat, k, n - 2 * k))
    else:
        f_stat = 0.0
        chow_pval = 1.0

    chow_significant = chow_pval < chow_alpha

    # Plot
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(weekly["week_start"], weekly["n_sessions"], width=5,
           color="#1f77b4", alpha=0.7, label="Weekly sessions")
    ax.axvline(breakpoint_actual, color="#d62728", lw=1.8, linestyle="--",
               label=f"COVID breakpoint ({breakpoint_date.date()})")
    ax.axvline(pd.Timestamp("2020-01-23"), color="#ff7f0e", lw=1.0, linestyle=":",
               label="2020-01-23 lockdown announcement")

    ax.set_title(
        f"Weekly session volume — COVID stationarity\n"
        f"Chow F={f_stat:.2f}, p={chow_pval:.2e}  (significant: {chow_significant})",
        fontsize=12,
    )
    ax.set_xlabel("Week", fontsize=11)
    ax.set_ylabel("Sessions", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = out_dir / "weekly_volume_covid.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"    Breakpoint date: {breakpoint_date.date()}")
    print(f"    Chow F-stat: {f_stat:.2f}   p-value: {chow_pval:.2e}")
    print(f"    Structural break detected: {chow_significant}")
    print(f"    Saved: {out_path.name}")

    return {
        "breakpoint_date": str(breakpoint_date.date()),
        "chow_f_stat": round(f_stat, 4),
        "chow_pval": round(chow_pval, 6),
        "chow_significant": chow_significant,
        "covid_is_structural_break": chow_significant,
    }


# ---------------------------------------------------------------------------
# Analysis 5 — Univariate C-index ranking
# ---------------------------------------------------------------------------

def analysis_univariate_cindex(
    con: duckdb.DuckDBPyConnection,
    modeling_cfg: dict,
    out_dir: Path,
) -> dict:
    """
    Compute univariate C-index for static/enrollment features in the backbone.
    Full panel features will be ranked in Stage B when the panel is available.
    """
    print("\n[A5-5] Univariate C-index ranking (enrollment features) ...")

    bb = con.execute(
        """SELECT event_time_weeks, delta, total_sessions,
                  kwh_first_4_weeks, sessions_first_4_weeks,
                  first_session_month
           FROM ev_enrollment_backbone
           WHERE event_time_weeks > 0"""
    ).df()

    T = bb["event_time_weeks"].values
    E = bb["delta"].values.astype(bool)

    candidates = {
        "total_sessions":          bb["total_sessions"].values,
        "kwh_first_4_weeks":       bb["kwh_first_4_weeks"].values,
        "sessions_first_4_weeks":  bb["sessions_first_4_weeks"].values,
        "first_session_month":     bb["first_session_month"].values,
        "neg_total_sessions":      -bb["total_sessions"].values,
    }

    rows = []
    for feat_name, vals in candidates.items():
        if np.std(vals) < 1e-10:
            c = 0.5
        else:
            # concordance_index: higher prediction → lower risk (handles direction)
            c = concordance_index(T, vals, E)
            if c < 0.5:
                c = 1.0 - c
        rows.append({"feature": feat_name, "c_index": round(c, 4)})

    rows = sorted(rows, key=lambda x: x["c_index"], reverse=True)
    df_rank = pd.DataFrame(rows)
    out_csv = out_dir / "univariate_cindex_ranking.csv"
    df_rank.to_csv(out_csv, index=False)

    for _, r in df_rank.iterrows():
        print(f"    {r.feature:<35}  C-index = {r.c_index:.4f}")
    print(f"    Saved: {out_csv.name}")

    return {
        "top_feature": str(rows[0]["feature"]) if rows else None,
        "top_cindex": float(rows[0]["c_index"]) if rows else None,
        "feature_rankings": rows,
    }


# ---------------------------------------------------------------------------
# Analysis 6 — Kendall correlation matrix
# ---------------------------------------------------------------------------

def analysis_kendall_correlation(
    con: duckdb.DuckDBPyConnection,
    cfg_eda: dict,
    out_dir: Path,
) -> dict:
    """
    Compute pairwise Kendall τ correlation between enrollment numeric features.
    Full temporal feature correlations will be run in Stage B.
    """
    print("\n[A5-6] Kendall correlation matrix (enrollment numeric features) ...")

    threshold = float(cfg_eda.get("kendall_multicollinearity_threshold", 0.70))

    bb = con.execute(
        """SELECT total_sessions, kwh_first_4_weeks,
                  sessions_first_4_weeks, first_session_month
           FROM ev_enrollment_backbone
           WHERE event_time_weeks > 0"""
    ).df()

    # Subsample for speed (Kendall is O(n²))
    if len(bb) > 10_000:
        bb_sample = bb.sample(n=10_000, random_state=42)
        print(f"    Subsampled to 10,000 rows for Kendall (n={len(bb):,})")
    else:
        bb_sample = bb

    feats = ["total_sessions", "kwh_first_4_weeks", "sessions_first_4_weeks", "first_session_month"]
    n = len(feats)
    tau_matrix = np.eye(n)

    for i in range(n):
        for j in range(i + 1, n):
            tau, _ = stats.kendalltau(bb_sample[feats[i]], bb_sample[feats[j]])
            tau_matrix[i, j] = tau
            tau_matrix[j, i] = tau

    df_tau = pd.DataFrame(tau_matrix, index=feats, columns=feats)

    # Heatmap
    try:
        import seaborn as sns
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(
            df_tau,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            ax=ax,
            linewidths=0.5,
        )
        ax.set_title(f"Kendall τ — enrollment features\n(|τ| > {threshold} = multicollinearity flag)", fontsize=11)
    except ImportError:
        # seaborn not installed — plain imshow
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(tau_matrix, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(feats, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(feats, fontsize=9)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{tau_matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)
        plt.colorbar(im, ax=ax)
        ax.set_title(f"Kendall τ — enrollment features  (|τ|>{threshold} = multicollinear)", fontsize=10)

    fig.tight_layout()
    out_path = out_dir / "kendall_correlation_heatmap.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    # Flag multicollinear pairs
    flagged = []
    for i in range(n):
        for j in range(i + 1, n):
            if abs(tau_matrix[i, j]) >= threshold:
                flagged.append({
                    "feature_a": feats[i],
                    "feature_b": feats[j],
                    "kendall_tau": round(float(tau_matrix[i, j]), 4),
                })
                print(f"    ⚠  |τ|={abs(tau_matrix[i,j]):.2f}  {feats[i]}  ×  {feats[j]}  — multicollinearity flag")

    if not flagged:
        print(f"    No pairs with |τ| ≥ {threshold}")
    print(f"    Saved: {out_path.name}")

    return {
        "kendall_threshold": threshold,
        "multicollinear_pairs": flagged,
        "n_flagged": len(flagged),
    }


# ---------------------------------------------------------------------------
# Analysis 7 — Event rate and censoring summary
# ---------------------------------------------------------------------------

def analysis_event_summary(
    con: duckdb.DuckDBPyConnection,
    out_dir: Path,
) -> dict:
    """Churn rate, censoring fraction, median survival by location_group and district."""
    print("\n[A5-7] Event rate and censoring summary ...")

    overall = con.execute(
        """SELECT
            COUNT(*) AS n,
            SUM(delta) AS n_churned,
            AVG(delta) AS churn_rate,
            MEDIAN(event_time_weeks) AS median_t
           FROM ev_enrollment_backbone"""
    ).df().to_dict(orient="records")[0]

    by_group = con.execute(
        """SELECT location_group,
            COUNT(*) AS n,
            SUM(delta) AS n_churned,
            ROUND(AVG(delta),4) AS churn_rate,
            ROUND(MEDIAN(event_time_weeks),2) AS median_t
           FROM ev_enrollment_backbone
           GROUP BY location_group
           ORDER BY churn_rate DESC"""
    ).df()

    by_district = con.execute(
        """SELECT district_name,
            COUNT(*) AS n,
            SUM(delta) AS n_churned,
            ROUND(AVG(delta),4) AS churn_rate,
            ROUND(MEDIAN(event_time_weeks),2) AS median_t
           FROM ev_enrollment_backbone
           GROUP BY district_name
           ORDER BY churn_rate DESC"""
    ).df()

    print(f"    Overall  — n={int(overall['n']):,}  "
          f"churned={int(overall['n_churned']):,}  "
          f"rate={float(overall['churn_rate']):.1%}  "
          f"median_T={float(overall['median_t']):.1f}w")
    print("    By location_group:")
    for _, row in by_group.iterrows():
        print(f"        {row.location_group:<25} n={int(row.n):>6,}  "
              f"rate={row.churn_rate:.1%}  medT={row.median_t:.1f}w")
    print("    By district:")
    for _, row in by_district.iterrows():
        print(f"        {row.district_name:<15} n={int(row.n):>6,}  "
              f"rate={row.churn_rate:.1%}  medT={row.median_t:.1f}w")

    low_event_rate = float(overall["churn_rate"]) < 0.10
    if low_event_rate:
        print("    ⚠  Overall churn rate < 10%: add class_weight='balanced' note to tree models (D07/D08/D09/D10/D13)")

    return {
        "overall": {
            "n": int(overall["n"]),
            "n_churned": int(overall["n_churned"]),
            "churn_rate": round(float(overall["churn_rate"]), 4),
            "median_event_time_weeks": round(float(overall["median_t"]), 2),
        },
        "by_location_group": by_group.to_dict(orient="records"),
        "by_district": by_district.to_dict(orient="records"),
        "low_event_rate_flag": low_event_rate,
    }


# ---------------------------------------------------------------------------
# Write eda_summary.json — consumed downstream by D17 gate
# ---------------------------------------------------------------------------

def write_eda_summary(results: dict, out_dir: Path) -> None:
    out_path = out_dir / "eda_summary.json"
    results["generated_at"] = datetime.now(timezone.utc).isoformat()
    results["pipeline_stage"] = "A5_eda"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    print(f"\n[A5] eda_summary.json written → {out_path}")


# ---------------------------------------------------------------------------
# Print gate decisions
# ---------------------------------------------------------------------------

def print_gate_decisions(summary: dict) -> None:
    print()
    print("=" * 70)
    print("GATE DECISIONS (consumed by downstream stages)")
    print("=" * 70)

    revisit = summary["gap_analysis"]["revisit_rate"]
    revisit_thr = summary["revisit_rate_threshold"]
    recurrent = revisit >= revisit_thr
    print(f"  Recurrent-event arm:    revisit_rate={revisit:.1%} "
          f"(threshold={revisit_thr:.0%}) → {'ADD secondary arm' if recurrent else 'SKIP (absorbing primary only)'}")

    d17 = summary["cure_fraction"]["d17_activated"]
    plateau = summary["cure_fraction"]["km_plateau"]
    gate_thr = summary["cure_fraction"]["cure_gate_threshold"]
    print(f"  D17 cure mixture:       KM_plateau={plateau:.4f} "
          f"(threshold={gate_thr}) → {'ACTIVATED' if d17 else 'SKIPPED'}")

    chow_sig = summary["covid"]["chow_significant"]
    chow_p = summary["covid"]["chow_pval"]
    print(f"  COVID structural break: Chow p={chow_p:.2e} → "
          f"{'STRUCTURAL BREAK (enters Stage E as break, not covariate)' if chow_sig else 'no significant break'}")

    low_evt = summary["event_summary"]["low_event_rate_flag"]
    churn_rate = summary["event_summary"]["overall"]["churn_rate"]
    print(f"  Class weight (trees):   churn_rate={churn_rate:.1%} → "
          f"{'APPLY class_weight=balanced (D07/D08/D09/D10/D13)' if low_evt else 'not needed'}")

    n_multi = summary["kendall"]["n_flagged"]
    print(f"  Multicollinearity:      {n_multi} pair(s) flagged at τ threshold — review in Stage F ablation")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("ev_bench_A5_eda.py — Stage A.5: Pre-Modeling EDA")
    print("=" * 70)

    shared_cfg, modeling_cfg = load_configs()
    cfg_eda = shared_cfg["eda"]
    out_dir = eda_dir(shared_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    con = open_db(shared_cfg)

    summary: dict = {
        "revisit_rate_threshold": cfg_eda.get("revisit_rate_threshold", 0.10),
    }

    summary["gap_analysis"]   = analysis_gap_distribution(con, shared_cfg, out_dir)
    summary["km_by_group"]    = analysis_km_by_group(con, out_dir)
    summary["cure_fraction"]  = analysis_cure_fraction(con, cfg_eda, out_dir)
    summary["covid"]          = analysis_covid_stationarity(con, cfg_eda, out_dir)
    summary["cindex_ranking"] = analysis_univariate_cindex(con, modeling_cfg, out_dir)
    summary["kendall"]        = analysis_kendall_correlation(con, cfg_eda, out_dir)
    summary["event_summary"]  = analysis_event_summary(con, out_dir)

    con.close()

    write_eda_summary(summary, out_dir)
    print_gate_decisions(summary)

    print()
    print("[A5] Stage A.5 complete.")
    print(f"     Outputs in: {out_dir}")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
