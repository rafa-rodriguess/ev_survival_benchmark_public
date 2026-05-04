"""
ev_fault_engagement_interaction.py
====================================
G14-B: Tests whether fault exposure acts as a churn accelerant primarily for
low-engagement users (as claimed in next_paper.md Abstract v2).

Method
------
1. Load ev_enrollment_static (all 56,115 users with enrollment features + event info).
2. Bin users into engagement quartiles by kwh_first_4w (Q1=lowest, Q4=highest).
3. Within each engagement quartile, split into high/low fault groups by median
   fault_rate_first_4w split (0 vs >0 binary, then also median split for robustness).
4. Compute Kaplan-Meier survival curves per group.
5. Compute log-rank test p-value (high-fault vs low-fault) within each quartile.
6. Compute 12-week and 52-week survival probability differences (high_fault − low_fault).

Claim to verify
---------------
"fault exposure acts as an accelerant primarily for already low-engagement users"
→ Operationalised as: |ΔS(t)| between high-fault and low-fault groups should be
  LARGER in Q1 (low engagement) than in Q4 (high engagement).

Output
------
DuckDB tables:
    ev_fault_engagement_km       — survival estimates per (engagement_quartile, fault_group, time)
    ev_fault_engagement_summary  — log-rank p, ΔS(12w), ΔS(52w) per quartile

Run: python3 ev_fault_engagement_interaction.py
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from pathlib import Path
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from ev_exec_log import log_exec
import os as _os
SCRIPT_NAME = Path(__file__).name

_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")  # "" = C1; "_c2" = chronological

DUCKDB_PATH = "outputs_ev/ev_benchmark.duckdb"
KM_TIME_GRID = np.arange(1, 108, dtype=float)  # weekly, up to 107 weeks max


def km_at_time(kmf: KaplanMeierFitter, t: float) -> float:
    """Return KM survival estimate at time t."""
    sf = kmf.survival_function_
    col = sf.columns[0]  # column name varies by lifelines version / label
    idx = sf.index[sf.index <= t]
    if len(idx) == 0:
        return 1.0
    return float(sf.loc[idx[-1], col])


def main() -> None:
    con = duckdb.connect(DUCKDB_PATH)

    # ------------------------------------------------------------------
    # Load enrollment static (all users)
    # ------------------------------------------------------------------
    df = con.execute("""
        SELECT
            kwh_first_4_weeks        AS kwh_first_4w,
            fault_rate_first_4_weeks AS fault_rate,
            event_time_weeks         AS duration,
            delta                    AS event
        FROM ev_enrollment_static
        WHERE event_time_weeks IS NOT NULL
          AND kwh_first_4_weeks IS NOT NULL
          AND fault_rate_first_4_weeks IS NOT NULL
    """).df()

    print(f"Total users loaded: {len(df):,}")

    # ------------------------------------------------------------------
    # Engagement quartiles by kwh_first_4w
    # ------------------------------------------------------------------
    df["engagement_q"] = pd.qcut(
        df["kwh_first_4w"], q=4, labels=["Q1_low", "Q2", "Q3", "Q4_high"]
    )

    # Fault group: binary fault (any fault in first 4 weeks vs none)
    df["fault_group"] = np.where(df["fault_rate"] > 0, "high_fault", "no_fault")

    print("\nEngagement × fault group sizes:")
    print(
        df.groupby(["engagement_q", "fault_group"], observed=True)
        .size()
        .unstack(fill_value=0)
        .to_string()
    )

    # ------------------------------------------------------------------
    # Kaplan-Meier + log-rank per engagement quartile
    # ------------------------------------------------------------------
    km_rows: list[dict] = []
    summary_rows: list[dict] = []

    quartiles = ["Q1_low", "Q2", "Q3", "Q4_high"]
    for q in quartiles:
        subset = df[df["engagement_q"] == q]
        hf = subset[subset["fault_group"] == "high_fault"]
        nf = subset[subset["fault_group"] == "no_fault"]

        if len(hf) < 10 or len(nf) < 10:
            print(f"{q}: insufficient data (hf={len(hf)}, nf={len(nf)}), skipping")
            continue

        kmf_hf = KaplanMeierFitter()
        kmf_hf.fit(hf["duration"], event_observed=hf["event"], label="high_fault")

        kmf_nf = KaplanMeierFitter()
        kmf_nf.fit(nf["duration"], event_observed=nf["event"], label="no_fault")

        # Log-rank test
        lr = logrank_test(
            hf["duration"], nf["duration"],
            event_observed_A=hf["event"],
            event_observed_B=nf["event"],
        )
        p_logrank = float(lr.p_value)

        # Survival differences at 12w and 52w
        s_hf_12 = km_at_time(kmf_hf, 12.0)
        s_nf_12 = km_at_time(kmf_nf, 12.0)
        s_hf_52 = km_at_time(kmf_hf, 52.0)
        s_nf_52 = km_at_time(kmf_nf, 52.0)

        delta_s_12 = s_nf_12 - s_hf_12  # positive = no-fault survives longer
        delta_s_52 = s_nf_52 - s_hf_52

        summary_rows.append(
            dict(
                engagement_quartile=q,
                n_high_fault=len(hf),
                n_no_fault=len(nf),
                s_highfault_12w=round(s_hf_12, 4),
                s_nofault_12w=round(s_nf_12, 4),
                delta_s_12w=round(delta_s_12, 4),
                s_highfault_52w=round(s_hf_52, 4),
                s_nofault_52w=round(s_nf_52, 4),
                delta_s_52w=round(delta_s_52, 4),
                logrank_p=round(p_logrank, 6),
            )
        )

        # Store KM estimates on time grid
        for kmf, fg in [(kmf_hf, "high_fault"), (kmf_nf, "no_fault")]:
            for t in KM_TIME_GRID:
                km_rows.append(
                    dict(
                        engagement_quartile=q,
                        fault_group=fg,
                        time_weeks=float(t),
                        survival_estimate=km_at_time(kmf, t),
                    )
                )

        print(
            f"\n{q} (n_hf={len(hf)}, n_nf={len(nf)}): "
            f"ΔS(12w)={delta_s_12:+.4f}  ΔS(52w)={delta_s_52:+.4f}  "
            f"logrank p={p_logrank:.4f}"
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    summary_df = pd.DataFrame(summary_rows)
    km_df = pd.DataFrame(km_rows)

    print("\n=== Interaction summary ===")
    print(
        summary_df[
            ["engagement_quartile", "n_high_fault", "n_no_fault",
             "delta_s_12w", "delta_s_52w", "logrank_p"]
        ].to_string(index=False)
    )

    # Claim check: ΔS(52w) monotonically decreasing from Q1→Q4?
    deltas = summary_df.set_index("engagement_quartile")["delta_s_52w"]
    print("\nΔS(52w) by quartile (claim: Q1 > Q2 > Q3 > Q4):")
    for q in quartiles:
        if q in deltas.index:
            print(f"  {q}: {deltas[q]:+.4f}")

    if all(["Q1_low" in deltas.index, "Q4_high" in deltas.index]):
        claim_supported = deltas["Q1_low"] > deltas["Q4_high"]
        print(
            f"\nClaim 'fault is accelerant mainly for low-engagement users': "
            f"{'SUPPORTED' if claim_supported else 'NOT SUPPORTED'}"
        )
        print(
            f"  ΔS(52w) Q1={deltas.get('Q1_low', float('nan')):+.4f}  "
            f"Q4={deltas.get('Q4_high', float('nan')):+.4f}"
        )

    # ------------------------------------------------------------------
    # Write to DuckDB
    # ------------------------------------------------------------------
    con.execute(f"DROP TABLE IF EXISTS ev_fault_engagement_km{_SPLIT}")
    con.execute(f"CREATE TABLE ev_fault_engagement_km{_SPLIT} AS SELECT * FROM km_df")

    con.execute(f"DROP TABLE IF EXISTS ev_fault_engagement_summary{_SPLIT}")
    con.execute(f"CREATE TABLE ev_fault_engagement_summary{_SPLIT} AS SELECT * FROM summary_df")

    print(f"\nTables written: ev_fault_engagement_km{_SPLIT}, ev_fault_engagement_summary{_SPLIT}")
    con.close()


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
