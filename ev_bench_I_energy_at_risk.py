"""R1.9 — Operational relevance: churn -> energy / demand / station utilisation.

Links the benchmark's predicted churn risk (E5 ensemble, calibrated 52-week
risk) to the energy system by quantifying, per predicted-risk decile:
  * mean predicted 52-week churn risk and observed churn rate,
  * mean weekly energy throughput (kWh/week) and session load (sessions/week),
  * annualised cohort demand and the expected "energy-at-risk" (kWh that the
    network expects to lose over a 52-week horizon because of churn),
and a simple retention-intervention scenario.

Outputs
-------
  outputs_ev/paper_source/tables/table_energy_at_risk.csv
  paper3/figure_energy_at_risk.{png,pdf,eps}
  outputs_ev/paper_source/figures/figure_energy_at_risk.{png,pdf,eps}
  (also prints the headline numbers used in the manuscript)
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DUCKDB = ROOT / "outputs_ev" / "ev_benchmark.duckdb"
TABLES_DIR = ROOT / "outputs_ev" / "paper_source" / "tables"
FIG_DIRS = [ROOT / "outputs_ev" / "paper_source" / "figures", ROOT / "paper3"]
HORIZON_WEEKS = 52.0
RETENTION_FRACTION = 0.25  # assumed relative churn reduction from an intervention


def main() -> None:
    con = duckdb.connect(str(DUCKDB), read_only=True)
    foot = con.execute(
        """
        SELECT p.UserID,
               SUM(p.total_kwh_week)  AS total_kwh,
               COUNT(*)               AS weeks_obs,
               SUM(p.n_sessions_week) AS total_sessions
        FROM ev_panel_weekly p
        JOIN ev_test_ids t ON p.UserID = t.UserID
        GROUP BY p.UserID
        """
    ).fetchdf()
    risk = con.execute(
        "SELECT UserID, calibrated_risk_52w, lp_ensemble_e5, delta "
        "FROM ev_d19e5_test_predictions"
    ).fetchdf()
    con.close()

    df = risk.merge(foot, on="UserID", how="inner")
    df["kwh_per_week"] = df["total_kwh"] / df["weeks_obs"].clip(lower=1)
    df["sessions_per_week"] = df["total_sessions"] / df["weeks_obs"].clip(lower=1)

    # Rank into deciles by the continuous ensemble linear predictor (no ties /
    # saturation), then summarise the calibrated risk within each decile.
    df["decile"] = pd.qcut(
        df["lp_ensemble_e5"].rank(method="first"), 10, labels=range(1, 11)
    ).astype(int)

    g = (
        df.groupby("decile")
        .agg(
            n=("UserID", "size"),
            mean_risk=("calibrated_risk_52w", "mean"),
            obs_churn=("delta", "mean"),
            kwh_per_week=("kwh_per_week", "mean"),
            sessions_per_week=("sessions_per_week", "mean"),
        )
        .reset_index()
    )
    g["annual_demand_kwh"] = g["kwh_per_week"] * HORIZON_WEEKS * g["n"]
    g["energy_at_risk_kwh"] = g["kwh_per_week"] * HORIZON_WEEKS * g["mean_risk"] * g["n"]
    tot_demand = g["annual_demand_kwh"].sum()
    tot_ear = g["energy_at_risk_kwh"].sum()
    g["ear_share_pct"] = 100 * g["energy_at_risk_kwh"] / tot_ear

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out = g.copy()
    for col in ["mean_risk", "obs_churn", "kwh_per_week", "sessions_per_week", "ear_share_pct"]:
        out[col] = out[col].round(3)
    for col in ["annual_demand_kwh", "energy_at_risk_kwh"]:
        out[col] = out[col].round(0).astype(int)
    out.to_csv(TABLES_DIR / "table_energy_at_risk.csv", index=False)

    # ---- headline numbers ----
    top2 = g[g["decile"] >= 9]
    low = g[g["decile"] == 1].iloc[0]
    ear_top2 = float(top2["energy_at_risk_kwh"].sum())
    recovered = RETENTION_FRACTION * ear_top2
    print("=== R1.9 energy-at-risk by predicted churn decile ===")
    print(out.to_string(index=False))
    print(f"\nCohort (n={len(df):,}) annualised demand (52w): {tot_demand/1e6:,.2f} GWh")
    print(f"Expected energy-at-risk (52w):              {tot_ear/1e6:,.2f} GWh "
          f"({100*tot_ear/tot_demand:.1f}% of demand)")
    print(f"Lowest-risk decile churn: obs={low['obs_churn']*100:.1f}%  "
          f"pred={low['mean_risk']*100:.1f}%  ({low['kwh_per_week']:.1f} kWh/wk)")
    print(f"kWh/week range across deciles: "
          f"{g['kwh_per_week'].min():.1f}–{g['kwh_per_week'].max():.1f} "
          f"(weak risk–consumption coupling)")
    print(f"Top-2 deciles energy-at-risk: {ear_top2/1e6:,.2f} GWh "
          f"({100*ear_top2/tot_ear:.1f}% of total EAR)")
    print(f"Retention scenario ({int(RETENTION_FRACTION*100)}% churn cut, top-2 deciles): "
          f"recovers {recovered/1e6:,.2f} GWh/yr")

    # ---- figure: demand vs energy-at-risk by decile (twin axis with risk) ----
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = g["decile"].to_numpy()
    w = 0.42
    ax.bar(x - w / 2, g["annual_demand_kwh"] / 1e6, width=w,
           color="#8ec6ff", label="Annualised demand (GWh)")
    ax.bar(x + w / 2, g["energy_at_risk_kwh"] / 1e6, width=w,
           color="#d62728", label="Energy-at-risk (GWh)")
    ax.set_xlabel("Predicted churn-risk decile (E5 ensemble; 1 = lowest risk)")
    ax.set_ylabel("Energy over 52-week horizon (GWh)")
    ax.set_xticks(list(range(1, 11)))
    ax.grid(True, axis="y", alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(x, g["mean_risk"], "k^-", lw=1.6, ms=5, label="Mean predicted 52w risk")
    ax2.plot(x, g["obs_churn"], "ko--", lw=1.2, ms=4, mfc="none",
             label="Observed churn rate")
    ax2.set_ylabel("Churn probability")
    ax2.set_ylim(0, 1.05)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    # Legend below the axes (outside the plot area) for journal readability.
    ax.legend(
        h1 + h2, l1 + l2,
        fontsize=8, loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2, frameon=False,
        columnspacing=1.2, handlelength=1.8,
    )
    ax.set_title("Energy-at-risk vs predicted churn risk by decile", fontsize=10)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.28)
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf", "eps"):
            fig.savefig(d / f"figure_energy_at_risk.{ext}",
                        dpi=150 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[WROTE] {TABLES_DIR / 'table_energy_at_risk.csv'}")
    print(f"[WROTE] figure_energy_at_risk.(png|pdf|eps) to {[str(d) for d in FIG_DIRS]}")


if __name__ == "__main__":
    main()
