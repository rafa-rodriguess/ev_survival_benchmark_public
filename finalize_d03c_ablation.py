"""R1.8/R2.6 finalizer: propagate the corrected, leakage-guarded D03c ablation
(from DuckDB table ev_f1_ablation_d03c) into the two derived artefacts the paper
sources read:

  1) outputs_ev/ablation/ev_f_ablation_summary.csv  (D03c rows only)
  2) outputs_ev/paper_source/tables/table_7_pchazard_ablation.csv

The 95% CI stored by the corrected run is already ON ΔC = C_variant − C_full
(sign-consistent), unlike the D04c/D05 rows (which store C_full − C_variant).
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parent
DUCKDB = ROOT / "outputs_ev" / "ev_benchmark.duckdb"
SUMMARY = ROOT / "outputs_ev" / "ablation" / "ev_f_ablation_summary.csv"
TABLE7 = ROOT / "outputs_ev" / "paper_source" / "tables" / "table_7_pchazard_ablation.csv"


def main() -> None:
    con = duckdb.connect(str(DUCKDB), read_only=True)
    d03c = con.execute("SELECT * FROM ev_f1_ablation_d03c ORDER BY features_dropped").fetchdf()
    con.close()

    base_c = float(d03c.loc[d03c["variant"] == "full_v2", "c_index"].iloc[0])
    base_ibs = float(d03c.loc[d03c["variant"] == "full_v2", "ibs"].iloc[0])
    d03c["c_index_baseline"] = base_c
    d03c["ibs_baseline"] = base_ibs
    d03c["delta_c"] = d03c["c_index"] - base_c
    d03c["delta_ibs"] = d03c["ibs"] - base_ibs
    d03c["model"] = "D03c"
    print("Corrected D03c ablation (ΔC and CI on ΔC):")
    print(d03c[["variant", "n_features", "features_dropped", "c_index", "delta_c",
                "delta_c_ci_lo", "delta_c_ci_hi", "ibs", "delta_ibs"]].to_string(index=False))

    # ---- 1) rewrite D03c rows in the combined summary CSV ----
    summary = pd.read_csv(SUMMARY)
    non_d03c = summary[summary["model"] != "D03c"].copy()
    # align columns
    out_cols = list(summary.columns)
    d03c_out = pd.DataFrame({c: d03c[c] if c in d03c.columns else pd.NA for c in out_cols})
    combined = pd.concat([non_d03c, d03c_out], ignore_index=True)
    # keep model order D04c, D03c, D05
    order = {"D04c": 0, "D03c": 1, "D05": 2}
    combined["_o"] = combined["model"].map(order).fillna(9)
    combined = combined.sort_values(["_o", "features_dropped"]).drop(columns="_o")
    combined.to_csv(SUMMARY, index=False)
    print(f"\n[WROTE] {SUMMARY.relative_to(ROOT)}  ({len(combined)} rows)")

    # ---- 2) regenerate table_7 CSV (variant, features_dropped, delta_c, delta_ibs) ----
    t7 = d03c[["variant", "features_dropped", "delta_c", "delta_ibs"]].copy()
    t7.to_csv(TABLE7, index=False)
    print(f"[WROTE] {TABLE7.relative_to(ROOT)}")
    print(t7.to_string(index=False))


if __name__ == "__main__":
    main()
