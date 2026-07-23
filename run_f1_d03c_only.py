"""R2.6/R1.8 targeted re-run: regenerate ONLY the D03c (PC-Hazard) feature
ablation under the corrected, leakage-guarded specification.

This reuses ev_bench_F_ablation_stability's context/loader/ablation function so
that Table~\\ref{tab:ablation-pchazard} is consistent with the corrected
PC-Hazard model (leakage-guarded contract + landmark snapshot at week 4).
D04c (TV-Cox) and D05 (DeepSurv) ablations are left untouched.
"""
from __future__ import annotations

import ev_bench_F_ablation_stability as F


def main() -> None:
    ctx = F.initialise_context()
    # Force re-run: drop stale (pre-correction) D03c ablation table.
    if F._table_exists(ctx.con, f"ev_f1_ablation_d03c{F._SPLIT}"):
        ctx.con.execute(f"DROP TABLE ev_f1_ablation_d03c{F._SPLIT}")
        print(f"  [DROP] ev_f1_ablation_d03c{F._SPLIT} (stale, pre-correction)", flush=True)
    train_panel, test_panel = F.load_panel(ctx)
    res = F.run_f1_d03c(ctx, train_panel, test_panel)
    print("\n==== Corrected D03c ablation (leakage-guarded) ====", flush=True)
    import pandas as pd
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(res.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
