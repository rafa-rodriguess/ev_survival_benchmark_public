#!/usr/bin/env python3
"""R2.4 --- Bootstrap confidence intervals for the E4 Ridge-Cox coefficients.

Reviewer #2 (pt.4) noted that the reported Ridge coefficients (0.001, 0.001,
0.0008) are effectively equal, so the claim of differential member
contribution is not statistically supported. This stage:

  * re-fits the E4 meta-learner (CoxnetSurvivalAnalysis, l1_ratio=1e-4) on the
    standardised validation-set linear predictors of the three members;
  * bootstraps the fit over validation users (B resamples) to obtain a 95%
    percentile CI for each standardised coefficient;
  * also reports the standardised coefficient (already on a common scale via
    StandardScaler) so magnitudes are directly comparable.

The complementary, and more interpretable, contribution measure is the
leave-one-out concordance drop (Table `tab:loo`), which does capture
differential member importance and is what the revised text relies on.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.util import Surv

from ev_exec_log import log_exec

PROJECT_ROOT = Path(__file__).resolve().parent
DUCKDB_PATH = PROJECT_ROOT / "outputs_ev" / "ev_benchmark.duckdb"
VAL_LP = PROJECT_ROOT / "outputs_ev" / "ensemble" / "d19a_val_lp_wide.parquet"
OUT_CSV = PROJECT_ROOT / "outputs_ev" / "paper_source" / "tables" / "table_5_ridge_coefficients.csv"
MEMBERS = ["d04c", "d07a", "d13"]
LABELS = {"d04c": "TV-Cox (D04c)", "d07a": "GB-WH (D07a)", "d13": "XGBoost AFT (D13)"}
N_BOOT = 500
SEED = 42


def fit_coefs(X_s: np.ndarray, y) -> np.ndarray:
    meta = CoxnetSurvivalAnalysis(l1_ratio=1e-4, n_alphas=20, fit_baseline_model=True, max_iter=1000)
    meta.fit(X_s, y)
    return meta.coef_[:, -1].astype(float)


def main() -> None:
    val_lp = pd.read_parquet(VAL_LP)
    val_lp["UserID"] = val_lp["UserID"].astype(str)
    con = duckdb.connect(str(DUCKDB_PATH))
    labels = con.execute(
        "SELECT CAST(UserID AS VARCHAR) AS UserID, event_time_weeks, delta FROM ev_enrollment_static_val"
    ).fetchdf()
    con.close()

    merged = val_lp.merge(labels, on="UserID", how="inner")
    X = merged[MEMBERS].fillna(0.0).to_numpy(dtype=float)
    scaler = StandardScaler().fit(X)
    X_s = scaler.transform(X)
    ev = merged["delta"].astype(bool).to_numpy()
    tm = merged["event_time_weeks"].astype(float).to_numpy()
    y = Surv.from_arrays(event=ev, time=tm)

    point = fit_coefs(X_s, y)
    print("Point coefficients (standardised):",
          {LABELS[m]: round(float(c), 5) for m, c in zip(MEMBERS, point)})

    rng = np.random.default_rng(SEED)
    n = len(merged)
    boot = np.full((N_BOOT, len(MEMBERS)), np.nan)
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if ev[idx].sum() < 2:
            continue
        try:
            Xs_b = StandardScaler().fit_transform(X[idx])
            yb = Surv.from_arrays(event=ev[idx], time=tm[idx])
            boot[b] = fit_coefs(Xs_b, yb)
        except Exception:
            continue

    rows = []
    for j, m in enumerate(MEMBERS):
        col = boot[:, j]
        col = col[np.isfinite(col)]
        lo, hi = np.percentile(col, [2.5, 97.5])
        rows.append({
            "base_model": LABELS[m],
            "ridge_coefficient": round(float(point[j]), 4),
            "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4),
            "n_boot": int(len(col)),
        })
    df = pd.DataFrame(rows).sort_values("ridge_coefficient", key=lambda s: s.abs(), ascending=False)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n[H2] wrote {OUT_CSV}")
    print(df.to_string(index=False))

    # Pairwise CI overlap diagnostic
    print("\nPairwise 95% CI overlap (all pairs expected to overlap if indistinguishable):")
    for a in range(len(MEMBERS)):
        for b2 in range(a + 1, len(MEMBERS)):
            ra, rb = rows[a], rows[b2]
            overlap = not (ra["ci_high"] < rb["ci_low"] or rb["ci_high"] < ra["ci_low"])
            print(f"  {ra['base_model']} vs {rb['base_model']}: overlap={overlap}")


if __name__ == "__main__":
    log_exec(Path(__file__).name, "START")
    main()
    log_exec(Path(__file__).name, "END")
