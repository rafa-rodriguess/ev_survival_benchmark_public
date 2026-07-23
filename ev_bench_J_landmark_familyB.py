"""R1.3 — Landmark (t*=4 weeks) sensitivity for Family B (static) models.

Family B derives its predictors from each user's first four enrolment weeks,
yet a large share of churn events occur inside that same window. The feature
values themselves are strictly windowed to [first_session, +4 weeks) and thus
cannot contain post-event information (a user who leaves in week 2 has no
week-3/4 activity to leak). The remaining concern is immortal-time / landmark
bias: users who have already churned before t*=4 should not populate the
at-risk set for a conditional prediction anchored at the landmark.

This script re-evaluates the representative Family B models under an explicit
week-4 landmark: it restricts the test cohort to users still at risk at t*=4
(observed duration >= 4 weeks) and recomputes Harrell's C (which, being a rank
statistic invariant to a constant time shift, equals the landmark concordance
conditional on survival to week 4). It reports how many users are removed and
the change in C, without re-training (a discrimination sensitivity check).

Output: outputs_ev/paper_source/tables/table_landmark_familyB.csv
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parent
DUCKDB = ROOT / "outputs_ev" / "ev_benchmark.duckdb"
TABLES_DIR = ROOT / "outputs_ev" / "paper_source" / "tables"
LANDMARK_WEEK = 4.0

# Representative Family B (static, first-4-week) models -> prediction table.
FAMILY_B = {
    "DeepSurv":    "ev_d05_test_predictions",
    "RSF":         "ev_d09_test_predictions",
    "GB-Cox":      "ev_d12_test_predictions",
    "XGBoost AFT": "ev_d13_test_predictions",
    "MTLR":        "ev_d14_test_predictions",
}


def harrell(event: np.ndarray, dur: np.ndarray, risk: np.ndarray) -> float:
    return float(concordance_index_censored(event.astype(bool), dur, risk)[0])


def main() -> None:
    con = duckdb.connect(str(DUCKDB), read_only=True)
    rows = []
    for name, tbl in FAMILY_B.items():
        df = con.execute(
            f"SELECT duration, event, pred_risk_52w FROM {tbl}"
        ).fetchdf().dropna(subset=["duration", "event", "pred_risk_52w"])
        dur = df["duration"].to_numpy(float)
        ev = df["event"].to_numpy(int)
        risk = df["pred_risk_52w"].to_numpy(float)

        c_full = harrell(ev, dur, risk)
        at_risk = dur >= LANDMARK_WEEK
        n_total = len(df)
        n_kept = int(at_risk.sum())
        n_excl = n_total - n_kept
        c_lm = harrell(ev[at_risk], dur[at_risk], risk[at_risk])
        rows.append({
            "model": name,
            "n_total": n_total,
            "n_excluded_pre_landmark": n_excl,
            "pct_excluded": round(100 * n_excl / n_total, 1),
            "C_full_cohort": round(c_full, 4),
            "C_landmark_t4": round(c_lm, 4),
            "delta_C": round(c_lm - c_full, 4),
        })
    con.close()
    out = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(TABLES_DIR / "table_landmark_familyB.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print(f"\nMean |delta C| = {out['delta_C'].abs().mean():.4f}")
    print(f"Pre-landmark exclusion range: {out['pct_excluded'].min()}%–{out['pct_excluded'].max()}%")
    print(f"[WROTE] {TABLES_DIR / 'table_landmark_familyB.csv'}")


if __name__ == "__main__":
    main()
