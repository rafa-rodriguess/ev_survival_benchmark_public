#!/usr/bin/env python3
"""R1.5 / R2.5 --- Unified concordance leaderboard.

Reviewers #1 (pt.5) and #2 (pt.5) objected that the benchmark mixes
concordance estimators across model families (time-dependent / Antolini
concordance for Family A, Harrell's C at 52 weeks for Family B), which makes
the reported cross-family C-indices non-comparable and inflates the apparent
gap between dynamic and static models.

This stage recomputes a single common metric for every model:

    * estimator      : Harrell's C (sksurv.concordance_index_censored)
    * outcome        : churn (delta) with duration = event_time_weeks
    * test partition : the shared held-out user set (C1)
    * risk score     : each model's native overall risk ranking --- the Cox
                       partial hazard for proportional-hazards models, the
                       DeepSurv log-risk, and 1 - S(52w) (the risk of churn by
                       52 weeks) for every other model, including the
                       person-period Family A hazard models (forward-filled to
                       the 52-week horizon) and the Ridge-Cox ensemble.

Reads only stored predictions from the DuckDB warehouse (no retraining) and
writes a harmonised leaderboard to DuckDB (`ev_unified_leaderboard`) and CSV.
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

from ev_exec_log import log_exec

PROJECT_ROOT = Path(__file__).resolve().parent
DUCKDB_PATH = PROJECT_ROOT / "outputs_ev" / "ev_benchmark.duckdb"
OUT_CSV = PROJECT_ROOT / "outputs_ev" / "paper_source" / "tables" / "table_3b_unified_leaderboard.csv"
HORIZON = 52.0

# model_id -> (display name, family, prediction table, score spec)
# score spec: 'partial_hazard' | 'log_risk' | 'risk52' (per-user pred_risk_52w)
#             | 'risk52_overall' (Fine-Gray) | 'pp_risk52' (person-period 1-S@52w)
#             | 'lp' (ensemble linear predictor)
MODELS: list[tuple[str, str, str, str, str]] = [
    ("d19e5", "Ridge-Cox Ensemble (E4)", "Meta", "ev_d19e5_test_predictions", "lp"),
    ("d04c",  "TV-Cox (Andersen-Gill)",  "A",    "ev_d04c_test_predictions",  "partial_hazard"),
    ("d05",   "DeepSurv",                "B",    "ev_d05_test_predictions",   "log_risk"),
    ("d13",   "XGBoost AFT",             "B",    "ev_d13_test_predictions",   "risk52"),
    ("d09",   "RSF",                     "B",    "ev_d09_test_predictions",   "risk52"),
    ("d10",   "GB-Cox",                  "B",    "ev_d10_test_predictions",   "risk52"),
    ("d04",   "Cox PH",                  "B",    "ev_d04_test_predictions",   "risk52"),
    ("d11",   "Weibull AFT",             "B",    "ev_d11_test_predictions",   "risk52"),
    ("d12",   "Royston-Parmar",          "B",    "ev_d12_test_predictions",   "risk52"),
    ("d14",   "MTLR",                    "B",    "ev_d14_test_predictions",   "risk52"),
    ("d15",   "DeepHit",                 "B",    "ev_d15_test_predictions",   "risk52"),
    ("d17",   "Cure Mixture",            "B*",   "ev_d17_test_predictions",   "risk52"),
    ("d18",   "Fine & Gray",             "B*",   "ev_d18_test_predictions",   "risk52_overall"),
    ("d03c",  "PC-Hazard (landmark)",    "A",    "ev_d03c_test_predictions",  "risk52"),
    # Person-period weekly-hazard models do NOT produce a single overall risk
    # score: their survival curves are only defined up to each user's observed
    # week, so a fixed-horizon Harrell C inverts (forward-fill artefact). They
    # are reported with their native time-dependent (Antolini) concordance and
    # are explicitly NOT cross-ranked against the single-risk models above.
    ("d07a",  "GBM-WH",                  "A",    "ev_d07a_primary_metrics",   "timedep_stored"),
    ("d07b",  "GBM-WH (weighted)",       "A",    "ev_d07b_primary_metrics",   "timedep_stored"),
    ("d08a",  "CB-WH",                   "A",    "ev_d08a_primary_metrics",   "timedep_stored"),
    ("d08b",  "CB-WH (weighted)",        "A",    "ev_d08b_primary_metrics",   "timedep_stored"),
    ("d06a",  "PPE",                     "A",    "ev_d06a_primary_metrics",   "timedep_stored"),
    ("d06b",  "PPE (weighted)",          "A",    "ev_d06b_primary_metrics",   "timedep_stored"),
    ("d03a",  "DTH-Neural",              "A",    "ev_d03a_primary_metrics",   "timedep_stored"),
    ("d03b",  "DTH-Neural (weighted)",   "A",    "ev_d03b_primary_metrics",   "timedep_stored"),
    ("d02a",  "DTH-Logistic",            "A",    "ev_d02a_primary_metrics",   "timedep_stored"),
    ("d02b",  "DTH-Logistic (weighted)", "A",    "ev_d02b_primary_metrics",   "timedep_stored"),
]


def harrell(event: np.ndarray, time: np.ndarray, risk: np.ndarray) -> tuple[float, int]:
    event = np.asarray(event, dtype=bool)
    time = np.asarray(time, dtype=float)
    risk = np.asarray(risk, dtype=float)
    mask = np.isfinite(risk) & np.isfinite(time)
    if mask.sum() < 2 or event[mask].sum() == 0:
        return float("nan"), int(mask.sum())
    c = concordance_index_censored(event[mask], time[mask], risk[mask])[0]
    return float(c), int(mask.sum())


def load_truth(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Ground-truth (duration, event) for the shared C1 test users."""
    return con.execute(
        """
        SELECT s.UserID, s.event_time_weeks AS duration, s.delta AS event
        FROM ev_enrollment_static s
        JOIN ev_test_ids t ON s.UserID = t.UserID
        """
    ).fetchdf()


def score_for_model(con: duckdb.DuckDBPyConnection, table: str, spec: str,
                    truth: pd.DataFrame) -> pd.DataFrame:
    if spec in ("partial_hazard", "log_risk"):
        col = spec
        df = con.execute(f"SELECT UserID, event, duration, {col} AS risk FROM {table}").fetchdf()
    elif spec == "risk52":
        df = con.execute(f"SELECT UserID, event, duration, pred_risk_52w AS risk FROM {table}").fetchdf()
    elif spec == "risk52_overall":
        df = con.execute(f"SELECT UserID, event, duration, pred_risk_overall_52w AS risk FROM {table}").fetchdf()
    elif spec == "lp":
        df = con.execute(
            f"SELECT UserID, delta AS event, event_time_weeks AS duration, lp_ensemble_e5 AS risk FROM {table}"
        ).fetchdf()
    elif spec == "timedep_stored":
        # Read the model's native time-dependent (Antolini) concordance that
        # the pipeline already stored; these models are not Harrell-comparable.
        val = con.execute(
            f"SELECT metric_value FROM {table} WHERE metric_name = 'c_index'"
        ).fetchone()
        return pd.DataFrame({"stored_c": [float(val[0]) if val else float("nan")]})
    elif spec == "pp_risk52":
        # person-period: risk of churn by 52 weeks = pred_risk at the row with
        # week = min(52, last observed week) per user (forward-filled).
        df = con.execute(
            f"""
            WITH capped AS (
                SELECT UserID, week, pred_risk,
                       ROW_NUMBER() OVER (
                           PARTITION BY UserID
                           ORDER BY CASE WHEN week <= {int(HORIZON)} THEN 0 ELSE 1 END, week DESC
                       ) AS rn
                FROM {table}
            )
            SELECT UserID, pred_risk AS risk FROM capped WHERE rn = 1
            """
        ).fetchdf()
        df = df.merge(truth, on="UserID", how="inner")
    else:
        raise ValueError(f"unknown spec {spec}")
    return df


def main() -> None:
    con = duckdb.connect(str(DUCKDB_PATH))
    truth = load_truth(con)
    print(f"[H] shared C1 test users: {len(truth):,}  events={int(truth['event'].sum())}")

    rows = []
    for mid, name, family, table, spec in MODELS:
        try:
            df = score_for_model(con, table, spec, truth)
            if spec == "timedep_stored":
                c = float(df["stored_c"].iloc[0]); n = 0
                note = "time_dependent_not_cross_ranked"
            else:
                c, n = harrell(df["event"].to_numpy(), df["duration"].to_numpy(), df["risk"].to_numpy())
                note = "overall_ranking" if spec in ("partial_hazard", "log_risk", "lp") else "risk_by_52w"
            rows.append({"model_id": mid, "Model": name, "Family": family,
                         "C_index_harrell": c, "n_test": n, "score": spec, "target": note})
            print(f"  {name:26s} [{family:4s}] C = {c:.4f}  (n={n}, {note})")
        except Exception as exc:  # pragma: no cover - diagnostic path
            print(f"  {name:26s} FAILED: {exc}")
            rows.append({"model_id": mid, "Model": name, "Family": family,
                         "C_index_harrell": float("nan"), "n_test": 0, "score": spec, "target": "error"})

    lb = pd.DataFrame(rows).sort_values("C_index_harrell", ascending=False, na_position="last").reset_index(drop=True)
    con.execute("DROP TABLE IF EXISTS ev_unified_leaderboard")
    con.register("_lb", lb)
    con.execute("CREATE TABLE ev_unified_leaderboard AS SELECT * FROM _lb")
    con.unregister("_lb")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    lb.to_csv(OUT_CSV, index=False)
    print(f"\n[H] wrote {OUT_CSV}")
    print(lb.to_string(index=False))
    con.close()


if __name__ == "__main__":
    log_exec(Path(__file__).name, "START")
    main()
    log_exec(Path(__file__).name, "END")
