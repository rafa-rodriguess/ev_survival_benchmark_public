"""R1.4 — Reversible / recurrent churn analysis.

The primary benchmark treats churn as an absorbing event (the first inactivity
gap > 90 days). In reality a minority of users reactivate. This script:

  (1) Quantifies reversibility/recurrence from the raw session stream:
      how many users experience a >90-day inter-session gap AND return, and
      how many do so more than once (genuinely recurrent).

  (2) Reentry-censoring sensitivity (no re-training): relabels reversible
      users (those who returned after a qualifying gap) as right-censored
      instead of churned, and recomputes Harrell's C for the best dynamic
      model (TV-Cox) and the E5 ensemble on the test set, to show whether the
      discrimination/ranking is robust to this label perturbation.

  (3) Fits an Andersen-Gill (AG) recurrent-event Cox model (counting-process
      formulation via lifelines' CoxTimeVaryingFitter) on the intensity of
      long-inactivity events, with enrolment-level covariates, as a reference
      multi-state/recurrent baseline, and compares risk-factor directions to
      the absorbing-event framing.

Outputs:
  outputs_ev/paper_source/tables/table_recurrence_summary.csv
  outputs_ev/paper_source/tables/table_recurrent_ag_hr.csv
  outputs_ev/paper_source/tables/table_reentry_censoring.csv
  outputs_ev/paper_source/json/recurrent_ag_dims.json
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parent
DUCKDB = ROOT / "outputs_ev" / "ev_benchmark.duckdb"
TABLES_DIR = ROOT / "outputs_ev" / "paper_source" / "tables"
JSON_DIR = ROOT / "outputs_ev" / "paper_source" / "json"
GAP_DAYS = 90.0


def harrell(event, dur, risk):
    return float(concordance_index_censored(np.asarray(event, bool), np.asarray(dur, float),
                                             np.asarray(risk, float))[0])


def main() -> None:
    con = duckdb.connect(str(DUCKDB), read_only=True)
    tx = con.execute('SELECT UserID, "Order creation time" AS ts FROM raw_transactions').fetchdf()
    bb = con.execute("SELECT UserID, first_session_date, churn_date, delta, event_time_weeks "
                     "FROM ev_enrollment_backbone").fetchdf()
    stat = con.execute(
        "SELECT UserID, location_group, first_session_month, kwh_first_4_weeks, "
        "sessions_first_4_weeks, fault_rate_first_4_weeks FROM ev_enrollment_static"
    ).fetchdf()
    tvcox = con.execute("SELECT UserID, duration, event, pred_risk_52w FROM ev_d04c_test_predictions").fetchdf()
    ens = con.execute("SELECT UserID, calibrated_risk_52w, event_time_weeks, delta "
                      "FROM ev_d19e5_test_predictions").fetchdf()
    con.close()
    # normalise UserID dtypes (some prediction tables store it as text)
    for _df in (tvcox, ens, bb, stat):
        _df["UserID"] = pd.to_numeric(_df["UserID"], errors="coerce").astype("Int64")

    tx["ts"] = pd.to_datetime(tx["ts"])
    tx = tx.sort_values(["UserID", "ts"])
    tx["gap_days"] = tx.groupby("UserID")["ts"].diff().dt.total_seconds() / 86400.0
    nqgaps = tx.assign(is_gap=(tx["gap_days"] > GAP_DAYS)).groupby("UserID")["is_gap"].sum()
    reversible_ids = set(nqgaps[nqgaps >= 1].index)      # >=1 gap-then-return
    recurrent_ids = set(nqgaps[nqgaps >= 2].index)       # >=2 qualifying gaps
    n_all = len(bb)

    # ---- (1) quantification ----
    summ = pd.DataFrame([
        {"metric": "total_users", "value": n_all},
        {"metric": "churners_delta1", "value": int((bb["delta"] == 1).sum())},
        {"metric": "reversible_users_ge1_gap_return", "value": len(reversible_ids)},
        {"metric": "reversible_pct_of_all", "value": round(100 * len(reversible_ids) / n_all, 1)},
        {"metric": "recurrent_users_ge2_gaps", "value": len(recurrent_ids)},
        {"metric": "recurrent_pct_of_all", "value": round(100 * len(recurrent_ids) / n_all, 1)},
        {"metric": "mean_gaps_among_reversible", "value": round(float(nqgaps[nqgaps >= 1].mean()), 2)},
    ])
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summ.to_csv(TABLES_DIR / "table_recurrence_summary.csv", index=False)
    print("=== (1) Reversibility / recurrence ===")
    print(summ.to_string(index=False))

    # ---- (2) reentry-censoring sensitivity ----
    print("\n=== (2) Reentry-censoring sensitivity (Harrell C) ===")
    # TV-Cox
    tv = tvcox.copy()
    c_tv_abs = harrell(tv["event"], tv["duration"], tv["pred_risk_52w"])
    tv["event_reentry"] = tv["event"].where(~tv["UserID"].isin(reversible_ids), 0)
    c_tv_re = harrell(tv["event_reentry"], tv["duration"], tv["pred_risk_52w"])
    # E5 ensemble
    en = ens.rename(columns={"event_time_weeks": "duration", "delta": "event"}).copy()
    c_en_abs = harrell(en["event"], en["duration"], en["calibrated_risk_52w"])
    en["event_reentry"] = en["event"].where(~en["UserID"].isin(reversible_ids), 0)
    c_en_re = harrell(en["event_reentry"], en["duration"], en["calibrated_risk_52w"])
    n_relabel_tv = int(tv["UserID"].isin(reversible_ids).sum())
    n_relabel_e5 = int(en["UserID"].isin(reversible_ids).sum())
    print(f"reversible users in test set: TV-Cox={n_relabel_tv}, E5={n_relabel_e5}")
    print(f"TV-Cox : C_absorbing={c_tv_abs:.4f}  C_reentry-censored={c_tv_re:.4f}  dC={c_tv_re-c_tv_abs:+.4f}")
    print(f"E5 Ens.: C_absorbing={c_en_abs:.4f}  C_reentry-censored={c_en_re:.4f}  dC={c_en_re-c_en_abs:+.4f}")
    reentry = pd.DataFrame([
        {"model": "TV-Cox", "n_reversible_test": n_relabel_tv,
         "c_absorbing": round(c_tv_abs, 4), "c_reentry_censored": round(c_tv_re, 4),
         "delta_c": round(c_tv_re - c_tv_abs, 4)},
        {"model": "E5 Ensemble", "n_reversible_test": n_relabel_e5,
         "c_absorbing": round(c_en_abs, 4), "c_reentry_censored": round(c_en_re, 4),
         "delta_c": round(c_en_re - c_en_abs, 4)},
    ])
    reentry.to_csv(TABLES_DIR / "table_reentry_censoring.csv", index=False)
    print(f"WROTE {TABLES_DIR / 'table_reentry_censoring.csv'}")

    # ---- (3) Andersen-Gill recurrent-event model ----
    print("\n=== (3) Andersen-Gill recurrent-event Cox model ===")
    try:
        from lifelines import CoxTimeVaryingFitter
        # Build counting-process long format: one row per inter-session interval.
        first = tx.groupby("UserID")["ts"].transform("min")
        tx2 = tx.copy()
        tx2["t_weeks"] = (tx2["ts"] - first).dt.total_seconds() / (86400.0 * 7.0)
        tx2["start"] = tx2.groupby("UserID")["t_weeks"].shift(1)
        tx2 = tx2.dropna(subset=["start"])  # first session has no preceding interval
        tx2["stop"] = tx2["t_weeks"]
        tx2 = tx2[tx2["stop"] > tx2["start"]].copy()
        tx2["event"] = (tx2["gap_days"] > GAP_DAYS).astype(int)
        ag = tx2.merge(stat, on="UserID", how="left")
        # one-hot location_group, keep numeric covariates
        ag = ag.dropna(subset=["kwh_first_4_weeks", "sessions_first_4_weeks",
                               "fault_rate_first_4_weeks", "first_session_month"])
        loc = pd.get_dummies(ag["location_group"], prefix="loc", drop_first=True).astype(float)
        cov = ["kwh_first_4_weeks", "sessions_first_4_weeks", "fault_rate_first_4_weeks"]
        design = pd.concat([ag[["UserID", "start", "stop", "event"] + cov].reset_index(drop=True),
                            loc.reset_index(drop=True)], axis=1)
        # standardize numeric covariates for interpretable HRs
        for cc in cov:
            s = design[cc].std()
            if s > 0:
                design[cc] = (design[cc] - design[cc].mean()) / s
        ctv = CoxTimeVaryingFitter(penalizer=0.01)
        ctv.fit(design, id_col="UserID", start_col="start", stop_col="stop", event_col="event",
                show_progress=False)
        hr = ctv.summary[["coef", "exp(coef)", "p"]].copy()
        hr.columns = ["coef", "hazard_ratio", "p_value"]
        hr = hr.reset_index().rename(columns={"index": "covariate", "covariate": "covariate"})
        hr.to_csv(TABLES_DIR / "table_recurrent_ag_hr.csv", index=False)
        n_events = int(design["event"].sum())
        n_intervals = len(design)
        n_subj = int(design["UserID"].nunique())
        print(f"AG model: {n_subj:,} subjects, {n_intervals:,} at-risk intervals, "
              f"{n_events:,} recurrent long-gap events")
        print(hr.round(4).to_string(index=False))
        JSON_DIR.mkdir(parents=True, exist_ok=True)
        ag_dims = {
            "n_subjects": n_subj,
            "n_intervals": n_intervals,
            "n_events": n_events,
            "gap_days": GAP_DAYS,
            "penalizer": 0.01,
        }
        (JSON_DIR / "recurrent_ag_dims.json").write_text(json.dumps(ag_dims, indent=2) + "\n")
        print(f"WROTE {JSON_DIR / 'recurrent_ag_dims.json'}")
    except Exception as exc:  # pragma: no cover
        print(f"AG model FAILED: {exc}")


if __name__ == "__main__":
    main()
