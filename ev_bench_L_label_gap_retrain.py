"""R1.6/R2.2/R2.3 — Coherent churn-GAP re-definition + re-training sensitivity.

The frozen-prediction audit and the D22 horizon-censoring analysis do NOT
re-derive the churn label by *gap* and therefore produced values (e.g. TV-Cox
C = 0.6505, ensemble 0.630 at "90d") that are estimator/label-mismatch
artefacts, not model performance. This script re-derives the survival label
directly from the raw session stream for churn-gap thresholds
G in {60, 90, 120} days *exactly as Stage A does*
(ev_bench_A_foundation.build_enrollment_backbone: churn = first inter-session
gap > G, with the last session's gap measured to cohort_end; event time =
weeks from first session to the last session preceding that gap; otherwise
right-censored at cohort_end), then RE-TRAINS the reference models under each
threshold with a single common concordance estimator (Harrell's C).

Scope note: the weekly counting-process panel is truncated at each user's
observed event, so the dynamic (TV-Cox) at-risk process can be re-derived
cleanly for G <= 90 (a subset of the existing panel) but not extended to
G = 120 without rebuilding Stage~B. The static model (gap-independent
first-four-week features) is re-fit at all three thresholds. The decisive
check for R2.3 is that at G = 90 the coherent re-training reproduces the
leaderboard-level concordance (~0.83), demonstrating the frozen 0.65/0.63
values were artefacts.

Output: outputs_ev/paper_source/tables/table_label_gap_retrain.csv
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter
import ev_bench_B_feature_engineering as B
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parent
DUCKDB = ROOT / "outputs_ev" / "ev_benchmark.duckdb"
TABLES_DIR = ROOT / "outputs_ev" / "paper_source" / "tables"
COHORT_END = pd.Timestamp("2021-12-31")
THRESHOLDS = [60, 90, 120]
ID = "UserID"

STATIC_NUM = ["kwh_first_4_weeks", "sessions_first_4_weeks", "avg_temp_first_4_weeks",
              "fault_rate_first_4_weeks", "is_user_stop_rate_first_4_weeks", "first_session_month"]
TVCOX_NUM = [
    "n_sessions_week", "total_kwh_week", "avg_session_duration_min", "fault_rate_week",
    "recency", "streak", "cumulative_sessions", "avg_kwh_session", "is_user_stop_rate",
    "tou_peak_fraction", "log_kwh", "avg_temp_week",
    "lag1_n_sessions", "lag1_total_kwh", "delta_n_sessions", "delta_total_kwh",
    "roll4w_mean_n_sessions", "roll4w_mean_kwh", "kwh_first_4_weeks", "sessions_first_4_weeks",
]


def derive_labels(tx: pd.DataFrame, gap_days: int) -> pd.DataFrame:
    """Replicate Stage A churn detection for an arbitrary gap threshold."""
    tx = tx.sort_values([ID, "ts"])
    first_ts = tx.groupby(ID)["ts"].transform("min")
    nxt = tx.groupby(ID)["ts"].shift(-1).fillna(COHORT_END)
    gap = (nxt - tx["ts"]).dt.days
    tx = tx.assign(_first=first_ts, _gap=gap)
    churn_rows = tx[tx["_gap"] > gap_days]
    churn_ts = churn_rows.groupby(ID)["ts"].min().rename("churn_ts")
    fs = tx.groupby(ID)["_first"].first().rename("first_ts")
    lab = pd.concat([fs, churn_ts], axis=1).reset_index()
    lab["delta"] = lab["churn_ts"].notna().astype(int)
    lab["event_time_weeks"] = np.where(
        lab["delta"] == 1,
        (lab["churn_ts"] - lab["first_ts"]).dt.days / 7.0,
        (COHORT_END - lab["first_ts"]).dt.days / 7.0,
    ).clip(min=0.0).round(4)
    lab.loc[lab["event_time_weeks"] <= 0, "event_time_weeks"] = 0.5
    return lab[[ID, "delta", "event_time_weeks"]]


def build_panel_at_gap(con, gap_days: int) -> pd.DataFrame:
    """Reconstruct the weekly counting-process panel at an arbitrary churn gap
    by REUSING the Stage-B feature-engineering functions (no reimplementation).

    The canonical ``ev_panel_weekly`` is truncated at each user's 90-day event,
    so TV-Cox cannot be fit at gap = 120 from it (the at-risk window extends for
    users whose first >90d gap is <=120d). We therefore rebuild the panel with a
    gap-``g`` backbone: the enrollment metadata / early-window anchors are
    gap-independent (taken from the existing backbone), while event_time_weeks
    and delta are re-derived at gap ``g``. Stage-B's ``build_panel`` then
    recomputes every weekly trajectory feature over the correct at-risk horizon.
    Nothing is written back to the canonical tables (read-only connection).
    """
    shared_cfg, _ = B.load_configs()
    tx, weather_raw, backbone = B.load_raw(con)     # SELECT-only
    tx = B.enrich_tou(tx)
    weekly_weather = B.build_weekly_weather(weather_raw)

    # Re-derive (delta, event_time_weeks) at gap ``g`` from raw sessions.
    lab = derive_labels(
        con.execute('SELECT UserID, "Order creation time" AS ts FROM raw_transactions').fetchdf()
           .assign(ts=lambda d: pd.to_datetime(d["ts"])),
        gap_days,
    )
    bb = backbone.drop(columns=["event_time_weeks", "delta"]).merge(lab, on=ID, how="inner")
    # build_panel needs a churn_date column; not used for TV-Cox truncation here.
    if "churn_date" not in bb.columns:
        bb["churn_date"] = pd.NaT

    panel = B.build_panel(tx, bb, weekly_weather, shared_cfg)
    # Attach gap-independent early-window anchors used by TVCOX_NUM.
    anchors = backbone[[ID, "kwh_first_4_weeks", "sessions_first_4_weeks"]].drop_duplicates(ID)
    panel = panel.drop(columns=[c for c in ["kwh_first_4_weeks", "sessions_first_4_weeks"]
                                if c in panel.columns], errors="ignore")
    panel = panel.merge(anchors, on=ID, how="left")
    return panel


def _prep(cat, num):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ], remainder="drop", verbose_feature_names_out=True)


def harrell(e, t, r):
    return float(concordance_index_censored(np.asarray(e, bool), np.asarray(t, float), np.asarray(r, float))[0])


def fit_static(train, test, lab):
    _drop = ["delta", "event_time_weeks", "duration", "event"]
    train = train.drop(columns=[c for c in _drop if c in train.columns])
    test = test.drop(columns=[c for c in _drop if c in test.columns])
    tr = train.merge(lab, on=ID, how="inner").dropna(subset=["event_time_weeks"])
    te = test.merge(lab, on=ID, how="inner").dropna(subset=["event_time_weeks"])
    pre = _prep(["location_group"], STATIC_NUM)
    Xtr = pre.fit_transform(tr[STATIC_NUM + ["location_group"]])
    Xte = pre.transform(te[STATIC_NUM + ["location_group"]])
    names = [f"f{i}" for i in range(Xtr.shape[1])]
    dtr = pd.DataFrame(Xtr, columns=names); dtr["T"] = tr["event_time_weeks"].to_numpy(); dtr["E"] = tr["delta"].to_numpy()
    cph = CoxPHFitter(penalizer=0.05)
    cph.fit(dtr, duration_col="T", event_col="E")
    risk = cph.predict_partial_hazard(pd.DataFrame(Xte, columns=names)).to_numpy()
    return harrell(te["delta"], te["event_time_weeks"], risk), len(tr), len(te), float(tr["delta"].mean()), float(te["delta"].mean())


def fit_tvcox(panel_tr, panel_te, lab, gap_days):
    # Truncate counting process at re-derived event time; requires gap<=90 (panel truncated at 90d event).
    def build(panel):
        p = panel.merge(lab.rename(columns={"event_time_weeks": "et_new", "delta": "delta_new"}), on=ID, how="inner")
        p = p[p["week"] < p["et_new"] + 1e-9].sort_values([ID, "week"]).copy()
        p["start"] = p["week"].astype(float)
        p["stop"] = p["week"].astype(float) + 1.0
        # cap last interval at et_new, set event there
        grp = p.groupby(ID, sort=False)
        last_idx = grp.tail(1).index
        p["event"] = 0
        p.loc[last_idx, "stop"] = np.minimum(p.loc[last_idx, "stop"], p.loc[last_idx, "et_new"])
        p.loc[last_idx, "event"] = p.loc[last_idx, "delta_new"].astype(int)
        p = p[p["stop"] > p["start"]].copy()
        return p
    tr = build(panel_tr); te = build(panel_te)
    pre = _prep(["location_group"], TVCOX_NUM)
    Xtr = pre.fit_transform(tr[TVCOX_NUM + ["location_group"]])
    Xte = pre.transform(te[TVCOX_NUM + ["location_group"]])
    names = [f"f{i}" for i in range(Xtr.shape[1])]
    dtr = pd.DataFrame(Xtr, columns=names)
    dtr[ID] = tr[ID].to_numpy(); dtr["start"] = tr["start"].to_numpy(); dtr["stop"] = tr["stop"].to_numpy(); dtr["event"] = tr["event"].to_numpy()
    ctv = CoxTimeVaryingFitter(penalizer=0.001)
    ctv.fit(dtr, id_col=ID, start_col="start", stop_col="stop", event_col="event", show_progress=False)
    # test: terminal-row partial hazard as risk score; label = (delta_new, et_new) per user
    dte = pd.DataFrame(Xte, columns=names); dte[ID] = te[ID].to_numpy()
    lp = (dte[names].to_numpy() @ ctv.params_.to_numpy())
    dte["lp"] = lp
    term = te.groupby(ID, sort=False).tail(1)
    risk = dte.groupby(ID, sort=False)["lp"].last().reindex(term[ID]).to_numpy()
    ev = term["delta_new"].to_numpy(); tt = term["et_new"].to_numpy()
    return harrell(ev, tt, risk), dtr[ID].nunique(), len(term), float(dtr["event"].mean()), float(ev.mean())


def main() -> None:
    con = duckdb.connect(str(DUCKDB), read_only=True)
    tx = con.execute('SELECT UserID, "Order creation time" AS ts FROM raw_transactions').fetchdf()
    tx["ts"] = pd.to_datetime(tx["ts"])
    strain = con.execute("SELECT * FROM ev_enrollment_static_train").fetchdf()
    stest = con.execute("SELECT * FROM ev_enrollment_static_test").fetchdf()
    tr_ids = con.execute("SELECT UserID FROM ev_train_ids").fetchdf()[ID].astype(int).tolist()
    te_ids = con.execute("SELECT UserID FROM ev_test_ids").fetchdf()[ID].astype(int).tolist()
    panel = con.execute("SELECT * FROM ev_panel_weekly").fetchdf()
    for d in (strain, stest, panel):
        d[ID] = pd.to_numeric(d[ID], errors="coerce").astype("Int64")
    # Canonical 90d panel (used directly for g<=90).
    panel_tr = panel[panel[ID].isin(tr_ids)].copy()
    panel_te = panel[panel[ID].isin(te_ids)].copy()

    rows = []
    for g in THRESHOLDS:
        lab = derive_labels(tx, g)
        lab[ID] = lab[ID].astype("Int64")
        cs, ntr, nte, cr_tr, cr_te = fit_static(strain, stest, lab)
        rows.append({"gap_days": g, "model": "Static-Cox (re-trained)", "C_index": round(cs, 4),
                     "train_churn_rate": round(cr_tr, 3), "test_churn_rate": round(cr_te, 3)})
        print(f"[G={g}] Static-Cox C={cs:.4f}  churn tr/te={cr_tr:.3f}/{cr_te:.3f}")

        # TV-Cox: for g<=90 the canonical panel is a valid superset; for g=120 the
        # at-risk window extends beyond the 90d truncation, so rebuild the panel.
        if g <= 90:
            g_panel_tr, g_panel_te = panel_tr, panel_te
        else:
            print(f"[G={g}] Rebuilding weekly panel at gap={g} (Stage-B reuse) ...", flush=True)
            gpanel = build_panel_at_gap(con, g)
            gpanel[ID] = pd.to_numeric(gpanel[ID], errors="coerce").astype("Int64")
            g_panel_tr = gpanel[gpanel[ID].isin(tr_ids)].copy()
            g_panel_te = gpanel[gpanel[ID].isin(te_ids)].copy()
        try:
            ctv_c, ntr2, nte2, ev_rate, te_rate = fit_tvcox(g_panel_tr, g_panel_te, lab, g)
            rows.append({"gap_days": g, "model": "TV-Cox (re-trained)", "C_index": round(ctv_c, 4),
                         "train_churn_rate": round(ev_rate, 3), "test_churn_rate": round(te_rate, 3)})
            print(f"[G={g}] TV-Cox    C={ctv_c:.4f}  (test churn rate={te_rate:.3f})")
        except Exception as exc:
            import traceback; traceback.print_exc()
            rows.append({"gap_days": g, "model": "TV-Cox (re-trained)", "C_index": np.nan,
                         "train_churn_rate": np.nan, "test_churn_rate": np.nan})
            print(f"[G={g}] TV-Cox FAILED: {exc}")
    con.close()
    out = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(TABLES_DIR / "table_label_gap_retrain.csv", index=False)
    print("\n" + out.to_string(index=False))
    print(f"[WROTE] {TABLES_DIR / 'table_label_gap_retrain.csv'}")


if __name__ == "__main__":
    main()
