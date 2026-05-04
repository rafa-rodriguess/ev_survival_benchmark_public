from __future__ import annotations

"""Stage E — Post-hoc audits: stratified C-index, Brier, and cohort breakdowns.

Audit axes
----------
E1  C-index by location_group (Highway / Leisure / Urban_commercial /
    Industrial_business / Transit / Institutional)
E2  C-index by temperature quartile (cold / mild / warm / hot)
    Boundaries from test-set quartiles of avg_temp_first_4_weeks
E3  C-index by COVID entry cohort (Q1-2020 entrants vs rest)
E4  C-index by TOU peak fraction tertile (low / medium / high)
    User-level peak fraction = mean(tou_peak_fraction) from their panel rows
E5  Naive Brier at W=52 by location_group for models with survival curves
    (Uses P(T>52) predicted by each model; no IPCW applied per stratum —
    noted as limitation. Full IPCW requires stratum-specific censoring
    distribution estimation, deferred to Stage F.)
E6  Summary table — per-stratum C-index across all five champion models

Champion models evaluated in all audits
----------------------------------------
  D04   — Cox PH static (Família B baseline)
  D04c  — TV-Cox Andersen-Gill (best solo dynamic)
  D05   — DeepSurv (best static neural)
  D09   — Random Survival Forest (best static tree)
  D19E5 — ElasticNet-Cox Ensemble (champion, C-index=0.8926)

Output DuckDB tables
--------------------
  ev_e1_cindex_by_location
  ev_e2_cindex_by_temp_quartile
  ev_e3_cindex_by_covid_cohort
  ev_e4_cindex_by_tou_tier
  ev_e5_brier_by_location
  ev_e6_summary
  ev_e_posthoc_metadata
"""

import json
import os as _os
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index as ci_fn
from scipy.stats import chi2 as _chi2_dist
from ev_exec_log import log_exec

if sys.version_info >= (3, 11):
    import tomllib as toml_reader
else:
    import tomli as toml_reader

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STAGE_ID = "E"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent

SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"

_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")
_SPLIT_LABEL = "c2" if _SPLIT else "c1"

DURATION_COL = "event_time_weeks"
EVENT_COL = "delta"
ID_COL = "UserID"

# Temperature quartile boundaries (from test set av_temp_first_4_weeks)
TEMP_Q25 = 12.06
TEMP_Q50 = 20.11
TEMP_Q75 = 25.99

# Champion models: (stage_id, pred_risk_col)
# pred_risk_52w is P(churn risk at W=52); higher = more likely to churn sooner
# For D04c and D04 we use 'partial_hazard' / 'log_partial_hazard' as risk score;
# for D19B we use lp_meta.
CHAMPION_MODELS: list[dict] = [
    {
        "model": "D04",
        "table": "ev_d04_test_predictions",
        "risk_col": "log_partial_hazard",
        "surv_52w_col": "pred_survival_52w",
        "label": "Cox PH Static",
    },
    {
        "model": "D04c",
        "table": "ev_d04c_test_predictions",
        "risk_col": "partial_hazard",
        "surv_52w_col": "pred_survival_52w",
        "label": "TV-Cox Andersen-Gill",
    },
    {
        "model": "D05",
        "table": "ev_d05_test_predictions",
        "risk_col": "log_risk",
        "surv_52w_col": "pred_survival_52w",
        "label": "DeepSurv",
    },
    {
        "model": "D09",
        "table": "ev_d09_test_predictions",
        "risk_col": "pred_risk_52w",
        "surv_52w_col": "pred_survival_52w",
        "label": "Random Survival Forest",
    },
    {
        "model": "D19E5",
        "table": "ev_d19e5_test_predictions",
        "risk_col": "lp_ensemble_e5",
        "surv_52w_col": None,
        "label": "ElasticNet-Cox Ensemble",
    },
]


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log_block(block: str, title: str) -> None:
    print(f"\n[START] {STAGE_ID}.{block} — {_ts()}")
    print("# " + "=" * 62)
    print(f"# {block} — {title}")
    print("# " + "=" * 62, flush=True)


def log_end(block: str) -> None:
    print(f"[END]   {STAGE_ID}.{block} — {_ts()}", flush=True)


def log(msg: str) -> None:
    print(f"  [E] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
def load_context() -> dict:
    with open(PROJECT_ROOT / SHARED_CONFIG_FILE, "rb") as f:
        shared = toml_reader.load(f)
    output_dir = PROJECT_ROOT / shared["paths"]["output_dir"]
    duckdb_path = output_dir / shared["paths"]["duckdb_filename"]
    return {"duckdb_path": duckdb_path}


def require_tables(con: duckdb.DuckDBPyConnection, tables: list[str]) -> None:
    existing = set(con.execute("SHOW TABLES").fetchdf()["name"].tolist())
    missing = [t for t in tables if t not in existing]
    if missing:
        raise FileNotFoundError(f"{STAGE_ID}: missing DuckDB table(s): {', '.join(missing)}")


def materialize(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, tbl: str) -> None:
    con.execute(f"DROP TABLE IF EXISTS {tbl}")
    con.register("_tmp", df)
    con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM _tmp")
    con.unregister("_tmp")
    n = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    log(f"→ {tbl}: {n:,} rows")


# ---------------------------------------------------------------------------
# Core: load champion predictions merged with strata
# ---------------------------------------------------------------------------
def load_champion_predictions(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Load each champion model's test predictions and join with static strata."""
    # Detectar se a tabela tem a coluna covid_entry_cohort
    _cols = con.execute(f"DESCRIBE ev_enrollment_static_test{_SPLIT}").fetchdf()["column_name"].tolist()
    _covid_col = "s.covid_entry_cohort," if "covid_entry_cohort" in _cols else "NULL AS covid_entry_cohort,"

    static = con.execute(
        f"""
        SELECT s.UserID, s.location_group, s.avg_temp_first_4_weeks,
               s.{DURATION_COL}, s.{EVENT_COL}, {_covid_col}
               COALESCE(p.mean_tou_peak_fraction, 0.0) AS tou_peak_fraction
        FROM ev_enrollment_static_test{_SPLIT} s
        LEFT JOIN (
            SELECT UserID, AVG(tou_peak_fraction) AS mean_tou_peak_fraction
            FROM ev_panel_weekly{_SPLIT}
            WHERE CAST(UserID AS VARCHAR) IN (SELECT CAST(UserID AS VARCHAR) FROM ev_test_ids{_SPLIT})
            GROUP BY UserID
        ) p ON s.UserID = p.UserID
        """
    ).fetchdf()

    # Temperature quartile label
    def temp_quartile(t: float) -> str:
        if pd.isna(t):
            return "unknown"
        if t < TEMP_Q25:
            return "cold"
        if t < TEMP_Q50:
            return "mild"
        if t < TEMP_Q75:
            return "warm"
        return "hot"

    static["temp_quartile"] = static["avg_temp_first_4_weeks"].apply(temp_quartile)

    # TOU peak tier: low / medium / high (terciles on test set)
    q33 = static["tou_peak_fraction"].quantile(0.33)
    q67 = static["tou_peak_fraction"].quantile(0.67)

    def tou_tier(x: float) -> str:
        if pd.isna(x):
            return "unknown"
        if x <= q33:
            return "low_peak"
        if x <= q67:
            return "medium_peak"
        return "high_peak"

    static["tou_tier"] = static["tou_peak_fraction"].apply(tou_tier)
    static["covid_label"] = static["covid_entry_cohort"].apply(
        lambda x: "Q1-2020" if x == 1 else "other_cohort"
    )

    results: dict[str, pd.DataFrame] = {}
    for spec in CHAMPION_MODELS:
        tbl = f'{spec["table"]}{_SPLIT}'
        available = set(con.execute("SHOW TABLES").fetchdf()["name"].tolist())
        if tbl not in available:
            log(f"  SKIP {spec['model']} — table {tbl} not found")
            continue

        preds = con.execute(
            f"SELECT CAST(UserID AS BIGINT) AS UserID, {spec['risk_col']} AS risk_score"
            + (f", {spec['surv_52w_col']} AS surv_52w" if spec["surv_52w_col"] else "")
            + f" FROM {tbl}"
        ).fetchdf()

        merged = static.merge(preds, on="UserID", how="inner")
        merged["model"] = spec["model"]
        merged["model_label"] = spec["label"]
        merged["split_variant"] = _SPLIT_LABEL
        results[spec["model"]] = merged
        log(f"  {spec['model']}: {len(merged):,} rows merged")

    return results


# ---------------------------------------------------------------------------
# Core: C-index by stratum column
# ---------------------------------------------------------------------------
def cindex_by_stratum(
    df: pd.DataFrame,
    stratum_col: str,
) -> pd.DataFrame:
    rows = []
    for stratum_val, grp in df.groupby(stratum_col):
        n = len(grp)
        n_events = int(grp[EVENT_COL].sum())
        if n_events < 5 or n < 20:
            ci = float("nan")
        else:
            try:
                # risk_score: higher = more risk = shorter duration
                # ci_fn expects: higher score → longer survival → negate
                ci = ci_fn(grp[DURATION_COL], -grp["risk_score"], grp[EVENT_COL].astype(bool))
            except Exception:
                ci = float("nan")
        rows.append({
            stratum_col: stratum_val,
            "n": n,
            "n_events": n_events,
            "c_index": round(float(ci), 4) if not np.isnan(ci) else None,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Core: Naive Brier@52w by stratum (no IPCW)
# ---------------------------------------------------------------------------
def brier_by_stratum(
    df: pd.DataFrame,
    stratum_col: str,
    horizon: int = 52,
) -> pd.DataFrame:
    if "surv_52w" not in df.columns:
        return pd.DataFrame()
    rows = []
    for stratum_val, grp in df.groupby(stratum_col):
        grp = grp.dropna(subset=["surv_52w"])
        n = len(grp)
        if n < 20:
            continue
        # Binary outcome: churned by W=52?
        y_true = ((grp[EVENT_COL] == 1) & (grp[DURATION_COL] <= horizon)).astype(float).values
        pred_churn = 1.0 - grp["surv_52w"].values  # P(churn ≤ 52w)
        brier = float(np.mean((pred_churn - y_true) ** 2))
        rows.append({
            stratum_col: stratum_val,
            "n": n,
            "brier_52w_naive": round(brier, 4),
            "note": "naive Brier without IPCW per stratum",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# GRP-4: Cross-split comparison (C1 user-stratified vs C2 chronological)
# ---------------------------------------------------------------------------
def compare_splits_e(con: duckdb.DuckDBPyConnection) -> None:
    """Compare E6 overall C-index across C1 and C2 splits for all champion models.
    Gracefully skips if either split's E6 summary table is not yet available.
    Produces ev_e_split_comparison (no _SPLIT suffix — joint cross-split table).
    """
    log_block("SPLIT_CMP", "C1 vs C2 audit comparison (E6 overall C-index)")
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if "ev_e6_summary" not in tables or "ev_e6_summary_c2" not in tables:
        log("compare_splits_e: ev_e6_summary or ev_e6_summary_c2 not available — skipping")
        log_end("SPLIT_CMP")
        return
    df_c1 = con.execute(
        "SELECT model, model_label, overall_c_index, n_test, n_events"
        " FROM ev_e6_summary"
    ).fetchdf()
    df_c2 = con.execute(
        "SELECT model, overall_c_index AS c_index_c2 FROM ev_e6_summary_c2"
    ).fetchdf()
    cmp = df_c1.merge(df_c2, on="model", how="inner")
    cmp.rename(columns={"overall_c_index": "c_index_c1"}, inplace=True)
    cmp["delta_c2_minus_c1"] = cmp["c_index_c2"] - cmp["c_index_c1"]
    cmp = cmp.sort_values("c_index_c1", ascending=False).reset_index(drop=True)

    log(f"  {len(cmp)} models in common across C1 and C2")
    for _, r in cmp.iterrows():
        log(f"  {r['model']:15s}  C1={r['c_index_c1']:.4f}  C2={r['c_index_c2']:.4f}  Δ={r['delta_c2_minus_c1']:+.4f}")

    materialize(con, cmp, "ev_e_split_comparison")
    log_end("SPLIT_CMP")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    log_block("INIT", "Stage E Post-hoc Audits")

    ctx = load_context()
    con = duckdb.connect(str(ctx["duckdb_path"]))
    require_tables(con, [f"ev_enrollment_static_test{_SPLIT}", f"ev_test_ids{_SPLIT}", f"ev_panel_weekly{_SPLIT}"])
    log_end("INIT")

    # -----------------------------------------------------------------------
    log_block("LOAD", "Load champion predictions + strata")
    champion_preds = load_champion_predictions(con)
    if not champion_preds:
        raise RuntimeError("No champion predictions found — run D04/D04c/D05/D09/D19F first.")
    log_end("LOAD")

    # -----------------------------------------------------------------------
    log_block("E1", "C-index by location_group")
    e1_rows = []
    for model_key, df in champion_preds.items():
        sub = cindex_by_stratum(df, "location_group")
        sub["model"] = model_key
        sub["model_label"] = df["model_label"].iloc[0]
        e1_rows.append(sub)
    e1 = pd.concat(e1_rows, ignore_index=True)
    materialize(con, e1, f"ev_e1_cindex_by_location{_SPLIT}")

    print("\n=== E1 C-index by location_group ===")
    pivot = e1.pivot_table(index="location_group", columns="model", values="c_index", aggfunc="first")
    print(pivot.to_string())
    log_end("E1")

    # -----------------------------------------------------------------------
    log_block("E2", "C-index by temperature quartile")
    e2_rows = []
    for model_key, df in champion_preds.items():
        sub = cindex_by_stratum(df, "temp_quartile")
        sub["model"] = model_key
        sub["model_label"] = df["model_label"].iloc[0]
        e2_rows.append(sub)
    e2 = pd.concat(e2_rows, ignore_index=True)
    materialize(con, e2, f"ev_e2_cindex_by_temp_quartile{_SPLIT}")

    print("\n=== E2 C-index by temperature quartile ===")
    pivot2 = e2.pivot_table(index="temp_quartile", columns="model", values="c_index", aggfunc="first")
    print(pivot2.to_string())
    log_end("E2")

    # -----------------------------------------------------------------------
    log_block("E3", "C-index by COVID cohort")
    e3_rows = []
    for model_key, df in champion_preds.items():
        sub = cindex_by_stratum(df, "covid_label")
        sub["model"] = model_key
        sub["model_label"] = df["model_label"].iloc[0]
        e3_rows.append(sub)
    e3 = pd.concat(e3_rows, ignore_index=True)
    materialize(con, e3, f"ev_e3_cindex_by_covid_cohort{_SPLIT}")

    print("\n=== E3 C-index by COVID cohort ===")
    pivot3 = e3.pivot_table(index="covid_label", columns="model", values="c_index", aggfunc="first")
    print(pivot3.to_string())
    log_end("E3")

    # -----------------------------------------------------------------------
    log_block("E4", "C-index by TOU peak tier")
    e4_rows = []
    for model_key, df in champion_preds.items():
        sub = cindex_by_stratum(df, "tou_tier")
        sub["model"] = model_key
        sub["model_label"] = df["model_label"].iloc[0]
        e4_rows.append(sub)
    e4 = pd.concat(e4_rows, ignore_index=True)
    materialize(con, e4, f"ev_e4_cindex_by_tou_tier{_SPLIT}")

    print("\n=== E4 C-index by TOU peak tier ===")
    pivot4 = e4.pivot_table(index="tou_tier", columns="model", values="c_index", aggfunc="first")
    print(pivot4.to_string())
    log_end("E4")

    # -----------------------------------------------------------------------
    log_block("E5", "Naive Brier@52w by location_group")
    e5_rows = []
    for model_key, df in champion_preds.items():
        sub = brier_by_stratum(df, "location_group")
        if sub.empty:
            continue
        sub["model"] = model_key
        sub["model_label"] = df["model_label"].iloc[0]
        e5_rows.append(sub)

    if e5_rows:
        e5 = pd.concat(e5_rows, ignore_index=True)
        materialize(con, e5, f"ev_e5_brier_by_location{_SPLIT}")
        print("\n=== E5 Naive Brier@52w by location_group ===")
        pivot5 = e5.pivot_table(index="location_group", columns="model", values="brier_52w_naive", aggfunc="first")
        print(pivot5.to_string())
    else:
        log("E5 skipped — no models with survival curves found")
    log_end("E5")

    # -----------------------------------------------------------------------
    log_block("E6", "Summary — overall C-index spread and equity flag")

    # Flag strata where any model has C-index <0.55 (near-random)
    equity_flags = []
    for _, row in e1.iterrows():
        if row["c_index"] is not None and row["c_index"] < 0.55:
            equity_flags.append({
                "audit": "E1_location",
                "stratum": row["location_group"],
                "model": row["model"],
                "c_index": row["c_index"],
                "flag": "below_0.55_threshold",
            })
    for _, row in e2.iterrows():
        if row["c_index"] is not None and row["c_index"] < 0.55:
            equity_flags.append({
                "audit": "E2_temp",
                "stratum": row["temp_quartile"],
                "model": row["model"],
                "c_index": row["c_index"],
                "flag": "below_0.55_threshold",
            })

    summary_rows = []
    for model_key, df in champion_preds.items():
        n_events = int(df[EVENT_COL].sum())
        try:
            overall_ci = ci_fn(df[DURATION_COL], -df["risk_score"], df[EVENT_COL].astype(bool))
        except Exception:
            overall_ci = float("nan")

        e1_sub = e1[e1["model"] == model_key]["c_index"].dropna()
        range_by_location = round(float(e1_sub.max() - e1_sub.min()), 4) if len(e1_sub) > 1 else None
        min_loc = e1[e1["model"] == model_key].dropna(subset=["c_index"])["c_index"].min()

        summary_rows.append({
            "model": model_key,
            "model_label": df["model_label"].iloc[0],
            "n_test": len(df),
            "n_events": n_events,
            "overall_c_index": round(float(overall_ci), 4),
            "c_index_range_by_location": range_by_location,
            "min_c_index_any_location": round(float(min_loc), 4) if not np.isnan(min_loc) else None,
            "equity_concern": min_loc < 0.55 if not np.isnan(min_loc) else False,
        })

    e6 = pd.DataFrame(summary_rows)
    materialize(con, e6, f"ev_e6_summary{_SPLIT}")

    print("\n=== E6 Champion Model Summary ===")
    print(e6[["model", "model_label", "overall_c_index", "c_index_range_by_location",
               "min_c_index_any_location", "equity_concern"]].to_string(index=False))

    if equity_flags:
        print(f"\n  EQUITY FLAGS ({len(equity_flags)} strata below 0.55):")
        for flag in equity_flags:
            print(f"    {flag['audit']} | {flag['stratum']} | {flag['model']} | C={flag['c_index']}")
    else:
        print("\n  No equity flags — all strata above C-index=0.55 threshold")

    log_end("E6")

    # -----------------------------------------------------------------------
    log_block("E7", "Reliability diagrams + ACE + d-calibration (D04c / D03c / D05)")
    E7_MODELS = [
        {"model": "D04c", "table": "ev_d04c_test_predictions", "label": "TV-Cox"},
        {"model": "D03c", "table": "ev_d03c_test_predictions", "label": "PC-Hazard"},
        {"model": "D05",  "table": "ev_d05_test_predictions",  "label": "DeepSurv"},
    ]
    E7_HORIZONS = [12, 24, 52]
    N_BINS_E7 = 10

    available_tables_e7 = set(con.execute("SHOW TABLES").fetchdf()["name"].tolist())

    e7_cal_rows: list[dict] = []
    e7_summary_rows: list[dict] = []

    for m_spec in E7_MODELS:
        m_tbl   = f"{m_spec['table']}{_SPLIT}"
        m_name  = m_spec["model"]
        m_label = m_spec["label"]
        if m_tbl not in available_tables_e7:
            log(f"  SKIP {m_name} — table {m_tbl} not found")
            continue
        tbl_cols = set(
            con.execute(
                f"SELECT column_name FROM information_schema.columns WHERE table_name='{m_tbl}'"
            ).fetchdf()["column_name"].tolist()
        )
        for h in E7_HORIZONS:
            surv_col = f"pred_survival_{h}w"
            if surv_col not in tbl_cols:
                log(f"  SKIP {m_name} h={h} — column {surv_col} not found")
                continue
            try:
                df_h = con.execute(
                    f"SELECT CAST(p.UserID AS BIGINT) AS UserID,"
                    f"       p.{surv_col} AS pred_surv,"
                    f"       s.{DURATION_COL}, s.{EVENT_COL}"
                    f" FROM {m_tbl} p"
                    f" JOIN ev_enrollment_static_test{_SPLIT} s"
                    f"   ON CAST(p.UserID AS BIGINT) = s.UserID"
                ).fetchdf()
                # Evaluable: event before h, or survived past h
                df_h = df_h[
                    ((df_h[EVENT_COL] == 1) & (df_h[DURATION_COL] <= h))
                    | (df_h[DURATION_COL] >= h)
                ].dropna(subset=["pred_surv"]).copy()
                if len(df_h) < 30:
                    log(f"  SKIP {m_name} h={h} — only {len(df_h)} evaluable rows")
                    continue
                pred_risk = 1.0 - df_h["pred_surv"].to_numpy(dtype=float)
                obs = (
                    (df_h[EVENT_COL] == 1) & (df_h[DURATION_COL] <= h)
                ).astype(float).to_numpy()
                # Bin by decile
                bin_edges = np.quantile(pred_risk, np.linspace(0, 1, N_BINS_E7 + 1))
                bin_edges[0] -= 1e-9
                bin_edges[-1] += 1e-9
                bin_labels = np.digitize(pred_risk, bin_edges) - 1
                cal_bins: list[dict] = []
                for b in range(N_BINS_E7):
                    mask_b = bin_labels == b
                    if mask_b.sum() < 3:
                        continue
                    n_b       = int(mask_b.sum())
                    mean_pred = float(pred_risk[mask_b].mean())
                    obs_rate  = float(obs[mask_b].mean())
                    cal_bins.append({"bin": b, "n": n_b,
                                     "mean_pred": mean_pred, "obs_rate": obs_rate})
                    e7_cal_rows.append({"model": m_name, "label": m_label,
                                        "horizon_week": h, "bin": b, "n": n_b,
                                        "mean_pred": round(mean_pred, 5),
                                        "obs_rate": round(obs_rate, 5)})
                if not cal_bins:
                    continue
                cal_arr = pd.DataFrame(cal_bins)
                ace = float(np.mean(np.abs(cal_arr["mean_pred"] - cal_arr["obs_rate"])))
                # D-calibration: Hosmer-Lemeshow chi-squared
                expected = cal_arr["n"] * cal_arr["mean_pred"]
                observed = cal_arr["n"] * cal_arr["obs_rate"]
                denom    = expected.clip(lower=1.0)
                chi2_stat = float(((observed - expected) ** 2 / denom).sum())
                df_chi2   = max(len(cal_arr) - 2, 1)
                p_val     = float(1.0 - _chi2_dist.cdf(chi2_stat, df_chi2))
                log(f"  {m_name} h={h:2d}w: ACE={ace:.4f}  chi2={chi2_stat:.2f}  p={p_val:.4f}  n={len(df_h):,}")
                e7_summary_rows.append({
                    "model": m_name, "label": m_label, "horizon_week": h,
                    "n_evaluable": len(df_h),
                    "ace": round(ace, 5),
                    "chi2_dcal": round(chi2_stat, 3),
                    "df_dcal": df_chi2,
                    "p_dcal": round(p_val, 4),
                })
            except Exception as exc:
                log(f"  WARN {m_name} h={h}: {exc}")

    if e7_cal_rows:
        e7_cal_df = pd.DataFrame(e7_cal_rows)
        materialize(con, e7_cal_df, f"ev_e7_calibration_by_horizon{_SPLIT}")
        e7_sum_df = pd.DataFrame(e7_summary_rows)
        materialize(con, e7_sum_df, f"ev_e7_calibration_summary{_SPLIT}")
        print("\n=== E7 Calibration Summary (ACE + d-calibration) ===")
        print(e7_sum_df[["model", "horizon_week", "ace", "chi2_dcal", "p_dcal"]].to_string(index=False))
    else:
        log("E7 skipped — no calibration data found (run D04c/D03c/D05 first)")
    log_end("E7")

    # -----------------------------------------------------------------------
    log_block("META", "Store audit metadata")
    meta_rows = []
    for spec in CHAMPION_MODELS:
        model = spec["model"]
        found = model in champion_preds
        meta_rows.append({
            "stage": STAGE_ID,
            "model": model,
            "model_label": spec["label"],
            "available": found,
            "n_audit_axes": 4 if found else 0,
            "run_ts": _ts(),
        })
    meta_df = pd.DataFrame(meta_rows)
    materialize(con, meta_df, f"ev_e_posthoc_metadata{_SPLIT}")
    log_end("META")

    compare_splits_e(con)

    print(f"\n[STAGE E COMPLETE] {_ts()}")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
