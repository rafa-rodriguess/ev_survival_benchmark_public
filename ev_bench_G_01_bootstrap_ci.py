"""
ev_bootstrap_ci.py
==================
Bootstrap 95% confidence intervals for the EV survival benchmark.

Protocol
--------
- 200 resamples, user-level sampling with replacement.
- Frozen predictions: NO model refit. Reads stored test predictions from DuckDB.
- Captured variance: user-sampling variance only (not model estimation variance).
- C-index (Harrell) via sksurv.concordance_index_censored:
    * D04c TV-Cox    → risk = partial_hazard    (matches stored point estimate exactly)
    * D19E5 Ensemble → risk = lp_ensemble_e5     (matches stored point estimate exactly)
    * D03c/D05/D09   → C-index NOT bootstrapped (stored metric uses pycox TD-concordance
                        on full survival curves, which are not in DuckDB; see note in Table C2)
- IBS via sksurv.brier_score at 5 stored horizons {4,8,12,24,52}w:
    * D03c, D05, D09 → 5-horizon trapezoidal approximation (vs stored: Δ ≤ 0.0007)
    * D04c, D19E5    → IBS not applicable (IBS=NaN in stored metrics)

Outputs
-------
DuckDB table: ev_bootstrap_ci
    model_id, metric, ci_lower_025, point_estimate, ci_upper_975, n_boot, method_note

Run: python3 ev_bootstrap_ci.py
"""

from __future__ import annotations

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored, brier_score as sksurv_brier
from ev_exec_log import log_exec
import os as _os
SCRIPT_NAME = Path(__file__).name

_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")
_SPLIT_LABEL = "c2" if _SPLIT else "c1"

DUCKDB_PATH = "outputs_ev/ev_benchmark.duckdb"
N_BOOT = 200
SEED = 42
HORIZONS = np.array([4.0, 8.0, 12.0, 24.0, 52.0], dtype=float)

SURV_COLS = [
    "pred_survival_4w",
    "pred_survival_8w",
    "pred_survival_12w",
    "pred_survival_24w",
    "pred_survival_52w",
]


def _make_struct(event: np.ndarray, duration: np.ndarray) -> np.ndarray:
    """Build sksurv structured array."""
    return np.array(
        [(bool(e), float(d)) for e, d in zip(event, duration)],
        dtype=[("event", bool), ("duration", float)],
    )


def _bootstrap_cindex(
    event: np.ndarray,
    duration: np.ndarray,
    risk: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Return (ci_lower_2.5, point_estimate, ci_upper_97.5) for C-index."""
    n = len(event)
    point = concordance_index_censored(event.astype(bool), duration, risk)[0]
    boot_vals = []
    for _ in range(N_BOOT):
        idx = rng.choice(n, size=n, replace=True)
        try:
            c = concordance_index_censored(
                event[idx].astype(bool), duration[idx], risk[idx]
            )[0]
            boot_vals.append(c)
        except Exception:
            pass  # rare degenerate resample; skip
    boot_vals = np.array(boot_vals)
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return float(lo), float(point), float(hi)


def _bootstrap_ibs(
    event: np.ndarray,
    duration: np.ndarray,
    surv: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Return (ci_lower_2.5, point_estimate, ci_upper_97.5) for IBS.

    Horizons are clipped to the actual follow-up range of the data so that
    this function works for both C1 (max ~104w) and C2 (max ~21w) splits.
    """
    n = len(event)
    # Clip horizons to valid range: sksurv requires times < max(duration)
    t_max = float(duration.max())
    horizons = HORIZONS[HORIZONS < t_max]
    if len(horizons) < 2:
        raise ValueError(
            f"Not enough valid horizons within follow-up max_t={t_max:.2f}w "
            f"(HORIZONS={HORIZONS.tolist()})"
        )
    # Also need to subset surv columns to the valid horizons
    horizon_indices = [i for i, h in enumerate(HORIZONS) if h < t_max]
    surv_valid = surv[:, horizon_indices]
    struct_full = _make_struct(event, duration)
    _, bs_full = sksurv_brier(struct_full, struct_full, surv_valid, horizons)
    point = float(
        np.trapezoid(bs_full, horizons) / (horizons[-1] - horizons[0])
    )
    boot_vals = []
    for _ in range(N_BOOT):
        idx = rng.choice(n, size=n, replace=True)
        try:
            struct_s = _make_struct(event[idx], duration[idx])
            _, bs = sksurv_brier(struct_full, struct_s, surv_valid[idx], horizons)
            ibs = float(
                np.trapezoid(bs, horizons) / (horizons[-1] - horizons[0])
            )
            boot_vals.append(ibs)
        except Exception:
            pass
    boot_vals = np.array(boot_vals)
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return float(lo), float(point), float(hi)


def compute_early_exit_masking(con: duckdb.DuckDBPyConnection) -> None:
    """GRP-3: C-index on users whose last-week recency < 60 days.

    Filters out users who are "near-threshold" (recency >= 60 days at last
    observation), quantifying how much trivially departing users inflate
    global concordance.  Writes ev_early_exit_masked_cindex{_SPLIT}.
    """
    RECENCY_THRESHOLD = 60.0
    print(f"\n[early_exit_masking] recency_threshold={RECENCY_THRESHOLD} days")

    # Last-week recency for each test user from the panel
    panel_table = f"ev_panel_weekly{_SPLIT}"
    test_ids_table = f"ev_test_ids{_SPLIT}"
    try:
        last_recency = con.execute(
            f"SELECT CAST(p.UserID AS VARCHAR) AS UserID, p.recency "
            f"FROM {panel_table} p "
            f"JOIN {test_ids_table} t ON p.UserID = t.UserID "
            f"QUALIFY ROW_NUMBER() OVER (PARTITION BY p.UserID ORDER BY p.week DESC) = 1"
        ).fetchdf()
    except Exception as exc:
        print(f"  [early_exit_masking] SKIP — cannot load recency: {exc}")
        return

    last_recency["UserID"] = last_recency["UserID"].astype(str)
    active_set = set(last_recency.loc[last_recency["recency"] < RECENCY_THRESHOLD, "UserID"])
    n_excl = len(last_recency) - len(active_set)
    n_eval = len(active_set)
    print(f"  n_test={len(last_recency):,}  n_excluded={n_excl:,}  n_evaluated={n_eval:,}")

    if n_eval < 100:
        print("  [early_exit_masking] SKIP — too few users after masking")
        return

    models_spec = [
        ("D04c_TVCox",   f"ev_d04c_test_predictions{_SPLIT}",  "duration",        "event", "partial_hazard"),
        ("D05_DeepSurv", f"ev_d05_test_predictions{_SPLIT}",   "duration",        "event", "log_risk"),
    ]
    _avail = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    _d19e5_tbl = f"ev_d19e5_test_predictions{_SPLIT}"
    if _d19e5_tbl in _avail:
        models_spec.append(
            ("D19E5_Ensemble", _d19e5_tbl, "event_time_weeks", "delta", "lp_ensemble_e5")
        )

    _ci_table = f"ev_bootstrap_ci{_SPLIT}"
    rows: list[dict] = []
    for model_id, table, dur_col, evt_col, risk_col in models_spec:
        if table not in _avail:
            print(f"  [early_exit_masking] SKIP {model_id} — table {table} not found")
            continue
        try:
            df = con.execute(
                f"SELECT CAST(UserID AS VARCHAR) AS UserID, "
                f"{dur_col} AS duration, {evt_col} AS event, {risk_col} AS risk "
                f"FROM {table}"
            ).fetchdf()
            df["UserID"] = df["UserID"].astype(str)
            df = df[df["UserID"].isin(active_set)].reset_index(drop=True)
            if len(df) < 50:
                print(f"  [early_exit_masking] {model_id}: only {len(df)} users — skipping")
                continue
            # Full-cohort C-index (from bootstrap CI table if available)
            c_full = float("nan")
            if _ci_table in _avail:
                row_ci = con.execute(
                    f"SELECT point_estimate FROM {_ci_table} "
                    f"WHERE model_id = ? AND metric = 'c_index'",
                    [model_id],
                ).fetchone()
                if row_ci:
                    c_full = float(row_ci[0])
            c_masked = float(
                concordance_index_censored(
                    df["event"].to_numpy().astype(bool),
                    df["duration"].to_numpy(dtype=float),
                    df["risk"].to_numpy(dtype=float),
                )[0]
            )
            gap = c_masked - c_full
            print(
                f"  {model_id}: c_full={c_full:.4f}  c_masked={c_masked:.4f}  "
                f"gap={gap:+.4f}  n={len(df):,}"
            )
            rows.append({
                "model_id": model_id,
                "recency_threshold_days": RECENCY_THRESHOLD,
                "n_excluded": n_excl,
                "n_evaluated": len(df),
                "c_index_full_cohort": c_full,
                "c_index_masked": c_masked,
                "delta_c_masked_minus_full": gap,
                "split_variant": _SPLIT_LABEL,
            })
        except Exception as exc:
            print(f"  [early_exit_masking] {model_id}: FAILED — {exc}")

    if not rows:
        print("  [early_exit_masking] No results — table not written")
        return

    result_df = pd.DataFrame(rows)
    out_table = f"ev_early_exit_masked_cindex{_SPLIT}"
    con.execute(f"DROP TABLE IF EXISTS {out_table}")
    con.register("_g01_mask_tmp", result_df)
    con.execute(f"CREATE TABLE {out_table} AS SELECT * FROM _g01_mask_tmp")
    con.unregister("_g01_mask_tmp")
    n_out = con.execute(f"SELECT COUNT(*) FROM {out_table}").fetchone()[0]
    print(f"  Table {out_table} written ({n_out} rows).")


def compare_splits(con: duckdb.DuckDBPyConnection) -> None:
    """GRP-4: Compare C1 vs C2 bootstrap CIs side-by-side.
    Gracefully skips if one of the splits has not yet been computed.
    Produces ev_g01_split_comparison (no _SPLIT suffix — joint cross-split table).
    """
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if "ev_bootstrap_ci" not in tables or "ev_bootstrap_ci_c2" not in tables:
        print("  [compare_splits] ev_bootstrap_ci or ev_bootstrap_ci_c2 not available — skipping")
        return
    df_c1 = con.execute(
        "SELECT model_id, metric, ci_lower_025 AS lo_c1, point_estimate AS pe_c1, ci_upper_975 AS hi_c1"
        " FROM ev_bootstrap_ci"
    ).fetchdf()
    df_c2 = con.execute(
        "SELECT model_id, metric, ci_lower_025 AS lo_c2, point_estimate AS pe_c2, ci_upper_975 AS hi_c2"
        " FROM ev_bootstrap_ci_c2"
    ).fetchdf()
    cmp = df_c1.merge(df_c2, on=["model_id", "metric"], how="inner")
    cmp["delta_c2_minus_c1"] = cmp["pe_c2"] - cmp["pe_c1"]
    cmp = cmp.sort_values(["metric", "pe_c1"], ascending=[True, False]).reset_index(drop=True)

    print(f"\n=== Bootstrap CI Split Comparison ({len(cmp)} rows) ===")
    print(cmp[["model_id", "metric", "pe_c1", "pe_c2", "delta_c2_minus_c1"]].to_string(index=False))

    con.execute("DROP TABLE IF EXISTS ev_g01_split_comparison")
    con.register("_g01_cmp", cmp)
    con.execute("CREATE TABLE ev_g01_split_comparison AS SELECT * FROM _g01_cmp")
    con.unregister("_g01_cmp")
    n = con.execute("SELECT COUNT(*) FROM ev_g01_split_comparison").fetchone()[0]
    print(f"Table ev_g01_split_comparison written ({n} rows).")


def main() -> None:
    rng = np.random.default_rng(SEED)
    con = duckdb.connect(DUCKDB_PATH)

    rows: list[dict] = []

    # ------------------------------------------------------------------
    # D04c TV-Cox  — C-index only (IBS=NaN in stored metrics)
    # ------------------------------------------------------------------
    print("[D04c] Loading test predictions…")
    df4c = con.execute(
        f"SELECT duration, event, partial_hazard FROM ev_d04c_test_predictions{_SPLIT}"
    ).df()
    lo, pt, hi = _bootstrap_cindex(
        df4c["event"].values,
        df4c["duration"].values,
        df4c["partial_hazard"].values,
        rng,
    )
    print(f"  C-index: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
    rows.append(
        dict(
            model_id="D04c_TVCox",
            metric="c_index",
            ci_lower_025=lo,
            point_estimate=pt,
            ci_upper_975=hi,
            n_boot=N_BOOT,
            method_note="Harrell concordance_index_censored (sksurv); risk=partial_hazard",
        )
    )

    # ------------------------------------------------------------------
    # D03c PCHazard  — IBS only (C-index uses full survival curves; not stored)
    # ------------------------------------------------------------------
    print("[D03c] Loading test predictions…")
    df3c = con.execute(
        f"SELECT duration, event, {', '.join(SURV_COLS)} FROM ev_d03c_test_predictions{_SPLIT}"
    ).df()
    lo, pt, hi = _bootstrap_ibs(
        df3c["event"].values,
        df3c["duration"].values,
        df3c[SURV_COLS].values,
        rng,
    )
    print(f"  IBS: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
    rows.append(
        dict(
            model_id="D03c_PCHazard",
            metric="ibs",
            ci_lower_025=lo,
            point_estimate=pt,
            ci_upper_975=hi,
            n_boot=N_BOOT,
            method_note="5-horizon IPCW Brier trapezoidal approximation (sksurv brier_score)",
        )
    )

    # ------------------------------------------------------------------
    # D05 DeepSurv  — IBS only
    # ------------------------------------------------------------------
    print("[D05] Loading test predictions…")
    df05 = con.execute(
        f"SELECT duration, event, {', '.join(SURV_COLS)} FROM ev_d05_test_predictions{_SPLIT}"
    ).df()
    lo, pt, hi = _bootstrap_ibs(
        df05["event"].values,
        df05["duration"].values,
        df05[SURV_COLS].values,
        rng,
    )
    print(f"  IBS: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
    rows.append(
        dict(
            model_id="D05_DeepSurv",
            metric="ibs",
            ci_lower_025=lo,
            point_estimate=pt,
            ci_upper_975=hi,
            n_boot=N_BOOT,
            method_note="5-horizon IPCW Brier trapezoidal approximation (sksurv brier_score)",
        )
    )

    # ------------------------------------------------------------------
    # D09 RSF  — IBS only
    # ------------------------------------------------------------------
    print("[D09] Loading test predictions…")
    df09 = con.execute(
        f"SELECT duration, event, {', '.join(SURV_COLS)} FROM ev_d09_test_predictions{_SPLIT}"
    ).df()
    lo, pt, hi = _bootstrap_ibs(
        df09["event"].values,
        df09["duration"].values,
        df09[SURV_COLS].values,
        rng,
    )
    print(f"  IBS: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
    rows.append(
        dict(
            model_id="D09_RSF",
            metric="ibs",
            ci_lower_025=lo,
            point_estimate=pt,
            ci_upper_975=hi,
            n_boot=N_BOOT,
            method_note="5-horizon IPCW Brier trapezoidal approximation (sksurv brier_score)",
        )
    )

    # ------------------------------------------------------------------
    # D19E5 ElasticNet-Cox Ensemble  — C-index only (no survival curves stored)
    # ------------------------------------------------------------------
    print("[D19E5] Loading test predictions…")
    _avail = set(con.execute("SHOW TABLES").fetchdf()["name"].tolist())
    _d19e5_tbl = f"ev_d19e5_test_predictions{_SPLIT}"
    if _d19e5_tbl not in _avail:
        print(f"  [SKIP] {_d19e5_tbl} not available (ensemble not run for this split)")
    else:
        df19e5 = con.execute(
            f"SELECT event_time_weeks AS duration, delta AS event, lp_ensemble_e5"
            f" FROM {_d19e5_tbl}"
        ).df()
        lo, pt, hi = _bootstrap_cindex(
            df19e5["event"].values,
            df19e5["duration"].values,
            df19e5["lp_ensemble_e5"].values,
            rng,
        )
        print(f"  C-index: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
        rows.append(
            dict(
                model_id="D19E5_Ensemble",
                metric="c_index",
                ci_lower_025=lo,
                point_estimate=pt,
                ci_upper_975=hi,
                n_boot=N_BOOT,
                method_note="Harrell concordance_index_censored (sksurv); risk=lp_ensemble_e5 (ElasticNet-Cox meta)",
            )
        )

    # ------------------------------------------------------------------
    # D04 Cox PH  — C-index + IBS
    # ------------------------------------------------------------------
    print("[D04] Loading test predictions…")
    df04 = con.execute(
        f"SELECT duration, event, partial_hazard, {', '.join(SURV_COLS)} FROM ev_d04_test_predictions{_SPLIT}"
    ).df()
    lo, pt, hi = _bootstrap_cindex(df04["event"].values, df04["duration"].values,
                                    df04["partial_hazard"].values, rng)
    print(f"  C-index: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
    rows.append(dict(model_id="D04_CoxPH", metric="c_index",
                     ci_lower_025=lo, point_estimate=pt, ci_upper_975=hi,
                     n_boot=N_BOOT,
                     method_note="Harrell concordance_index_censored (sksurv); risk=partial_hazard"))
    lo, pt, hi = _bootstrap_ibs(df04["event"].values, df04["duration"].values,
                                 df04[SURV_COLS].values, rng)
    print(f"  IBS: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
    rows.append(dict(model_id="D04_CoxPH", metric="ibs",
                     ci_lower_025=lo, point_estimate=pt, ci_upper_975=hi,
                     n_boot=N_BOOT,
                     method_note="5-horizon IPCW Brier trapezoidal approximation (sksurv brier_score)"))

    # ------------------------------------------------------------------
    # D04b Cox-Frailty  — C-index + IBS
    # ------------------------------------------------------------------
    print("[D04b] Loading test predictions…")
    df04b = con.execute(
        f"SELECT duration, event, pred_risk_52w, {', '.join(SURV_COLS)} FROM ev_d04b_test_predictions{_SPLIT}"
    ).df()
    lo, pt, hi = _bootstrap_cindex(df04b["event"].values, df04b["duration"].values,
                                    df04b["pred_risk_52w"].values, rng)
    print(f"  C-index: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
    rows.append(dict(model_id="D04b_CoxFrailty", metric="c_index",
                     ci_lower_025=lo, point_estimate=pt, ci_upper_975=hi,
                     n_boot=N_BOOT,
                     method_note="Harrell concordance_index_censored (sksurv); risk=pred_risk_52w"))
    lo, pt, hi = _bootstrap_ibs(df04b["event"].values, df04b["duration"].values,
                                 df04b[SURV_COLS].values, rng)
    print(f"  IBS: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
    rows.append(dict(model_id="D04b_CoxFrailty", metric="ibs",
                     ci_lower_025=lo, point_estimate=pt, ci_upper_975=hi,
                     n_boot=N_BOOT,
                     method_note="5-horizon IPCW Brier trapezoidal approximation (sksurv brier_score)"))

    # ------------------------------------------------------------------
    # D05 DeepSurv  — C-index only (IBS already computed above)
    # ------------------------------------------------------------------
    print("[D05] Adding C-index CI…")
    df05c = con.execute(
        f"SELECT duration, event, log_risk FROM ev_d05_test_predictions{_SPLIT}"
    ).df()
    lo, pt, hi = _bootstrap_cindex(df05c["event"].values, df05c["duration"].values,
                                    df05c["log_risk"].values, rng)
    print(f"  C-index: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
    rows.append(dict(model_id="D05_DeepSurv", metric="c_index",
                     ci_lower_025=lo, point_estimate=pt, ci_upper_975=hi,
                     n_boot=N_BOOT,
                     method_note="Harrell concordance_index_censored (sksurv); risk=log_risk"))

    # ------------------------------------------------------------------
    # D09 RSF  — C-index only (IBS already computed above)
    # ------------------------------------------------------------------
    print("[D09] Adding C-index CI…")
    df09c = con.execute(
        f"SELECT duration, event, pred_risk_52w FROM ev_d09_test_predictions{_SPLIT}"
    ).df()
    lo, pt, hi = _bootstrap_cindex(df09c["event"].values, df09c["duration"].values,
                                    df09c["pred_risk_52w"].values, rng)
    print(f"  C-index: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
    rows.append(dict(model_id="D09_RSF", metric="c_index",
                     ci_lower_025=lo, point_estimate=pt, ci_upper_975=hi,
                     n_boot=N_BOOT,
                     method_note="Harrell concordance_index_censored (sksurv); risk=pred_risk_52w (52w horizon)"))

    # ------------------------------------------------------------------
    # Static models D10–D17: C-index + IBS via pred_risk_52w / pred_survival_*
    # ------------------------------------------------------------------
    static_models = [
        ("D10_GBCox",       f"ev_d10_test_predictions{_SPLIT}",  "pred_risk_52w"),
        ("D11_WeibullAFT",  f"ev_d11_test_predictions{_SPLIT}",  "pred_risk_52w"),
        ("D12_RoystonPar",  f"ev_d12_test_predictions{_SPLIT}",  "pred_risk_52w"),
        ("D13_XGBoostAFT",  f"ev_d13_test_predictions{_SPLIT}",  "pred_risk_52w"),
        ("D14_MTLR",        f"ev_d14_test_predictions{_SPLIT}",  "pred_risk_52w"),
        ("D15_DeepHit",     f"ev_d15_test_predictions{_SPLIT}",  "pred_risk_52w"),
        ("D17_CureMixture", f"ev_d17_test_predictions{_SPLIT}",  "pred_risk_52w"),
    ]
    for model_id, table, risk_col in static_models:
        print(f"[{model_id}] C-index + IBS…")
        dfm = con.execute(
            f"SELECT duration, event, {risk_col}, {', '.join(SURV_COLS)} FROM {table}"
        ).df()
        lo, pt, hi = _bootstrap_cindex(dfm["event"].values, dfm["duration"].values,
                                        dfm[risk_col].values, rng)
        print(f"  C-index: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
        rows.append(dict(model_id=model_id, metric="c_index",
                         ci_lower_025=lo, point_estimate=pt, ci_upper_975=hi,
                         n_boot=N_BOOT,
                         method_note=f"Harrell concordance_index_censored (sksurv); risk={risk_col} (52w horizon)"))
        lo, pt, hi = _bootstrap_ibs(dfm["event"].values, dfm["duration"].values,
                                     dfm[SURV_COLS].values, rng)
        print(f"  IBS: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
        rows.append(dict(model_id=model_id, metric="ibs",
                         ci_lower_025=lo, point_estimate=pt, ci_upper_975=hi,
                         n_boot=N_BOOT,
                         method_note="5-horizon IPCW Brier trapezoidal approximation (sksurv brier_score)"))

    # ------------------------------------------------------------------
    # D18 Fine & Gray  — CIF-based C-index + overall-survival IBS
    # ------------------------------------------------------------------
    print("[D18] Fine & Gray C-index + IBS…")
    SURV_FG = [
        "pred_surv_overall_4w", "pred_surv_overall_8w",
        "pred_surv_overall_12w", "pred_surv_overall_24w", "pred_surv_overall_52w",
    ]
    df18 = con.execute(
        f"SELECT duration, event, pred_cif1_52w, {', '.join(SURV_FG)} FROM ev_d18_test_predictions{_SPLIT}"
    ).df()
    lo, pt, hi = _bootstrap_cindex(df18["event"].values, df18["duration"].values,
                                    df18["pred_cif1_52w"].values, rng)
    print(f"  C-index: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
    rows.append(dict(model_id="D18_FineGray", metric="c_index",
                     ci_lower_025=lo, point_estimate=pt, ci_upper_975=hi,
                     n_boot=N_BOOT,
                     method_note="Harrell concordance_index_censored (sksurv); risk=pred_cif1_52w (cause-specific)"))
    lo, pt, hi = _bootstrap_ibs(df18["event"].values, df18["duration"].values,
                                 df18[SURV_FG].values, rng)
    print(f"  IBS: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
    rows.append(dict(model_id="D18_FineGray", metric="ibs",
                     ci_lower_025=lo, point_estimate=pt, ci_upper_975=hi,
                     n_boot=N_BOOT,
                     method_note="5-horizon IPCW Brier; surv=pred_surv_overall_*"))

    # ------------------------------------------------------------------
    # D19C Honest Ensemble  — C-index only (no survival curves stored)
    # ------------------------------------------------------------------
    print("[D19C] Honest ensemble C-index…")
    try:
        df19c = con.execute(
            f"SELECT duration, event, lp_meta_honest FROM ev_d19c_test_predictions{_SPLIT}"
        ).df()
        lo, pt, hi = _bootstrap_cindex(df19c["event"].values, df19c["duration"].values,
                                        df19c["lp_meta_honest"].values, rng)
        print(f"  C-index: {pt:.4f} [{lo:.4f}, {hi:.4f}]")
        rows.append(dict(model_id="D19C_EnsembleHonest", metric="c_index",
                         ci_lower_025=lo, point_estimate=pt, ci_upper_975=hi,
                         n_boot=N_BOOT,
                         method_note="Harrell concordance_index_censored (sksurv); risk=lp_meta_honest; honest 5-fold GroupKFold OOF"))
    except Exception as e:
        print(f"  [SKIP] ev_d19c_test_predictions not available: {e}")

    # ------------------------------------------------------------------
    # Write results to DuckDB
    # ------------------------------------------------------------------
    result_df = pd.DataFrame(rows)
    result_df["split_variant"] = _SPLIT_LABEL
    print("\n=== Bootstrap CIs ===")
    print(result_df.to_string(index=False))

    # Drop and recreate table
    out_table = f"ev_bootstrap_ci{_SPLIT}"
    con.execute(f"DROP TABLE IF EXISTS {out_table}")
    con.register("_g01_tmp", result_df)
    con.execute(f"CREATE TABLE {out_table} AS SELECT * FROM _g01_tmp")
    con.unregister("_g01_tmp")
    n_out = con.execute(f"SELECT COUNT(*) FROM {out_table}").fetchone()[0]
    print(f"\nTable {out_table} written to DuckDB ({n_out:,} rows).")
    compare_splits(con)
    compute_early_exit_masking(con)
    con.close()


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
