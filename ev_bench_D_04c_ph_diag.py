from __future__ import annotations

"""Stage D04c-PH — Post-hoc Andersen-Gill PH interaction diagnostics (GRP-4).

Loads the fitted TV-Cox model (ev_d04c_model.joblib) and the training panel
from DuckDB, then tests time-varying effects by adding covariate × week
interaction terms for the top-N features by absolute log-hazard coefficient.

A statistically significant interaction (Wald p < 0.05) would indicate that
the partial effect of that covariate changes over calendar time, which would
be a violation of the standard AG partial-likelihood assumptions.

Artefacts:
  outputs_ev/metadata/ev_d04c_ph_interactions.json
  DuckDB table: ev_d04c_ph_interactions
"""

import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ev_exec_log import log_exec

if sys.version_info >= (3, 11):
    import tomllib as toml_reader
else:
    import tomli as toml_reader

# ---------------------------------------------------------------------------
STAGE_ID   = "D04c-PH"
SCRIPT_NAME = Path(__file__).name
PROJECT_ROOT = Path(__file__).resolve().parent
SHARED_CONFIG_FILE = "benchmark_shared_config_ev.toml"

PANEL_TABLE     = "ev_panel_weekly"
TRAIN_IDS_TABLE = "ev_train_ids"
ID_COL          = "UserID"
DURATION_COL    = "event_time_weeks"
EVENT_COL       = "delta"
CATEGORICAL_FEATURES = ["location_group"]
TEMPORAL_FEATURES = [
    "n_sessions_week", "total_kwh_week", "avg_session_duration_min",
    "has_fault_week", "fault_rate_week", "recency", "streak", "cumulative_sessions",
    "avg_kwh_session", "is_user_stop_rate", "tou_peak_fraction", "tou_super_peak_fraction",
    "log_kwh", "avg_temp_week",
    "lag1_n_sessions", "lag1_total_kwh", "lag1_fault_rate", "lag1_recency",
    "lag1_avg_kwh_session", "lag1_user_stop_rate",
    "delta_n_sessions", "delta_total_kwh", "delta_fault_rate", "delta_recency",
    "roll4w_mean_n_sessions", "roll4w_mean_kwh", "roll4w_mean_fault_rate", "roll4w_std_n_sessions",
    "kwh_first_4_weeks", "sessions_first_4_weeks",
    "fault_rate_first_4_weeks", "is_user_stop_rate_first_4_weeks",
]
ALL_FEATURES = CATEGORICAL_FEATURES + TEMPORAL_FEATURES

# Diagnostic configuration
N_TOP_FEATURES     = 5   # number of top-|coef| features to test
SAMPLE_N_USERS     = 4000  # random sample for efficiency (stratified by event)
INTERACTION_PENALIZER = 0.001  # same as best candidate
SEED               = 42

# ---------------------------------------------------------------------------

def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def log_block(b, t):
    print(f"\n[START] {STAGE_ID}.{b} — {_ts()}\n# {'='*62}\n# {b} — {t}\n# {'='*62}", flush=True)

def log_end(b):
    print(f"[END]   {STAGE_ID}.{b} — {_ts()}", flush=True)

def log_progress(b, msg):
    print(f"  [{b}] {msg}", flush=True)

def print_artifact(label, location):
    print(f"  ARTIFACT | {label:45s} | {location}", flush=True)

def save_json(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def materialize_table(con, df: pd.DataFrame, table_name: str):
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.register("_tmp_df", df)
    con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM _tmp_df")
    con.unregister("_tmp_df")
    n = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    print(f"    → {table_name}: {n:,} rows", flush=True)

def build_counting_df(panel: pd.DataFrame, avail_feats: list[str], preprocessor, fit: bool = False) -> pd.DataFrame:
    panel = panel.sort_values([ID_COL, "week"]).copy()
    feat_vals = np.asarray(
        preprocessor.fit_transform(panel[avail_feats]) if fit else preprocessor.transform(panel[avail_feats]),
        dtype=np.float64
    )
    feat_vals = np.clip(feat_vals, -5.0, 5.0)
    feat_col_names = preprocessor.get_feature_names_out().tolist()
    cp_df = pd.DataFrame(feat_vals, columns=feat_col_names, index=panel.index)
    cp_df[ID_COL] = panel[ID_COL].values
    cp_df["start"] = (panel["week"] - 1).clip(lower=0).values
    cp_df["stop"] = panel["week"].values
    cp_df["event"] = panel["event_at_week"].astype(int).values
    mask_zero = cp_df["stop"] <= cp_df["start"]
    if mask_zero.any():
        cp_df.loc[mask_zero, "stop"] = cp_df.loc[mask_zero, "start"] + 0.5
    return cp_df


def run_ph_interaction_diagnostics() -> None:
    log_block("0", f"{STAGE_ID} — PH interaction diagnostics for TV-Cox (GRP-4)")

    with open(PROJECT_ROOT / SHARED_CONFIG_FILE, "rb") as f:
        shared_cfg = toml_reader.load(f)
    paths = shared_cfg["paths"]
    output_dir = PROJECT_ROOT / paths["output_dir"]
    metadata_dir = output_dir / paths["metadata_subdir"]
    models_dir = output_dir / paths.get("models_subdir", "models")
    duckdb_path = output_dir / paths["duckdb_filename"]

    # ── Step 1: Load artifacts ────────────────────────────────────────────
    log_block("1", "Load model and preprocessor artifacts")
    model_path = models_dir / "ev_d04c_model.joblib"
    preproc_path = models_dir / "ev_d04c_preprocessor.joblib"
    if not model_path.exists() or not preproc_path.exists():
        raise FileNotFoundError(
            f"Missing D04c artifacts. Run ev_bench_D_04c_tv_cox.py first.\n"
            f"  model: {model_path}\n  preprocessor: {preproc_path}"
        )
    ctv_final: CoxTimeVaryingFitter = joblib.load(model_path)
    preprocessor = joblib.load(preproc_path)
    feat_col_names: list[str] = preprocessor.get_feature_names_out().tolist()
    log_progress("1", f"Model loaded — {len(feat_col_names)} transformed features")

    # Get top-N numeric features by |coef| (skip OHE indicator columns)
    params = ctv_final.params_
    num_coefs = params[params.index.str.startswith("num__")].abs().sort_values(ascending=False)
    top_feats: list[str] = num_coefs.head(N_TOP_FEATURES).index.tolist()
    log_progress("1", f"Top-{N_TOP_FEATURES} features by |coef|: {top_feats}")
    for f in top_feats:
        log_progress("1", f"  {f}: coef={float(params[f]):.4f}  |coef|={abs(float(params[f])):.4f}")
    log_end("1")

    # ── Step 2: Load training panel (sample for efficiency) ───────────────
    log_block("2", "Load training panel and build counting-process DF")
    con = duckdb.connect(str(duckdb_path))
    train_panel = con.execute(
        f"SELECT p.* FROM {PANEL_TABLE} p JOIN {TRAIN_IDS_TABLE} t ON p.{ID_COL} = t.{ID_COL}"
    ).fetchdf()
    train_panel[ID_COL] = train_panel[ID_COL].astype(str)
    for col in TEMPORAL_FEATURES:
        if col in train_panel.columns:
            train_panel[col] = pd.to_numeric(train_panel[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        if col in train_panel.columns:
            train_panel[col] = train_panel[col].astype(str)

    # User-level summary for stratified sampling
    user_summary = (
        train_panel.groupby(ID_COL, sort=False)
        .agg(duration=(DURATION_COL, "first"), event=(EVENT_COL, "first"))
        .reset_index()
    )
    log_progress("2", f"Total train users: {len(user_summary):,}  panel rows: {len(train_panel):,}")

    # Stratified sample: balance by event flag for statistical power
    rng = np.random.default_rng(SEED)
    events_idx = user_summary[user_summary["event"] == 1].index.to_numpy()
    censored_idx = user_summary[user_summary["event"] == 0].index.to_numpy()
    n_events_sample = min(len(events_idx), SAMPLE_N_USERS // 2)
    n_censored_sample = min(len(censored_idx), SAMPLE_N_USERS - n_events_sample)
    sampled_event = rng.choice(events_idx, size=n_events_sample, replace=False)
    sampled_censored = rng.choice(censored_idx, size=n_censored_sample, replace=False)
    sampled_ids = set(user_summary.loc[np.concatenate([sampled_event, sampled_censored]), ID_COL].tolist())
    sample_panel = train_panel[train_panel[ID_COL].isin(sampled_ids)].copy()
    log_progress("2", f"Sample: {len(sampled_ids):,} users  {len(sample_panel):,} panel rows")

    avail_feats = [f for f in ALL_FEATURES if f in sample_panel.columns]
    cat_avail = [f for f in CATEGORICAL_FEATURES if f in avail_feats]
    num_avail = [f for f in avail_feats if f not in CATEGORICAL_FEATURES]
    # Rebuild preprocessor consistently with D04c (must match feature order)
    transformers = []
    if num_avail:
        transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), num_avail))
    if cat_avail:
        transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_avail))
    preproc_sample = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)

    cp_sample = build_counting_df(sample_panel, avail_feats, preproc_sample, fit=True)
    sample_feat_cols: list[str] = preproc_sample.get_feature_names_out().tolist()
    log_progress("2", f"Sample counting-process DF: {cp_sample.shape}")
    log_end("2")

    # ── Step 3: Interaction tests ─────────────────────────────────────────
    log_block("3", "Covariate × week Wald interaction tests")
    results = []
    for feat in top_feats:
        int_col = f"{feat}__x__week"
        if feat not in cp_sample.columns:
            log_progress("3", f"  SKIP {feat}: column not found in sample CP df")
            results.append({
                "feature": feat, "interaction_col": int_col,
                "interaction_coef": None, "p_wald": None, "significant_p05": False,
                "note": "feature not in sample CP df"
            })
            continue

        log_progress("3", f"  Testing {feat} (interaction={int_col})")
        cp_int = cp_sample.copy()
        cp_int[int_col] = cp_int[feat] * cp_int["stop"]
        formula_cols = sample_feat_cols + [int_col]

        try:
            ctv_int = CoxTimeVaryingFitter(penalizer=INTERACTION_PENALIZER, l1_ratio=0.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ctv_int.fit(
                    cp_int, id_col=ID_COL, event_col="event",
                    start_col="start", stop_col="stop",
                    formula=" + ".join(formula_cols)
                )
            if int_col not in ctv_int.summary.index:
                log_progress("3", f"    WARNING: {int_col} not found in summary — skip")
                results.append({
                    "feature": feat, "interaction_col": int_col,
                    "interaction_coef": None, "p_wald": None, "significant_p05": False,
                    "note": "interaction column missing from summary"
                })
                continue
            row = ctv_int.summary.loc[int_col]
            coef_val = float(row["coef"])
            p_val = float(row["p"])
            significant = p_val < 0.05
            log_progress("3", f"    coef={coef_val:.5f}  p={p_val:.4f}  significant={significant}")
            results.append({
                "feature": feat, "interaction_col": int_col,
                "interaction_coef": round(coef_val, 6),
                "p_wald": round(p_val, 4),
                "significant_p05": bool(significant),
                "note": "Wald test from CoxTimeVaryingFitter.summary"
            })
        except Exception as exc:
            log_progress("3", f"    FAILED: {exc}")
            results.append({
                "feature": feat, "interaction_col": int_col,
                "interaction_coef": None, "p_wald": None, "significant_p05": False,
                "note": f"fit_error: {str(exc)[:200]}"
            })

    any_sig = any(r["significant_p05"] for r in results)
    sig_features = [r["feature"] for r in results if r["significant_p05"]]
    nonsig_features = [r["feature"] for r in results if not r["significant_p05"] and r["p_wald"] is not None]
    conclusion = (
        f"Tested {N_TOP_FEATURES} features (covariate × week Wald). "
        f"Significant (p<0.05): {sig_features if any_sig else 'none'}. "
        f"Non-significant: {nonsig_features}."
    )
    log_progress("3", conclusion)
    log_end("3")

    # ── Step 4: Save artefacts ────────────────────────────────────────────
    log_block("4", "Save artefacts")
    payload = {
        "stage": STAGE_ID,
        "run_timestamp": _ts(),
        "model_loaded": str(model_path),
        "sample_n_users": len(sampled_ids),
        "sample_n_rows": len(cp_sample),
        "n_top_features_tested": N_TOP_FEATURES,
        "top_features_by_abs_coef": top_feats,
        "interaction_penalizer": INTERACTION_PENALIZER,
        "results": results,
        "any_significant_p05": bool(any_sig),
        "significant_features": sig_features,
        "nonsignificant_features": nonsig_features,
        "conclusion": conclusion,
        "interpretation": (
            "No evidence of time-varying effects — Andersen-Gill specification not substantially misspecified."
            if not any_sig else
            f"Evidence of time-varying effects for: {sig_features}. "
            "Consider including explicit time-interaction terms or a more flexible model."
        )
    }
    json_path = metadata_dir / "ev_d04c_ph_interactions.json"
    save_json(payload, json_path)
    print_artifact("ph_interactions_json", str(json_path))

    result_df = pd.DataFrame(results)
    materialize_table(con, result_df, "ev_d04c_ph_interactions")
    con.close()
    print_artifact("ph_interactions_table", "DuckDB ev_d04c_ph_interactions")

    print(f"\n  *** {STAGE_ID} complete ***")
    print(f"  Conclusion: {conclusion}")
    log_end("4")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    run_ph_interaction_diagnostics()
    log_exec(SCRIPT_NAME, "END")
