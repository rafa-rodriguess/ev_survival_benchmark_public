from __future__ import annotations

"""Stage G03 — TreeSHAP interpretability for GBM-WH and CB-WH

Computes TreeSHAP values for the two tree-based Family A models:
  - GBM-WH  (ev_bench_D_07A — HistGradientBoostingClassifier)
  - CB-WH   (ev_bench_D_08A — CatBoostClassifier)

on 5,000 randomly sampled rows from the held-out test panel.

Outputs:
  outputs_ev/shap/
    shap_values_gbm.npy         — raw SHAP matrix [n_sample × n_features]
    feature_names_gbm.json      — ordered feature name list for GBM-WH
    shap_global_gbm.csv         — mean |SHAP| per feature with group label
    shap_values_cbm.npy         — raw SHAP matrix for CB-WH
    feature_names_cbm.json      — ordered feature name list for CB-WH
    shap_global_cbm.csv         — mean |SHAP| per feature with group label
    shap_convergence_scalars.json — Spearman ρ + top-1 feature per model

  outputs_ev/paper_source/figures/
    figure_g3a_shap_beeswarm_gbmwh.png
    figure_g3b_shap_beeswarm_cbwh.png
    figure_g3c_shap_convergence.png

  DuckDB tables:
    ev_g03_shap_gbm_global
    ev_g03_shap_cbm_global
    ev_g03_shap_convergence

Upstream requirements:
  - outputs_ev/models/ev_d07a_model.joblib
  - outputs_ev/models/ev_d07a_preprocessor.joblib
  - outputs_ev/models/ev_d08a_model.cbm
  - DuckDB tables: ev_panel_weekly, ev_test_ids

Run: python3 ev_bench_G_03_shap_treebased.py
"""

import gc
import json
import os as _os
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ev_exec_log import log_exec
SCRIPT_NAME = Path(__file__).name

matplotlib.use("Agg")

try:
    import tomllib as toml_reader
except ModuleNotFoundError:
    import tomli as toml_reader  # type: ignore[no-redef]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
STAGE_ID = "G03"
PROJECT_ROOT = Path(__file__).resolve().parent

_SPLIT = _os.environ.get("EV_SPLIT_VARIANT", "")  # "" = C1; "_c2" = chronological

SHARED_CONFIG_FILE = PROJECT_ROOT / "benchmark_shared_config_ev.toml"
CONTRACT_FILE = PROJECT_ROOT / "benchmark_modeling_contract_ev.toml"

OUTPUTS_ROOT = PROJECT_ROOT / "outputs_ev"
DUCKDB_PATH = OUTPUTS_ROOT / "ev_benchmark.duckdb"
MODELS_DIR = OUTPUTS_ROOT / "models"
SHAP_DIR = OUTPUTS_ROOT / "shap"
FIGURES_DIR = OUTPUTS_ROOT / "paper_source" / "figures"

CATEGORICAL_FEATURES = ["location_group"]

N_SAMPLE = 5_000
SEED = 42

GROUP_MAP: dict[str, str] = {
    "lag1_": "lag-1",
    "delta_": "delta",
    "roll4w_": "rolling-4w",
    "first_4_weeks": "anchor",
    "location_group": "categorical",
}

GROUP_COLORS: dict[str, str] = {
    "snapshot": "#4C72B0",
    "lag-1": "#DD8452",
    "delta": "#55A868",
    "rolling-4w": "#C44E52",
    "anchor": "#8172B2",
    "categorical": "#937860",
}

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
    print(f"  {msg}", flush=True)


# ---------------------------------------------------------------------------
# Feature group classifier
# ---------------------------------------------------------------------------
def classify_feature(name: str) -> str:
    for prefix, group in GROUP_MAP.items():
        if prefix in name:
            return group
    return "snapshot"


# ---------------------------------------------------------------------------
# Section 0 — Bootstrap: load config + validate artifacts
# ---------------------------------------------------------------------------
def bootstrap() -> tuple[list[str], list[str]]:
    log_block("0", "Bootstrap — validate artifacts and load feature contract")

    for p in [SHARED_CONFIG_FILE, CONTRACT_FILE]:
        if not p.exists():
            raise FileNotFoundError(f"[{STAGE_ID}] Required config not found: {p}")

    with open(CONTRACT_FILE, "rb") as f:
        contract = toml_reader.load(f)

    fc = contract.get("feature_contract", {})
    linear_features: list[str] = list(fc.get("dynamic_arm_features_linear", []))
    if not linear_features:
        raise ValueError(f"[{STAGE_ID}] feature_contract.dynamic_arm_features_linear is empty or missing in {CONTRACT_FILE}")

    numeric_features = [f for f in linear_features if f not in CATEGORICAL_FEATURES]
    log(f"linear features ({len(linear_features)}): {linear_features}")
    log(f"categorical: {CATEGORICAL_FEATURES}")

    for artifact in [
        MODELS_DIR / "ev_d07a_model.joblib",
        MODELS_DIR / "ev_d07a_preprocessor.joblib",
        MODELS_DIR / "ev_d08a_model.cbm",
    ]:
        if not artifact.exists():
            raise FileNotFoundError(f"[{STAGE_ID}] Model artifact not found: {artifact}")

    if not DUCKDB_PATH.exists():
        raise FileNotFoundError(f"[{STAGE_ID}] DuckDB not found: {DUCKDB_PATH}")

    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    log(f"SHAP output dir:    {SHAP_DIR}")
    log(f"Figures output dir: {FIGURES_DIR}")

    log_end("0")
    return linear_features, numeric_features


# ---------------------------------------------------------------------------
# Section 1 — Load test panel from DuckDB
# ---------------------------------------------------------------------------
def load_test_panel(linear_features: list[str]) -> pd.DataFrame:
    log_block("1", "Load test panel from DuckDB")

    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        for req in [f"ev_panel_weekly{_SPLIT}", f"ev_test_ids{_SPLIT}"]:
            if req not in tables:
                raise RuntimeError(f"[{STAGE_ID}] Required DuckDB table missing: {req}")

        feature_cols_sql = ", ".join(f"p.{c}" for c in linear_features)
        test_df = con.execute(f"""
            SELECT p.UserID, p.week, p.event_at_week, {feature_cols_sql}
            FROM ev_panel_weekly{_SPLIT} p
            INNER JOIN ev_test_ids{_SPLIT} t ON p.UserID = t.UserID
        """).fetchdf()
    finally:
        con.close()

    log(f"test rows: {len(test_df):,}  users: {test_df['UserID'].nunique():,}")
    log_end("1")
    return test_df


# ---------------------------------------------------------------------------
# Section 2 — SHAP for GBM-WH
# ---------------------------------------------------------------------------
def compute_shap_gbm(
    test_df: pd.DataFrame,
    linear_features: list[str],
    numeric_features: list[str],
    sample_idx: np.ndarray,
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    log_block("2", "TreeSHAP — GBM-WH (HistGradientBoostingClassifier)")

    import joblib

    gbm_model = joblib.load(MODELS_DIR / "ev_d07a_model.joblib")
    preprocessor = joblib.load(MODELS_DIR / "ev_d07a_preprocessor.joblib")
    log(f"Loaded ev_d07a_model.joblib + ev_d07a_preprocessor.joblib")

    # Transform full test set then sample
    X_raw = test_df[linear_features].copy()
    X_proc = preprocessor.transform(X_raw)

    try:
        feature_names: list[str] = list(preprocessor.get_feature_names_out())
    except AttributeError:
        # Fallback for older sklearn (< 1.0)
        feature_names = [f"f{i}" for i in range(X_proc.shape[1])]

    # Convert sparse to dense if needed
    if hasattr(X_proc, "toarray"):
        X_proc = X_proc.toarray()

    X_sample = X_proc[sample_idx]
    log(f"X_sample shape: {X_sample.shape}  (N_SAMPLE={N_SAMPLE})")
    log(f"n_features after preprocessing: {X_sample.shape[1]}")

    import shap  # noqa: PLC0415

    # shap >= 0.41 supports HistGradientBoostingClassifier via TreeExplainer
    try:
        explainer = shap.TreeExplainer(gbm_model)
        shap_values = explainer.shap_values(X_sample, check_additivity=False)
        log("TreeExplainer: OK")
    except Exception as exc:  # noqa: BLE001
        log(f"TreeExplainer failed ({exc}), falling back to shap.Explainer with masker")
        masker = shap.maskers.Independent(X_sample[:100])
        explainer = shap.Explainer(gbm_model, masker)
        shap_exp = explainer(X_sample)
        shap_values = shap_exp.values

    # For binary classifiers, shap_values may be list [neg_class, pos_class] or 3-D
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    elif shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    log(f"shap_values shape: {shap_values.shape}")

    mean_abs = np.abs(shap_values).mean(axis=0)

    # Ensure feature_names matches shap dimension
    if len(feature_names) != shap_values.shape[1]:
        log(f"WARNING: feature_names len {len(feature_names)} != shap dim {shap_values.shape[1]} — using positional names")
        feature_names = [f"feature_{i}" for i in range(shap_values.shape[1])]

    shap_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs,
    })
    shap_df["group"] = shap_df["feature"].apply(classify_feature)
    shap_df = shap_df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    log(f"Top-5 GBM-WH by mean|SHAP|:\n{shap_df.head(5).to_string(index=False)}")

    # Persist
    np.save(SHAP_DIR / "shap_values_gbm.npy", shap_values)
    json.dump(feature_names, open(SHAP_DIR / "feature_names_gbm.json", "w"))
    shap_df.to_csv(SHAP_DIR / "shap_global_gbm.csv", index=False)
    log(f"Saved: shap_values_gbm.npy, feature_names_gbm.json, shap_global_gbm.csv")

    del preprocessor, gbm_model
    gc.collect()
    log_end("2")
    return shap_values, feature_names, shap_df


# ---------------------------------------------------------------------------
# Section 3 — SHAP for CB-WH
# ---------------------------------------------------------------------------
def compute_shap_cbm(
    test_df: pd.DataFrame,
    linear_features: list[str],
    numeric_features: list[str],
    sample_idx: np.ndarray,
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    log_block("3", "TreeSHAP — CB-WH (CatBoostClassifier, native ShapValues)")

    from catboost import CatBoostClassifier, Pool  # noqa: PLC0415

    cb_model = CatBoostClassifier()
    cb_model.load_model(str(MODELS_DIR / "ev_d08a_model.cbm"))
    log("Loaded ev_d08a_model.cbm")

    feature_cols = CATEGORICAL_FEATURES + numeric_features
    cat_indices = list(range(len(CATEGORICAL_FEATURES)))

    X_cb = test_df[feature_cols].copy()
    # CatBoost needs categorical columns as strings
    for col in CATEGORICAL_FEATURES:
        X_cb[col] = X_cb[col].astype(str).fillna("missing")

    X_sample_cb = X_cb.iloc[sample_idx].reset_index(drop=True)
    log(f"X_sample_cb shape: {X_sample_cb.shape}")

    cb_pool = Pool(X_sample_cb, cat_features=cat_indices)

    # Native ShapValues: returns [n_sample × n_features+1] (last col = baseline)
    shap_raw = cb_model.get_feature_importance(type="ShapValues", data=cb_pool)
    shap_values_cb = shap_raw[:, :-1]  # drop baseline column
    log(f"shap_values_cb shape: {shap_values_cb.shape}")

    feature_names_cb: list[str] = list(cb_model.feature_names_)
    mean_abs_cb = np.abs(shap_values_cb).mean(axis=0)

    shap_df_cb = pd.DataFrame({
        "feature": feature_names_cb,
        "mean_abs_shap": mean_abs_cb,
    })
    shap_df_cb["group"] = shap_df_cb["feature"].apply(classify_feature)
    shap_df_cb = shap_df_cb.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    log(f"Top-5 CB-WH by mean|SHAP|:\n{shap_df_cb.head(5).to_string(index=False)}")

    np.save(SHAP_DIR / "shap_values_cbm.npy", shap_values_cb)
    json.dump(feature_names_cb, open(SHAP_DIR / "feature_names_cbm.json", "w"))
    shap_df_cb.to_csv(SHAP_DIR / "shap_global_cbm.csv", index=False)
    log("Saved: shap_values_cbm.npy, feature_names_cbm.json, shap_global_cbm.csv")

    del cb_model, cb_pool
    gc.collect()
    log_end("3")
    return shap_values_cb, feature_names_cb, shap_df_cb


# ---------------------------------------------------------------------------
# Section 4 — Figures
# ---------------------------------------------------------------------------
def build_figures(
    shap_values_gbm: np.ndarray,
    feature_names_gbm: list[str],
    shap_df_gbm: pd.DataFrame,
    shap_values_cbm: np.ndarray,
    feature_names_cbm: list[str],
    shap_df_cbm: pd.DataFrame,
    test_df: pd.DataFrame,
    linear_features: list[str],
    sample_idx: np.ndarray,
) -> None:
    log_block("4", "Build figures G3a / G3b / G3c")

    import shap  # noqa: PLC0415

    # ── Figure G3a — beeswarm GBM-WH ───────────────────────────────────────
    import joblib  # noqa: PLC0415
    preprocessor = joblib.load(MODELS_DIR / "ev_d07a_preprocessor.joblib")
    X_raw = test_df[linear_features].copy()
    X_proc = preprocessor.transform(X_raw)
    if hasattr(X_proc, "toarray"):
        X_proc = X_proc.toarray()
    X_sample = X_proc[sample_idx]
    del preprocessor
    gc.collect()

    shap_exp_gbm = shap.Explanation(
        values=shap_values_gbm,
        data=X_sample,
        feature_names=feature_names_gbm,
    )

    shap.plots.beeswarm(shap_exp_gbm, max_display=20, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 10)
    plt.title("SHAP Feature Importance — GBM-WH (n=5,000 test rows)", fontsize=11)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "figure_g3a_shap_beeswarm_gbmwh.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved figure_g3a_shap_beeswarm_gbmwh.png")

    # ── Figure G3b — beeswarm CB-WH ────────────────────────────────────────
    shap_exp_cbm = shap.Explanation(
        values=shap_values_cbm,
        feature_names=feature_names_cbm,
    )

    shap.plots.beeswarm(shap_exp_cbm, max_display=20, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 10)
    plt.title("SHAP Feature Importance — CB-WH (n=5,000 test rows)", fontsize=11)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "figure_g3b_shap_beeswarm_cbwh.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    log("Saved figure_g3b_shap_beeswarm_cbwh.png")

    # ── Figure G3c — rank convergence scatter ───────────────────────────────
    # Match features common to both models — normalize GBM sklearn pipeline prefixes
    # (GBM features have num__/cat__location_group_ prefixes; CB features are raw names)
    shap_df_gbm_norm = shap_df_gbm.copy()
    shap_df_cbm_norm = shap_df_cbm.copy()
    shap_df_gbm_norm["feat_norm"] = shap_df_gbm_norm["feature"].str.replace(
        r"^(num__|cat__location_group_)", "", regex=True
    )
    shap_df_cbm_norm["feat_norm"] = shap_df_cbm_norm["feature"]
    merged = shap_df_gbm_norm.merge(
        shap_df_cbm_norm, on="feat_norm", suffixes=("_gbm", "_cbm"), how="inner"
    )
    merged = merged.reset_index(drop=True)
    merged["rank_gbm"] = merged["mean_abs_shap_gbm"].rank(ascending=False).astype(int)
    merged["rank_cbm"] = merged["mean_abs_shap_cbm"].rank(ascending=False).astype(int)

    fig, ax = plt.subplots(figsize=(7, 7))
    for grp, color in GROUP_COLORS.items():
        sub = merged[merged["group_gbm"] == grp]
        if sub.empty:
            continue
        ax.scatter(sub["rank_gbm"], sub["rank_cbm"], label=grp, color=color, s=60, alpha=0.85)
        for _, row in sub.iterrows():
            if row["rank_gbm"] <= 8 or row["rank_cbm"] <= 8:
                ax.annotate(
                    row["feat_norm"],
                    (row["rank_gbm"], row["rank_cbm"]),
                    fontsize=7, ha="left", va="bottom",
                )

    ax.axline((1, 1), slope=1, color="grey", lw=0.8, linestyle="--")
    ax.set_xlabel("Feature rank — GBM-WH (mean |SHAP|)")
    ax.set_ylabel("Feature rank — CB-WH (mean |SHAP|)")
    ax.set_title("SHAP rank convergence: GBM-WH vs CB-WH")
    ax.legend(title="Feature group", fontsize=8)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "figure_g3c_shap_convergence.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    log("Saved figure_g3c_shap_convergence.png")

    log_end("4")
    return merged  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Section 5 — Persist to DuckDB + scalars
# ---------------------------------------------------------------------------
def persist_results(
    shap_df_gbm: pd.DataFrame,
    shap_df_cbm: pd.DataFrame,
    merged: pd.DataFrame,
) -> None:
    log_block("5", "Persist to DuckDB + compute convergence scalars")

    # DuckDB R/W (pipeline may still be running — write to new tables only)
    con = duckdb.connect(str(DUCKDB_PATH))
    try:
        for tbl, df in [
            (f"ev_g03_shap_gbm_global{_SPLIT}", shap_df_gbm),
            (f"ev_g03_shap_cbm_global{_SPLIT}", shap_df_cbm),
            (f"ev_g03_shap_convergence{_SPLIT}", merged),
        ]:
            con.execute(f"DROP TABLE IF EXISTS {tbl}")
            con.execute(f"CREATE TABLE {tbl} AS SELECT * FROM df")
            log(f"DuckDB table written: {tbl}  ({len(df)} rows)")
    finally:
        con.close()

    # Spearman ρ between GBM-WH and CB-WH rank orderings
    from scipy.stats import spearmanr  # noqa: PLC0415

    if len(merged) >= 5:
        rho, pval = spearmanr(merged["mean_abs_shap_gbm"], merged["mean_abs_shap_cbm"])
    else:
        rho, pval = float("nan"), float("nan")

    # Trajectory group share
    def pct_trajectory(df: pd.DataFrame) -> float:
        traj_groups = {"lag-1", "delta", "rolling-4w"}
        total = df["mean_abs_shap"].sum()
        if total == 0:
            return 0.0
        traj = df.loc[df["group"].isin(traj_groups), "mean_abs_shap"].sum()
        return round(100 * float(traj) / float(total), 1)

    pct_traj_gbm = pct_trajectory(shap_df_gbm)
    pct_traj_cbm = pct_trajectory(shap_df_cbm)

    top1_gbm = shap_df_gbm.iloc[0]["feature"]
    top1_cbm = shap_df_cbm.iloc[0]["feature"]

    # week rank in GBM-WH
    week_rows = shap_df_gbm[shap_df_gbm["feature"].str.contains("^week$|^num__week$", regex=True)]
    week_rank_gbm = int(week_rows.index[0]) + 1 if not week_rows.empty else "N/A"

    scalars = {
        "shap_rank_spearman_rho": round(float(rho), 3) if not np.isnan(rho) else None,
        "shap_rank_spearman_pval": round(float(pval), 4) if not np.isnan(pval) else None,
        "shap_n_common_features": int(len(merged)),
        "shap_pct_trajectory_gbm": pct_traj_gbm,
        "shap_pct_trajectory_cbm": pct_traj_cbm,
        "shap_top1_gbm": top1_gbm,
        "shap_top1_cbm": top1_cbm,
        "shap_week_rank_gbm": week_rank_gbm,
    }

    scalars_path = SHAP_DIR / "shap_convergence_scalars.json"
    with open(scalars_path, "w") as f:
        json.dump(scalars, f, indent=2)

    log(f"Scalars saved to {scalars_path}")
    log(f"  Spearman ρ = {scalars['shap_rank_spearman_rho']}")
    log(f"  Trajectory share GBM-WH: {pct_traj_gbm}%  CB-WH: {pct_traj_cbm}%")
    log(f"  Top-1 GBM-WH: {top1_gbm}   Top-1 CB-WH: {top1_cbm}")

    log_end("5")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"\n[G03] Stage G03 — TreeSHAP  {_ts()}")
    print("=" * 64)

    # 0 — Bootstrap
    linear_features, numeric_features = bootstrap()

    # 1 — Load test panel
    test_df = load_test_panel(linear_features)

    # Sample indices (shared across G03 models for comparability)
    rng = np.random.default_rng(SEED)
    n_rows = len(test_df)
    sample_idx = rng.choice(n_rows, size=min(N_SAMPLE, n_rows), replace=False)
    log(f"\n[G03] Sample size: {len(sample_idx):,} rows (seed={SEED})")

    # 2 — GBM-WH SHAP
    shap_values_gbm, feature_names_gbm, shap_df_gbm = compute_shap_gbm(
        test_df, linear_features, numeric_features, sample_idx
    )

    # 3 — CB-WH SHAP
    shap_values_cbm, feature_names_cbm, shap_df_cbm = compute_shap_cbm(
        test_df, linear_features, numeric_features, sample_idx
    )

    # 4 — Figures (returns merged convergence df)
    merged = build_figures(
        shap_values_gbm, feature_names_gbm, shap_df_gbm,
        shap_values_cbm, feature_names_cbm, shap_df_cbm,
        test_df, linear_features, sample_idx,
    )

    # 5 — DuckDB + scalars
    persist_results(shap_df_gbm, shap_df_cbm, merged)

    print(f"\n[G03] Stage G03 completed  {_ts()}")
    print("=" * 64)


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
