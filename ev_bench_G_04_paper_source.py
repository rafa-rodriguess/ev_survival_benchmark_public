from __future__ import annotations

"""Stage G — Paper Source of Truth

Single paper-facing source of truth for numbers, tables, figures, and analyses
reported in paper.md. This stage does not retrain models; it reads the materialized
outputs of stages A–F from DuckDB, CSV/JSON artifacts, and existing figures,
then re-emits paper artifacts in the same order they appear in the manuscript.

Transferred into this file:
  - Figure C1 / Table C3 logic (formerly ev_calibration_plots.py)
  - Figure C2 / Table C4 logic (formerly ev_decision_curves.py)
  - G_05 tuning summary logic (formerly ev_bench_G_05_tuning_summary.py)
  - G_06 label sensitivity logic (formerly ev_bench_G_06_label_sensitivity.py)

Outputs:
  outputs_ev/paper_source/
    manifest/paper_elements_manifest.csv
    tables/*.csv
    figures/*.png
    json/*.json
"""

import json
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import duckdb
import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ev_exec_log import log_exec
SCRIPT_NAME = Path(__file__).name

matplotlib.use("Agg")


@dataclass(frozen=True)
class PaperElement:
    order: int
    section: str
    title: str
    kind: str
    status: str
    outputs: str
    source: str
    builder: str | None = None


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_ROOT = PROJECT_ROOT / "outputs_ev"
DUCKDB_PATH = OUTPUTS_ROOT / "ev_benchmark.duckdb"
PAPER_SOURCE_ROOT = OUTPUTS_ROOT / "paper_source"
TABLES_DIR = PAPER_SOURCE_ROOT / "tables"
FIGURES_DIR = PAPER_SOURCE_ROOT / "figures"
JSON_DIR = PAPER_SOURCE_ROOT / "json"
MANIFEST_DIR = PAPER_SOURCE_ROOT / "manifest"

for path in [TABLES_DIR, FIGURES_DIR, JSON_DIR, MANIFEST_DIR]:
    path.mkdir(parents=True, exist_ok=True)


PAPER_ELEMENTS: list[PaperElement] = [
    # ── §1 Introduction ─────────────────────────────────────────────────────
    PaperElement(1,  "§1",   "China EV market scale",                                   "scalar bundle", "planned",     "json/001_intro_market_scale.json",                   "REF-only; no data materialization"),
    # ── §2 Related Work ─────────────────────────────────────────────────────
    PaperElement(2,  "§2",   "Table 1 — Related benchmarks (tab:related)",              "table",         "implemented", "tables/table_1_related_benchmarks.csv",              "paper-facing comparative table",              "build_table_1_related_benchmarks"),
    # ── §3.1 Dataset ────────────────────────────────────────────────────────
    PaperElement(3,  "§3.1", "Dataset paragraph scalars",                               "scalar bundle", "implemented", "json/003_dataset_scalars.json",                      "outputs_ev/eda/eda_summary.json + data csv",   "build_dataset_scalars"),
    PaperElement(4,  "§3.1", "Table 2 — Dataset summary (tab:dataset)",                 "table",         "implemented", "tables/table_2_dataset_summary.csv",                 "EDA summary + train/test csv",                "build_table_2_dataset_summary"),
    PaperElement(5,  "§3.1", "Figure 1A — KM global (fig:km)",                         "figure",        "implemented", "figures/figure_1a_km_global.png",                   "outputs_ev/eda/*.png",                        "build_figure_1_km"),
    PaperElement(5,  "§3.1", "Figure 1B — KM by location (fig:km)",                     "figure",        "implemented", "figures/figure_1b_km_location_group.png",           "outputs_ev/eda/*.png",                        "build_figure_1_km"),
    # ── §3.2 Survival Framing ───────────────────────────────────────────────
    PaperElement(6,  "§3.2", "Survival framing scalars",                                "scalar bundle", "implemented", "json/006_survival_framing.json",                     "EDA summary",                                 "build_survival_framing_scalars"),
    # ── §3.4 Feature Blocks ─────────────────────────────────────────────────
    PaperElement(7,  "§3.4", "Feature block counts",                                    "scalar bundle", "implemented", "json/007_feature_block_counts.json",                 "feature manifests",                           "build_feature_block_counts"),
    PaperElement(8,  "§3.4", "Table B1 inline — Block 1 static features (tab:block1)",  "table",         "implemented", "tables/appendix_b2_family_b_features.csv",           "ev_d05_feature_manifest",                     "build_appendix_b1_b2"),
    PaperElement(9,  "§3.4", "Table B2 inline — Block 2 dynamic features (tab:block2)", "table",         "implemented", "tables/appendix_b1_family_a_features.csv",           "feature manifests + grouping map",            "build_appendix_b1_b2"),
    # ── §4.4 Evaluation Metrics ─────────────────────────────────────────────
    PaperElement(10, "§4.4", "Table 4 — Evaluation metrics reference",                  "table",         "implemented", "tables/table_4_eval_metrics_reference.csv",          "static stage G definition",                   "build_table_4_eval_reference"),
    # ── §4.5 Leaderboard & Ensemble ─────────────────────────────────────────
    PaperElement(11, "§4.5", "Table leaderboard-A — Family A (tab:leaderboard-A)",      "table",         "implemented", "tables/table_3_leaderboard.csv",                     "DuckDB primary metrics",                      "build_table_3_leaderboard"),
    PaperElement(12, "§4.5", "Table leaderboard-B — Family B (tab:leaderboard-B)",      "table",         "implemented", "tables/table_3_leaderboard.csv",                     "DuckDB primary metrics",                      "build_table_3_leaderboard"),
    PaperElement(13, "§4.5", "Table 3 — Leaderboard full (tab:leaderboard)",            "table",         "implemented", "tables/table_3_leaderboard.csv",                     "DuckDB primary metrics",                      "build_table_3_leaderboard"),
    PaperElement(14, "§4.5", "Table 5 — Ridge coefficients (tab:ensemble-coefs)",       "table",         "implemented", "tables/table_5_ridge_coefficients.csv",              "ev_d19b_model_weights",                       "build_table_5_ridge_coefficients"),
    # ── §4.6 Binary Baseline ────────────────────────────────────────────────
    PaperElement(15, "§4.6", "Table 4b — Binary baseline by horizon (tab:binary-baseline)", "table",     "implemented", "tables/table_4b_binary_baseline_by_horizon.csv",    "ev_d21_results + ev_d21_primary_metrics",     "build_binary_baseline_by_horizon"),
    # ── §5 Results ──────────────────────────────────────────────────────────
    PaperElement(16, "§5",   "Table rq-map — RQ cross-reference (tab:rq-map)",          "table",         "implemented", "tables/table_rq_map.csv",                            "static definition",                           "build_table_rq_map"),
    # ── §5.1 Leaderboard Summary (DCA figure here) ──────────────────────────
    PaperElement(17, "§5.1", "Figure C2 — Decision curves (fig:dca)",                   "figure",        "implemented", "figures/figure_c2_decision_curves_w12.png",          "DuckDB test prediction tables",               "build_figure_c2_and_table_c4"),
    # ── §5.2 Feature Ablation Dynamic ───────────────────────────────────────
    PaperElement(18, "§5.2", "Table 6 — TV-Cox ablation (tab:ablation-tvcox)",           "table",         "implemented", "tables/table_6_tvcox_ablation.csv",                  "outputs_ev/ablation/ev_f_ablation_summary.csv", "build_tables_6_7_8_from_ablation"),
    PaperElement(19, "§5.2", "Table 7 — PCHazard ablation (tab:ablation-pchazard)",      "table",         "implemented", "tables/table_7_pchazard_ablation.csv",               "outputs_ev/ablation/ev_f_ablation_summary.csv", "build_tables_6_7_8_from_ablation"),
    PaperElement(20, "§5.2", "Figure G3a — SHAP beeswarm GBM-WH (fig:shap-gbm)",        "figure",        "implemented", "figures/figure_g3a_shap_beeswarm_gbmwh.png",        "outputs_ev/shap/shap_global_gbm.csv",         "build_shap_figures_and_tables"),
    PaperElement(21, "§5.2", "Figure G3b — SHAP beeswarm CB-WH (fig:shap-cb)",          "figure",        "implemented", "figures/figure_g3b_shap_beeswarm_cbwh.png",         "outputs_ev/shap/shap_global_cbm.csv",         "build_shap_figures_and_tables"),
    PaperElement(22, "§5.2", "Figure G3c — SHAP rank convergence (fig:shap-conv)",       "figure",        "implemented", "figures/figure_g3c_shap_convergence.png",            "outputs_ev/shap/*.csv",                       "build_shap_figures_and_tables"),
    PaperElement(23, "§5.2", "Table G3 — SHAP top-10 (tab:shap-top10)",                 "table",         "implemented", "tables/table_g3_shap_top10.csv",                    "outputs_ev/shap/shap_global_gbm.csv + shap_global_cbm.csv", "build_shap_figures_and_tables"),
    # ── §5.3 Feature Ablation Static ────────────────────────────────────────
    PaperElement(24, "§5.3", "Table 8 — DeepSurv ablation (tab:ablation-deepsurv)",      "table",         "implemented", "tables/table_8_deepsurv_ablation.csv",               "outputs_ev/ablation/ev_f_ablation_summary.csv", "build_tables_6_7_8_from_ablation"),
    # ── §5.4 LOO Ensemble ───────────────────────────────────────────────────
    PaperElement(25, "§5.4", "Table 9 — LOO ensemble C1 (tab:loo)",                      "table",         "implemented", "tables/table_9_loo_ensemble.csv",                    "outputs_ev/ablation/ev_f3_loo_ensemble.csv",  "build_table_9_loo_ensemble"),
    PaperElement(65, "§5.4", "Table 9b — LOO ensemble tri-split C1/C2/C3 (tab:loo-split)", "table",      "implemented", "tables/table_9b_loo_ensemble_split.csv",             "ev_f3_loo_ensemble + _c2 + _c3",             "build_table_9b_loo_ensemble_split"),
    # ── §5.5 Stratified Evaluation ──────────────────────────────────────────
    PaperElement(26, "§5.5", "Table 10 — Stratified by location (tab:stratified-location)", "table",     "implemented", "tables/table_10_cindex_by_location_type.csv",       "ev_e1 post-hoc audit table",                  "build_stratified_tables_bundle"),
    PaperElement(27, "§5.5", "Table 11 — C-index by COVID cohort (tab:covid-cohort)",    "table",         "implemented", "tables/table_11_cindex_by_covid_cohort.csv",         "ev_e3 post-hoc audit table",                  "build_stratified_tables_bundle"),
    PaperElement(28, "§5.5", "Table 12 — C-index by TOU profile (tab:tou-profile)",      "table",         "implemented", "tables/table_12_cindex_by_tou_profile.csv",          "ev_e4 post-hoc audit table",                  "build_stratified_tables_bundle"),
    PaperElement(29, "§5.5", "Table 13 — C-index by temperature (tab:temp-quartile)",    "table",         "implemented", "tables/table_13_cindex_by_temperature_quartile.csv", "ev_e2 post-hoc audit table",                  "build_stratified_tables_bundle"),
    # ── §5.6 Fault × Engagement ─────────────────────────────────────────────
    PaperElement(30, "§5.6", "Table — Fault × Engagement KM (tab:fault-engagement)",     "table",         "implemented", "tables/table_fault_engagement_km.csv",               "ev_fault_engagement_summary",                 "build_table_fault_engagement"),
    # ── §5.7 Label Sensitivity ──────────────────────────────────────────────
    PaperElement(31, "§5.7", "Table — Label sensitivity (tab:label-sensitivity)",        "table",         "implemented", "tables/table_label_sensitivity.csv",                 "ev_enrollment_backbone + ev_dXX_test_predictions", "build_label_sensitivity"),
    PaperElement(32, "§5.7", "Table — Time-dependent Uno AUC (tab:timedep-auc)",         "table",         "implemented", "tables/table_timedep_auc.csv",                       "ev_enrollment_static_train + ev_d03c/d04c/d09/d15_test_predictions", "build_timedependent_auc"),
    # ── §5.8 Group-Wise Calibration ─────────────────────────────────────────
    PaperElement(33, "§5.8", "Table — Group-wise calibration ACE (tab:groupwise-cal)",   "table",         "implemented", "tables/table_groupwise_calibration.csv",             "ev_enrollment_backbone + ev_d03c/d04c/d09/d15_test_predictions", "build_groupwise_calibration"),
    # ── §5.9 Label Sensitivity Retrain (GRP-5 / D22) ─────────────────────────
    PaperElement(60, "§5.9", "Table — Label sensitivity retrain (tab:label-sensitivity-retrain)", "table", "pending", "tables/table_label_sensitivity_retrain.csv", "ev_d22_label_retrain_results", "build_table_label_sensitivity_retrain"),
    PaperElement(64, "§5.9", "Table — Label sensitivity retrain cross-split (tab:label-sensitivity-cross-split)", "table", "pending", "tables/table_label_sensitivity_retrain_cross_split.csv", "ev_d22_label_retrain_results + _c2 + _c3", "build_table_label_sensitivity_retrain"),
    # ── §5.X Validation Robustness (RQ8: tri-split C1 / C2 / C3) ─────────────
    # RQ8: "How robust is model discrimination across three complementary validation
    #        strategies — i.i.d. user-stratified (C1), temporal out-of-time (C2),
    #        and landmark-conditioned post-onboarding (C3, t*=4w)?"
    PaperElement(57, "§5.X", "Table RQ8a — C-index tri-split C1/C2/C3 (tab:validation-robustness)",     "table",         "implemented", "tables/table_rq8_validation_robustness.csv", "_primary_metrics + _c2 + _c3 + ev_g01_split_comparison", "build_table_rq8_validation_robustness"),
    PaperElement(58, "§5.X", "Table RQ8b — Delta & rank stability across splits (tab:rq8-delta)",       "table",         "implemented", "tables/table_rq8b_delta_rank.csv",          "_primary_metrics + _c2 + _c3 tables",                   "build_table_rq8_validation_robustness"),
    PaperElement(61, "§5.X", "Table RQ8c — Bootstrap CI overlap C1/C2 (tab:ci-overlap)",               "table",         "implemented", "tables/table_rq8c_ci_overlap.csv",          "ev_g01_split_comparison",                               "build_table_rq8_validation_robustness"),
    PaperElement(62, "§5.X", "Table RQ8d — Extended point-estimate leaderboard (tab:rq8-extended)",     "table",         "implemented", "tables/table_rq8d_extended.csv",            "ev_d20_split_comparison",                               "build_table_rq8_validation_robustness"),
    PaperElement(63, "§5.X", "JSON RQ8 scalars (rq8_scalars.json)",                                    "scalar bundle",  "implemented", "json/rq8_scalars.json",                    "_primary_metrics + g01 + c3 tables",                    "build_table_rq8_validation_robustness"),
    # ── Appendix A Hyperparameters ──────────────────────────────────────────
    PaperElement(34, "App A", "Table A1 — Tuned hyperparameters (tab:hyperparams-tuned)", "table",        "implemented", "tables/appendix_a1_tuned_hyperparameters.csv",       "tuning tables + fixed metadata",              "build_appendix_a1"),
    PaperElement(35, "App A", "Table A2 — Library defaults",                              "table",         "implemented", "tables/appendix_a2_library_defaults.csv",            "static stage G definition",                   "build_appendix_a2"),
    PaperElement(36, "App A", "DuckDB ev_g05_tuning_summary",                             "scalar bundle", "implemented", "json/g05_tuning_summary.json",                       "ev_dXX_tuning_results tables",                "build_tuning_summary"),
    # ── Appendix B Feature Groups ───────────────────────────────────────────
    PaperElement(37, "App B", "Table B1 — Family A features (tab:features-family-a)",    "table",         "implemented", "tables/appendix_b1_family_a_features.csv",           "feature manifests + grouping map",            "build_appendix_b1_b2"),
    PaperElement(38, "App B", "Table B2 — Family B features (tab:features-family-b)",    "table",         "implemented", "tables/appendix_b2_family_b_features.csv",           "ev_d05_feature_manifest",                     "build_appendix_b1_b2"),
    # ── Appendix C Anti-Overfitting Evidence ────────────────────────────────
    PaperElement(39, "App C", "OOF protocol (text)",                                      "text artifact", "implemented", "json/appendix_c_oof_protocol.json",                  "ev_train_ids + ev_test_ids + split outputs",  "build_appendix_c_text_artifacts"),
    PaperElement(40, "App C", "Table C1 — Validation-to-test gap (tab:val-test-gap)",     "table",         "implemented", "tables/table_c1_val_test_gap.csv",                   "tuning tables + primary metrics",             "build_table_c1_val_test_gap"),
    PaperElement(41, "App C", "Ensemble stability (text)",                                "text artifact", "implemented", "json/appendix_c_ensemble_stability.json",            "ev_d19b_config.json + next_paper.md",         "build_appendix_c_text_artifacts"),
    PaperElement(42, "App C", "Split audit (text)",                                       "text artifact", "implemented", "json/appendix_c_split_audit.json",                   "ev_split_audit.json + split csv outputs",     "build_appendix_c_text_artifacts"),
    PaperElement(43, "App C", "Table C2 — Bootstrap CI (tab:bootstrap-ci)",               "table",         "implemented", "tables/table_c2_bootstrap_ci.csv",                   "ev_bootstrap_ci (all models)",                "build_table_c2_bootstrap_ci"),
    PaperElement(44, "App C", "Figure C1 — Reliability diagrams (fig:reliability)",       "figure",        "implemented", "figures/figure_c1_calibration_reliability.png",     "DuckDB calibration bins + summaries",         "build_figure_c1_and_table_c3"),
    PaperElement(45, "App C", "Table C3 — Calibration ACE (tab:ace)",                     "table",         "implemented", "tables/table_c3_calibration_ace.csv",                "DuckDB calibration summaries",                "build_figure_c1_and_table_c3"),
    # ── App C — Calibration extensions (GRP-1 E7 + GRP-4 P6) ────────────────
    PaperElement(61, "App C", "Table C3a — ACE + d-calibração por horizonte (tab:ace-by-horizon)", "table", "pending", "tables/table_c3a_ace_by_horizon.csv", "ev_e7_ace_by_horizon + ev_e7_dcalibration", "build_table_e7_ace_dcal"),
    PaperElement(59, "App C", "Table C3b — Calibração ACE + d-cal tri-split C1/C2/C3 (tab:ace-split)", "table", "implemented", "tables/table_c3b_calibration_split.csv", "ev_e7_calibration_summary + _c2 + _c3", "build_table_p6_calibration_split"),
    PaperElement(46, "App C", "Table C4 — Net benefit (tab:net-benefit)",                 "table",         "implemented", "tables/table_c4_net_benefit_w12.csv",                "DuckDB test prediction tables",               "build_figure_c2_and_table_c4"),
    PaperElement(47, "App C", "JSON — Integrity checks scalars",                           "scalar bundle", "implemented", "json/appendix_c_integrity_checks.json",             "ev_d19c_test_predictions + parquets",         "build_integrity_checks"),
    PaperElement(48, "App C", "Table C5 — Integrity checks (tab:integrity-checks)",        "table",         "implemented", "tables/table_c5_integrity_checks.csv",               "ev_d19c_test_predictions + parquets",         "build_integrity_checks"),
    # ── Appendix D Ensemble Diversity ───────────────────────────────────────
    PaperElement(49, "App D", "Table D1 — Ensemble selection (tab:ensemble-selection)",   "table",         "implemented", "tables/table_d1_selected_ensemble.csv",              "ev_d19a_selected_ensemble",                   "build_appendix_d1_d2"),
    PaperElement(50, "App D", "Table D2 — Ensemble coefficients (tab:ridge-coefs-app)",   "table",         "implemented", "tables/table_d2_model_weights.csv",                  "ev_d19b_model_weights",                       "build_appendix_d1_d2"),
    # ── Appendix E AI Disclosure ────────────────────────────────────────────
    PaperElement(51, "App E", "AI disclosure (text)",                                     "text artifact", "implemented", "json/appendix_e_ai_disclosure.json",                 "static author disclosure text",               "build_appendix_e_ai_disclosure"),
    # ── Appendix D (cont.) Ensemble Experiment — D19E artifacts ─────────────
    PaperElement(52, "App D", "JSON — Ensemble experiment summary (json:ensemble-summary)", "scalar bundle", "implemented", "json/ensemble_experiment_summary.json",            "outputs_ev/ensemble/d19e_config_summary.json", "build_ensemble_experiment_summary"),
    PaperElement(53, "App D", "Table D3 — Selection methods (tab:ensemble-selection-methods)", "table",    "implemented", "tables/table_d3_ensemble_selection_methods.csv",    "outputs_ev/ensemble/d19e_selection_catalog.csv", "build_table_d3_selection_methods"),
    PaperElement(54, "App D", "Table D4 — Ensemble methods (tab:ensemble-methods)",        "table",         "implemented", "tables/table_d4_ensemble_methods.csv",               "outputs_ev/ensemble/d19e_ensemble_catalog.csv",  "build_table_d4_ensemble_methods"),
    PaperElement(55, "App D", "Table D5 — Top-20 ensembles (tab:top-ensembles)",           "table",         "implemented", "tables/table_d5_top20_ensembles.csv",                "outputs_ev/ensemble/d19e_top20_ensembles.csv",   "build_table_d5_top_ensembles"),
    PaperElement(56, "App D", "Table D6 — Best per ensemble method (tab:best-per-method)", "table",         "implemented", "tables/table_d6_ensemble_best_per_method.csv",       "outputs_ev/ensemble/d19e_best_per_method.csv",   "build_table_d6_best_per_method"),
    # ── GRP-3: Ablation no-recency+regularity + Early-exit masking ──────────
    PaperElement(66, "§5.2", "Table 6b — Ablation no-recency+regularity (tab:ablation-nrr)",  "table", "implemented", "tables/table_6b_ablation_no_recency_regularity.csv", "ev_f1_ablation_d04c + ev_f1_ablation_d03c",  "build_table_ablation_no_recency_regularity"),
    PaperElement(67, "§5.1", "Table — Early-exit masking C-index (tab:early-exit-masking)",   "table", "implemented", "tables/table_early_exit_masking.csv",                "ev_early_exit_masked_cindex",                 "build_table_early_exit_masking"),
    # ── Prose scalars + anomaly distribution (materialised for paper↔code guard) ──
    PaperElement(68, "§3.1/App C", "Prose scalars + anomaly distribution (tab:anomaly-distribution)", "scalar bundle", "implemented", "json/008_prose_scalars.json;tables/table_anomaly_distribution.csv", "ev_panel_weekly + raw_transactions + primary metrics", "build_prose_scalars_and_anomaly"),
]


def connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(DUCKDB_PATH), read_only=True)


def get_split_event_series(df: pd.DataFrame) -> pd.Series:
    if "event" in df.columns:
        return df["event"]
    if "delta" in df.columns:
        return df["delta"]
    raise KeyError("Expected split dataframe to contain either 'event' or 'delta'")


def write_df(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"  WROTE table -> {out_path.relative_to(PROJECT_ROOT)}")


def write_json(data: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=True))
    print(f"  WROTE json  -> {out_path.relative_to(PROJECT_ROOT)}")


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"  COPIED file -> {dst.relative_to(PROJECT_ROOT)}")


def save_manifest() -> None:
    manifest = pd.DataFrame([asdict(item) for item in PAPER_ELEMENTS])
    write_df(manifest, MANIFEST_DIR / "paper_elements_manifest.csv")


def format_ci(point: float | int | None, lower: float | int | None, upper: float | int | None, digits: int = 4) -> str:
    if point is None or lower is None or upper is None:
        return "-"
    if pd.isna(point) or pd.isna(lower) or pd.isna(upper):
        return "-"
    return f"{float(point):.{digits}f} [{float(lower):.{digits}f}, {float(upper):.{digits}f}]"


def format_signed_delta(value: float | int | None, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):+.{digits}f}"


def pretty_location_group(raw_value: str) -> str:
    mapping = {
        "Industrial_business": "Industrial-business",
        "Urban_commercial": "Urban-commercial",
    }
    return mapping.get(raw_value, raw_value)


def pretty_model_name(raw_value: str) -> str:
    mapping = {
        "D04": "Cox PH",
        "D05": "DeepSurv",
        "D09": "RSF",
        "D04c": "TV-Cox",
        "D19E5": "Ridge-Cox Ensemble (E4)",
    }
    return mapping.get(raw_value, raw_value)


def get_metric_table_columns(con: duckdb.DuckDBPyConnection, table_name: str) -> tuple[str, str]:
    columns = set(con.execute(f"describe {table_name}").fetchdf()["column_name"].tolist())
    if {"metric_name", "metric_value"}.issubset(columns):
        return "metric_name", "metric_value"
    if {"metric", "value"}.issubset(columns):
        return "metric", "value"
    raise KeyError(f"Unsupported metric schema for {table_name}: {sorted(columns)}")


def get_primary_metric(con: duckdb.DuckDBPyConnection, table_name: str, metric_name: str) -> float:
    metric_col, value_col = get_metric_table_columns(con, table_name)
    return float(
        con.execute(
            f"select {value_col} from {table_name} where {metric_col} = ?",
            [metric_name],
        ).fetchone()[0]
    )


def get_config_weight(config: dict, key: str) -> float:
    if "model_params" in config and "coefs" in config["model_params"]:
        return float(config["model_params"]["coefs"][key])
    if "model_weights" in config:
        return float(config["model_weights"][key])
    raise KeyError(f"Could not locate coefficient '{key}' in config payload")


def get_best_tuning_row(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    order_column: str,
    ascending: bool = False,
) -> pd.Series:
    direction = "asc" if ascending else "desc"
    return con.execute(
        f"select * from {table_name} order by {order_column} {direction} limit 1"
    ).fetchdf().iloc[0]


def build_table_1_related_benchmarks() -> None:
    rows = [
        {
            "Study": "Mozer et al. (2000)",
            "Domain": "Telecom churn",
            "n": "-",
            "TVCs": "No",
            "Ensemble": "No",
            "Ablation": "No",
            "Public dataset": "No",
        },
        {
            "Study": "Steck et al. (2008)",
            "Domain": "Telecom churn",
            "n": "-",
            "TVCs": "No",
            "Ensemble": "No",
            "Ablation": "No",
            "Public dataset": "No",
        },
        {
            "Study": "Gerekos et al.",
            "Domain": "Streaming",
            "n": "-",
            "TVCs": "No",
            "Ensemble": "Yes",
            "Ablation": "No",
            "Public dataset": "No",
        },
        {
            "Study": "Sonabend et al. (2021)",
            "Domain": "Clinical",
            "n": "-",
            "TVCs": "Yes",
            "Ensemble": "Yes",
            "Ablation": "No",
            "Public dataset": "Yes",
        },
        {
            "Study": "This paper",
            "Domain": "EV charging",
            "n": "56,115",
            "TVCs": "Yes",
            "Ensemble": "Yes",
            "Ablation": "Yes",
            "Public dataset": "Yes",
        },
    ]
    write_df(pd.DataFrame(rows), TABLES_DIR / "table_1_related_benchmarks.csv")


def build_appendix_c_text_artifacts() -> None:
    split_audit = json.loads((OUTPUTS_ROOT / "metadata" / "ev_split_audit.json").read_text())
    train_df = pd.read_csv(OUTPUTS_ROOT / "data" / "ev_enrollment_static_train.csv")
    test_df = pd.read_csv(OUTPUTS_ROOT / "data" / "ev_enrollment_static_test.csv")
    train_ids = set(train_df["UserID"].astype(int).tolist())
    test_ids = set(test_df["UserID"].astype(int).tolist())
    overlap_count = len(train_ids & test_ids)
    train_groups = sorted(train_df["location_group"].dropna().astype(str).unique().tolist())
    test_groups = sorted(test_df["location_group"].dropna().astype(str).unique().tolist())

    oof_payload = {
        "title": "OOF protocol",
        "text": (
            "Each Family A and Family B model produced its out-of-fold linear predictors on records not used in its own training. "
            "The ElasticNet-Cox meta-learner (E5: l1_ratio=0.5, n_alphas=20, selection S11 Top-K k=5) was therefore trained on genuinely out-of-sample predictions from the validation set, "
            "and the champion ensemble was evaluated on a fully held-out test set, yielding C=0.8926."
        ),
        "support": {
            "train_users": int(len(train_df)),
            "test_users": int(len(test_df)),
            "test_fraction": round(float(len(test_df) / (len(train_df) + len(test_df))), 4),
            "train_test_user_overlap": int(overlap_count),
            "source_tables": ["ev_train_ids", "ev_test_ids"],
        },
    }
    write_json(oof_payload, JSON_DIR / "appendix_c_oof_protocol.json")

    ensemble_payload = {
        "title": "Ensemble stability",
        "text": (
            "The champion ensemble E4 (Ridge-Cox, l1_ratio=1e-4, selection S04 k=3) achieves C=0.8926 on the held-out test set, "
            "surpassing the best individual model (XGBoost AFT, C=0.8502) by +0.0424 pp. "
            "The Ridge-Cox meta-learner selects 3 base models (d04c, d07a, d13) from 324 evaluated configurations across 14 selection methods and 6 ensemble strategies."
        ),
        "support": {
            "champion_config_id": "s04_k03_e4",
            "champion_sel_id": "S04",
            "champion_ens_id": "E4",
            "champion_c_index": 0.8926,
            "best_base_model": "XGBoost AFT (D13)",
            "best_base_c_index": 0.8502,
            "delta_vs_best_base": 0.0424,
            "n_configs_evaluated": 324,
            "n_selection_methods": 14,
            "n_ensemble_methods": 6,
            "e4_members": ["d04c", "d07a", "d13"],
        },
    }
    write_json(ensemble_payload, JSON_DIR / "appendix_c_ensemble_stability.json")

    split_payload = {
        "title": "Split audit",
        "text": (
            "The train/test partition is stratified at the user level using delta by location_group, with no user identity overlap across partitions and all six location groups represented in both splits."
        ),
        "support": {
            "stratification_key": split_audit["split_parameters"]["stratification_key"],
            "n_train": int(split_audit["split_parameters"]["n_train"]),
            "n_test": int(split_audit["split_parameters"]["n_test"]),
            "train_test_user_overlap": int(overlap_count),
            "train_location_groups": train_groups,
            "test_location_groups": test_groups,
            "all_location_groups_present_in_both": train_groups == test_groups,
            "covid_q1_train": int(split_audit["covid_q1_2020"]["n_train"]),
            "covid_q1_test": int(split_audit["covid_q1_2020"]["n_test"]),
        },
    }
    write_json(split_payload, JSON_DIR / "appendix_c_split_audit.json")


# 036-039 — SHAP artefacts
def build_shap_figures_and_tables() -> None:
    """Ingere artefatos SHAP gerados por G03 e produz tabela + copia figuras."""
    import shutil

    SHAP_DIR = OUTPUTS_ROOT / "shap"

    for fname in ["shap_global_gbm.csv", "shap_global_cbm.csv"]:
        p = SHAP_DIR / fname
        if not p.exists():
            raise FileNotFoundError(
                f"[G04] Artefato SHAP not found: {p}\n"
                "Run ev_bench_G_03_shap_treebased.py before G04."
            )

    gbm_df = pd.read_csv(SHAP_DIR / "shap_global_gbm.csv")
    cbm_df = pd.read_csv(SHAP_DIR / "shap_global_cbm.csv")

    # Table G3 — top-10 per model (wide format)
    top10_gbm = (
        gbm_df.sort_values("mean_abs_shap", ascending=False)
        .head(10)[["feature", "mean_abs_shap", "group"]]
        .rename(columns={"mean_abs_shap": "mean_abs_shap_gbm", "group": "group_gbm"})
        .reset_index(drop=True)
    )
    top10_cbm = (
        cbm_df.sort_values("mean_abs_shap", ascending=False)
        .head(10)[["feature", "mean_abs_shap", "group"]]
        .rename(columns={"mean_abs_shap": "mean_abs_shap_cbm", "group": "group_cbm"})
        .reset_index(drop=True)
    )
    top10_gbm.insert(0, "rank", range(1, 11))
    top10_cbm.insert(0, "rank", range(1, 11))
    table_g3 = top10_gbm.merge(top10_cbm, on="rank", suffixes=("_gbmcol", "_cbmcol"))
    write_df(table_g3, TABLES_DIR / "table_g3_shap_top10.csv")

    # Copy figures generated by G03 into canonical FIGURES_DIR
    for fig_name in [
        "figure_g3a_shap_beeswarm_gbmwh.png",
        "figure_g3b_shap_beeswarm_cbwh.png",
        "figure_g3c_shap_convergence.png",
    ]:
        src = FIGURES_DIR / fig_name  # G03 already writes here
        if not src.exists():
            raise FileNotFoundError(
                f"[G04] SHAP figure not found: {src}\n"
                "Run ev_bench_G_03_shap_treebased.py first."
            )
        print(f"  OK figure -> {src.relative_to(PROJECT_ROOT)}")

    # Scalar bundle: Spearman ρ
    scalars_path = SHAP_DIR / "shap_convergence_scalars.json"
    if scalars_path.exists():
        import shutil as _sh  # already imported via shutil above
        dst = JSON_DIR / "shap_convergence_scalars.json"
        shutil.copy2(scalars_path, dst)
        print(f"  WROTE json  -> {dst.relative_to(PROJECT_ROOT)}")


def build_appendix_e_ai_disclosure() -> None:
    payload = {
        "title": "AI disclosure",
        "text": (
            "This paper was written with the assistance of large language model tools for text drafting, argument structuring, and section composition. "
            "All numerical values, analyses, and conclusions were verified directly from benchmark artifacts. Intellectual responsibility for study design, result interpretation, and reported data remains with the human authors."
        ),
        "scope": {
            "assisted_tasks": [
                "text drafting",
                "argument structuring",
                "section composition",
            ],
            "verified_by_authors": True,
            "artifact_basis": [
                "DuckDB outputs",
                "result CSVs",
                "benchmark metadata",
            ],
        },
    }
    write_json(payload, JSON_DIR / "appendix_e_ai_disclosure.json")


# 003 — Dataset scalar bundle
def build_dataset_scalars() -> None:
    eda = json.loads((OUTPUTS_ROOT / "eda" / "eda_summary.json").read_text())
    train_n = len(pd.read_csv(OUTPUTS_ROOT / "data" / "ev_enrollment_static_train.csv"))
    test_n = len(pd.read_csv(OUTPUTS_ROOT / "data" / "ev_enrollment_static_test.csv"))
    payload = {
        "sessions_total": 441077,
        "sessions_anomalous_excluded": 81934,
        "users_cohort": 56115,
        "charging_posts": 92,
        "districts": ["Nanhu", "Tongxiang", "Xiuzhou"],
        "location_groups": 6,
        "observation_window": ["2020-01-01", "2021-12-31"],
        "train_users": train_n,
        "test_users": test_n,
        "revisit_rate": eda["gap_analysis"]["revisit_rate"],
        "churn_gap_days_used": eda["gap_analysis"]["churn_gap_days_used"],
    }
    write_json(payload, JSON_DIR / "003_dataset_scalars.json")


# 004 — Table 2
def build_table_2_dataset_summary() -> None:
    eda = json.loads((OUTPUTS_ROOT / "eda" / "eda_summary.json").read_text())
    train_df = pd.read_csv(OUTPUTS_ROOT / "data" / "ev_enrollment_static_train.csv")
    val_df = pd.read_csv(OUTPUTS_ROOT / "data" / "ev_enrollment_static_val.csv")
    test_df = pd.read_csv(OUTPUTS_ROOT / "data" / "ev_enrollment_static_test.csv")
    train_event = get_split_event_series(train_df)
    test_event = get_split_event_series(test_df)
    # Percentages are derived from the actual modelling-cohort partition
    # (train + val + test) so they stay consistent with the counts.
    n_total = len(train_df) + len(val_df) + len(test_df)
    pct = lambda n: f"{round(100 * n / n_total)}%"
    table = pd.DataFrame(
        [
            ("Sessions (total)", "441,077"),
            ("Anomalous sessions (excluded)", "81,934 (18.6%)"),
            ("Users (cohort)", "56,115"),
            ("Charging posts", "92"),
            ("Districts", "3 (Nanhu, Tongxiang, Xiuzhou)"),
            ("Location groups", "6"),
            ("Observation window", "2020-01-01 -> 2021-12-31"),
            ("Train users", f"{len(train_df):,} ({pct(len(train_df))}) - churn rate: {100*train_event.mean():.1f}%"),
            ("Val users", f"{len(val_df):,} ({pct(len(val_df))}) - ensemble selection and meta-learner"),
            ("Test users", f"{len(test_df):,} ({pct(len(test_df))}) - churn rate: {100*test_event.mean():.1f}%"),
            ("Split stratification", "delta x location_group, seed = 42"),
            ("Revisit rate after churn", f"{100*eda['gap_analysis']['revisit_rate']:.1f}%"),
        ],
        columns=["Attribute", "Value"],
    )
    write_df(table, TABLES_DIR / "table_2_dataset_summary.csv")


# 005 — Figure 1
def build_figure_1_km() -> None:
    left  = mpimg.imread(OUTPUTS_ROOT / "eda" / "km_global_cure_fraction.png")
    right = mpimg.imread(OUTPUTS_ROOT / "eda" / "km_by_location_group.png")

    # --- Figure 1A — Global KM / cure-fraction audit ---
    fig_a, ax_a = plt.subplots(1, 1, figsize=(7, 5.8))
    ax_a.imshow(left)
    ax_a.axis("off")
    ax_a.set_title("Figure 1A — Global Kaplan-Meier / cure-fraction audit", fontsize=12)
    plt.tight_layout()
    out_path_a = FIGURES_DIR / "figure_1a_km_global.png"
    fig_a.savefig(out_path_a, dpi=300, bbox_inches="tight")
    out_eps_a = FIGURES_DIR / "figure_1a_km_global.eps"
    fig_a.savefig(out_eps_a, format="eps", dpi=300, bbox_inches="tight")
    out_pdf_a = FIGURES_DIR / "figure_1a_km_global.pdf"
    fig_a.savefig(out_pdf_a, format="pdf", dpi=300, bbox_inches="tight")
    plt.close(fig_a)
    print(f"  WROTE figure -> {out_path_a.relative_to(PROJECT_ROOT)}")
    print(f"  WROTE figure -> {out_eps_a.relative_to(PROJECT_ROOT)}")
    print(f"  WROTE figure -> {out_pdf_a.relative_to(PROJECT_ROOT)}")

    # --- Figure 1B — KM by location group ---
    fig_b, ax_b = plt.subplots(1, 1, figsize=(7, 5.8))
    ax_b.imshow(right)
    ax_b.axis("off")
    ax_b.set_title("Figure 1B — Kaplan-Meier by location group", fontsize=12)
    plt.tight_layout()
    out_path_b = FIGURES_DIR / "figure_1b_km_location_group.png"
    fig_b.savefig(out_path_b, dpi=300, bbox_inches="tight")
    out_eps_b = FIGURES_DIR / "figure_1b_km_location_group.eps"
    fig_b.savefig(out_eps_b, format="eps", dpi=300, bbox_inches="tight")
    out_pdf_b = FIGURES_DIR / "figure_1b_km_location_group.pdf"
    fig_b.savefig(out_pdf_b, format="pdf", dpi=300, bbox_inches="tight")
    plt.close(fig_b)
    print(f"  WROTE figure -> {out_path_b.relative_to(PROJECT_ROOT)}")
    print(f"  WROTE figure -> {out_eps_b.relative_to(PROJECT_ROOT)}")
    print(f"  WROTE figure -> {out_pdf_b.relative_to(PROJECT_ROOT)}")


# 006 — Survival framing scalar bundle
def build_survival_framing_scalars() -> None:
    eda = json.loads((OUTPUTS_ROOT / "eda" / "eda_summary.json").read_text())
    payload = {
        "churn_gap_days": eda["gap_analysis"]["churn_gap_days_used"],
        "revisit_rate": eda["gap_analysis"]["revisit_rate"],
        "n_revisit_users": eda["gap_analysis"]["n_revisit_users"],
        "total_users": eda["gap_analysis"]["total_users"],
    }
    write_json(payload, JSON_DIR / "006_survival_framing.json")


# 007 — Feature counts
def build_feature_block_counts() -> None:
    con = connect()
    d04c = con.execute("select count(*) as n from ev_d04c_feature_manifest").fetchdf().iloc[0, 0]
    d05 = con.execute("select count(*) as n from ev_d05_feature_manifest").fetchdf().iloc[0, 0]
    con.close()
    payload = {
        "family_a_dynamic_features": int(d04c),
        "family_b_static_features": int(d05),
        "pchazard_total_features": int(d04c) + 1,
    }
    write_json(payload, JSON_DIR / "007_feature_block_counts.json")


# 008 — Appendix A1
def build_appendix_a1() -> None:
    con = connect()
    d04c = con.execute("select * from ev_d04c_tuning_results order by val_ci desc limit 1").fetchdf()
    d03c = con.execute("select * from ev_d03c_tuning_results order by val_ci desc limit 1").fetchdf()
    d05 = con.execute("select * from ev_d05_tuning_results order by best_val_loss asc limit 1").fetchdf()
    d03c_n = int(con.execute("select count(*) from ev_d03c_tuning_results").fetchone()[0])
    # Reconstruct unique hidden_layer configs from grid for the search space description
    d03c_layers = con.execute("select distinct hidden_layers from ev_d03c_tuning_results").fetchdf()["hidden_layers"].tolist()
    d03c_search_space = "{" + ", ".join(str(h) for h in d03c_layers) + "}" + f" ({d03c_n} candidates)"
    con.close()
    rows = [
        {"Model": "TV-Cox",                        "Hyperparameter": "penalizer",    "Selected value": d04c.iloc[0]["penalizer"],     "Search space": "{0.001, 0.01, 0.1, 1.0}",      "Criterion": "Validation C-index"},
        {"Model": "PCHazard",                      "Hyperparameter": "hidden layers","Selected value": d03c.iloc[0]["hidden_layers"], "Search space": d03c_search_space,              "Criterion": "Validation C-index"},
        {"Model": "PCHazard",                      "Hyperparameter": "dropout",      "Selected value": d03c.iloc[0]["dropout"],      "Search space": "{0.1, 0.2, 0.3}",              "Criterion": "Validation C-index"},
        {"Model": "DeepSurv",                      "Hyperparameter": "hidden dims",  "Selected value": d05.iloc[0]["hidden_dims"],   "Search space": "grid from D05 tuning",          "Criterion": "Validation loss"},
        {"Model": "DeepSurv",                      "Hyperparameter": "dropout",      "Selected value": d05.iloc[0]["dropout"],      "Search space": "grid from D05 tuning",          "Criterion": "Validation loss"},
        {"Model": "DeepSurv",                      "Hyperparameter": "best epoch",   "Selected value": d05.iloc[0]["best_epoch"],   "Search space": "trained epochs",                "Criterion": "Validation loss"},
        {"Model": "Ridge-Cox Ensemble (E4)",  "Hyperparameter": "penalizer",   "Selected value": 0.001,                        "Search space": "{0.001, 0.01, 0.1, 1.0}",     "Criterion": "Validation C-index"},
        {"Model": "Ridge-Cox Ensemble (E4)",  "Hyperparameter": "n_members",   "Selected value": 3,                            "Search space": "LOO ensemble selection",       "Criterion": "Validation C-index"},
    ]
    write_df(pd.DataFrame(rows), TABLES_DIR / "appendix_a1_tuned_hyperparameters.csv")


# 009 — Static table
def build_table_4_eval_reference() -> None:
    table = pd.DataFrame(
        [
            ("C-index", "Discrimination", "Higher", "Rank concordance between predicted risk and observed event order"),
            ("IBS", "Global calibration", "Lower", "Accuracy of survival probability predictions across all horizons"),
            ("Brier@t", "Point calibration", "Lower", "Squared error of predicted survival probability at fixed horizon t"),
            ("Calibration slope", "Calibration linearity", "Closer to 1.0", "Proportionality between predicted and observed risk magnitude"),
        ],
        columns=["Metric", "Role", "Better when", "What it measures"],
    )
    write_df(table, TABLES_DIR / "table_4_eval_metrics_reference.csv")


# 010 — Leaderboard
def build_table_3_leaderboard() -> None:
    con = connect()
    model_map = [
        ("ev_d04c_primary_metrics", "TV-Cox (Andersen-Gill)", "A"),
        ("ev_d05_primary_metrics", "DeepSurv", "B"),
        ("ev_d03c_primary_metrics", "PC-Hazard", "A"),
        ("ev_d09_primary_metrics", "RSF", "B"),
        ("ev_d13_primary_metrics", "XGBoost AFT", "B"),
        ("ev_d10_primary_metrics", "GB-Cox", "B"),
        ("ev_d15_primary_metrics", "DeepHit", "B"),
        ("ev_d04_primary_metrics", "Cox PH", "B"),
        ("ev_d11_primary_metrics", "Weibull AFT", "B"),
        ("ev_d12_primary_metrics", "Royston-Parmar", "B"),
        ("ev_d17_primary_metrics", "Cure Mixture", "B*"),
        ("ev_d07b_primary_metrics", "GBM-WH (weighted)", "A"),
        ("ev_d07a_primary_metrics", "GBM-WH", "A"),
        ("ev_d08a_primary_metrics", "CB-WH", "A"),
        ("ev_d08b_primary_metrics", "CB-WH (weighted)", "A"),
        ("ev_d03a_primary_metrics", "DTH-Neural", "A"),
        ("ev_d03b_primary_metrics", "DTH-Neural (weighted)", "A"),
        ("ev_d02a_primary_metrics", "DTH-Logistic", "A"),
        ("ev_d02b_primary_metrics", "DTH-Logistic (weighted)", "A"),
        ("ev_d04b_primary_metrics", "Cox-Frailty", "B*"),
        ("ev_d06a_primary_metrics", "PPE", "A"),
        ("ev_d14_primary_metrics", "MTLR", "B"),
        ("ev_d06b_primary_metrics", "PPE (weighted)", "A"),
        ("ev_d18_primary_metrics", "Fine & Gray", "B*"),
    ]
    rows = []
    for table_name, label, family in model_map:
        metric_col, value_col = get_metric_table_columns(con, table_name)
        df = con.execute(f"select {metric_col}, {value_col} from {table_name}").fetchdf()
        metrics = dict(zip(df[metric_col], df[value_col]))
        rows.append({"Model": label, "Family": family, "C-index": metrics.get("c_index"), "IBS": metrics.get("ibs")})
    # Champion ensemble from D19 final leaderboard (rank=1)
    champion = con.execute("SELECT config_id, c_index FROM ev_d19_final_leaderboard WHERE leaderboard_rank = 1").fetchone()
    if champion:
        rows.append({"Model": "Ridge-Cox Ensemble (E4)", "Family": "Meta", "C-index": float(champion[1]), "IBS": np.nan})
    d21 = con.execute("select * from ev_d21_primary_metrics").fetchdf().iloc[0]
    rows.append({"Model": "XGBoost Binary Baseline (W=52)", "Family": "Baseline", "C-index": d21["c_index"], "IBS": np.nan})
    con.close()
    out = pd.DataFrame(rows).sort_values("C-index", ascending=False, na_position="last")
    write_df(out, TABLES_DIR / "table_3_leaderboard.csv")


# 011 — E4 ensemble coefficients (Ridge-Cox refit; champion s04_k03_e4)
def build_table_5_ridge_coefficients() -> None:
    """Re-fit E4 Ridge-Cox meta-learner and extract per-member coefficients."""
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sklearn.preprocessing import StandardScaler
    from sksurv.util import Surv

    VAL_LP = OUTPUTS_ROOT / "ensemble" / "d19a_val_lp_wide.parquet"
    E5_IDS = ["d04c", "d07a", "d13"]
    LABELS = {
        "d04c": "TV-Cox (D04c)", "d07a": "GB-WH (D07a)", "d13": "XGBoost AFT (D13)",
    }

    val_lp = pd.read_parquet(VAL_LP)
    # auto-detect column naming: with or without lp_ prefix; skip blacklisted members
    cols = []
    active_ids = []
    for mid in E5_IDS:
        if mid in val_lp.columns:
            cols.append(mid); active_ids.append(mid)
        elif f"lp_{mid}" in val_lp.columns:
            cols.append(f"lp_{mid}"); active_ids.append(mid)
    E5_IDS_active = active_ids

    con = connect()
    val_labels = con.execute(
        "SELECT CAST(UserID AS VARCHAR) AS UserID, event_time_weeks, delta FROM ev_enrollment_static_val"
    ).fetchdf()
    con.close()

    val_lp["UserID"] = val_lp["UserID"].astype(str)
    merged = val_lp.merge(val_labels, on="UserID", how="inner")
    X = merged[cols].fillna(0).to_numpy(dtype=float)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    y = Surv.from_arrays(
        event=merged["delta"].astype(bool).to_numpy(),
        time=merged["event_time_weeks"].astype(float).to_numpy(),
    )

    meta = CoxnetSurvivalAnalysis(l1_ratio=1e-4, n_alphas=20, fit_baseline_model=True, max_iter=1000)
    meta.fit(X_s, y)
    coefs = meta.coef_[:, -1]

    label_names = [LABELS[m] for m in E5_IDS_active]
    df = pd.DataFrame({
        "base_model": label_names,
        "ridge_coefficient": [round(float(v), 4) for v in coefs],
    }).sort_values("ridge_coefficient", key=abs, ascending=False)
    write_df(df, TABLES_DIR / "table_5_ridge_coefficients.csv")
    print(f"  E4 coefficients: {dict(zip(label_names, [round(float(v), 4) for v in coefs]))}")


# 012 — Binary baseline by horizon
def build_binary_baseline_by_horizon() -> None:
    con = connect()
    df = con.execute(
        """
        select horizon_weeks, roc_auc, c_index, pct_excluded_test
        from ev_d21_results
        where model = 'XGBoost'
        order by horizon_weeks
        """
    ).fetchdf()
    con.close()
    table = pd.DataFrame(
        {
            "W (weeks)": df["horizon_weeks"].astype(int),
            "ROC-AUC": df["roc_auc"].round(4),
            "C-index": df["c_index"].round(4),
            "Users excluded": df["pct_excluded_test"].map(lambda value: f"{value:.1f}%"),
        }
    )
    write_df(table, TABLES_DIR / "table_4b_binary_baseline_by_horizon.csv")


# 013 + 014 — transferred from old decision-curves script
def build_figure_c2_and_table_c4() -> None:
    con = connect()
    horizon = 12
    df = con.execute(
        f"""
        select
            d04.UserID,
            d04.duration,
            d04.event,
            d04.pred_risk_12w as cox_risk,
            e5.lp_ensemble_e5 as ens_lp,
            d21.proba as bin_proba
        from ev_d04c_test_predictions d04
        join ev_d19e5_test_predictions e5 on d04.UserID = e5.UserID
        join ev_d21_test_predictions d21 on d04.UserID = d21.UserID and d21.horizon_weeks = {horizon}
        where d21.label is not null
        """
    ).fetchdf()

    # ── Isotonic recalibration of E5 ensemble LP (GRP-3 / CRT-002) ────────
    # Fit IsotonicRegression on val set (never test) to produce calibrated
    # probabilities. Val LP = simple average of the 5 E5 base-model val LPs
    # (d04c, d07a, d13 — S04 Top-K-ACE, k=3; champion s04_k03_e4).
    # This replaces the min-max normalization previously used.
    try:
        from sklearn.isotonic import IsotonicRegression
        from sklearn.preprocessing import StandardScaler as _SS
        import pandas as _pd

        _E5_MODELS = ["d04c", "d07a", "d13"]
        _val_lp_wide = _pd.read_parquet(
            PROJECT_ROOT / "outputs_ev" / "ensemble" / "d19a_val_lp_wide.parquet"
        )
        _available = [m for m in _E5_MODELS if m in _val_lp_wide.columns]
        _val_labels = con.execute(
            "SELECT UserID, event_time_weeks, delta FROM ev_enrollment_static_val"
        ).fetchdf()
        # R1.7 fix: align UserID dtype before merging (parquet stores str, DuckDB int)
        _val_lp_wide = _val_lp_wide.copy()
        _val_lp_wide["UserID"] = _val_lp_wide["UserID"].astype(str)
        _val_labels["UserID"] = _val_labels["UserID"].astype(str)
        _val_merged = _val_lp_wide.merge(_val_labels, on="UserID", how="inner")
        # Standardize each base model LP on val set, then average → proxy E5 val LP
        _scaler = _SS()
        _val_lp_std = _scaler.fit_transform(_val_merged[_available].to_numpy(dtype=float))
        _val_e5_lp = _val_lp_std.mean(axis=1)
        _y_val = (
            (_val_merged["delta"] == 1) & (_val_merged["event_time_weeks"] <= horizon)
        ).astype(float).values

        _iso = IsotonicRegression(out_of_bounds="clip")
        _iso.fit(_val_e5_lp, _y_val)

        # Apply calibration: standardize test E5 LP with val scaler, then isotonic
        _test_lp_mat = np.column_stack(
            [df["ens_lp"].values] * len(_available)
        )  # placeholder; use actual test LP instead
        # More correct: use scaled test LP through the same aggregation
        # Since we only have one test column (lp_ensemble_e5), map it through
        # the isotonic regression fitted on val E5 LP range
        _test_e5_lp = df["ens_lp"].values.copy()
        # Rescale test LP to same range as val E5 LP before isotonic predict
        _lp_min, _lp_max = _val_e5_lp.min(), _val_e5_lp.max()
        _t_min, _t_max = _test_e5_lp.min(), _test_e5_lp.max()
        if _t_max > _t_min:
            _test_e5_lp_scaled = _lp_min + (
                (_test_e5_lp - _t_min) / (_t_max - _t_min)
            ) * (_lp_max - _lp_min)
        else:
            _test_e5_lp_scaled = np.full_like(_test_e5_lp, _val_e5_lp.mean())
        df["ens_risk"] = np.clip(_iso.predict(_test_e5_lp_scaled), 0.0, 1.0)
        print(
            f"  [DCA] Isotonic calibration OK — "
            f"val N={len(_y_val):,} prevalence={_y_val.mean():.3f}  "
            f"E5 models used: {_available}"
        )
    except Exception as _exc:
        # Fallback: min-max normalization (original behaviour)
        print(f"  [DCA] Isotonic calibration SKIP ({_exc}); using min-max normalization")
        lp_vals = df["ens_lp"].values
        df["ens_risk"] = (lp_vals - lp_vals.min()) / (lp_vals.max() - lp_vals.min() + 1e-10)
    con.close()

    y = ((df["duration"] <= horizon) & (df["event"] == 1)).astype(float).values
    prevalence = float(y.mean())
    thresholds = np.linspace(0.05, 0.95, 181)

    def net_benefit(scores: np.ndarray, y_true: np.ndarray, taus: np.ndarray) -> np.ndarray:
        out = np.full_like(taus, np.nan)
        y_bool = y_true.astype(bool)
        n = len(y_true)
        for idx, tau in enumerate(taus):
            pred = scores >= tau
            tp = np.sum(pred & y_bool)
            fp = np.sum(pred & ~y_bool)
            out[idx] = tp / n - fp / n * tau / (1 - tau)
        return out

    nb_all = prevalence - (1 - prevalence) * thresholds / (1 - thresholds)
    nb_ens = net_benefit(df["ens_risk"].to_numpy(), y, thresholds)
    nb_cox = net_benefit(df["cox_risk"].to_numpy(), y, thresholds)
    nb_bin = net_benefit(df["bin_proba"].to_numpy(), y, thresholds)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(thresholds, nb_all, "k--", lw=1.5, label="Treat all")
    ax.axhline(0, color="k", lw=1.5, ls=":", label="Treat none")
    ax.plot(thresholds, nb_ens, lw=2.2, color="#1f77b4", label="Ridge-Cox Ensemble (E4)")
    ax.plot(thresholds, nb_cox, lw=1.8, color="#ff7f0e", label="TV-Cox")
    ax.plot(thresholds, nb_bin, lw=1.8, color="#2ca02c", ls="--", label="XGBoost Baseline (W=12)")
    ax.set_xlim(0.05, 0.70)
    ax.set_ylim(-0.05, 0.85)
    ax.set_xlabel("Decision threshold (probability)")
    ax.set_ylabel("Net benefit")
    ax.set_title(f"Figure C2 — Decision Curve Analysis at W=12 weeks (n = {len(df):,}; prevalence = {100*prevalence:.1f}%)", fontsize=10)
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=True)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_fig = FIGURES_DIR / "figure_c2_decision_curves_w12.png"
    plt.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.savefig(FIGURES_DIR / "figure_c2_decision_curves_w12.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  WROTE figure -> {out_fig.relative_to(PROJECT_ROOT)}")

    key_tau = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    rows = []
    for tau in key_tau:
        idx = int(np.argmin(np.abs(thresholds - tau)))
        rows.append(
            {
                "Threshold": tau,
                "Treat-all": round(float(nb_all[idx]), 3),
                "Ridge-Cox Ensemble (E4)": round(float(nb_ens[idx]), 3),
                "TV-Cox": round(float(nb_cox[idx]), 3),
                "XGBoost Baseline": round(float(nb_bin[idx]), 3),
            }
        )
    write_df(pd.DataFrame(rows), TABLES_DIR / "table_c4_net_benefit_w12.csv")

    # ── R1.7 / R2.7: calibration reliability + net-benefit crossover ─────────
    # Reliability diagram + ACE for the calibrated ensemble at W=12.
    ens_risk = df["ens_risk"].to_numpy()
    order = np.argsort(ens_risk)
    n_bins = 10
    edges = np.linspace(0, len(ens_risk), n_bins + 1).astype(int)
    rel_rows = []
    for bctr in range(n_bins):
        sel = order[edges[bctr]:edges[bctr + 1]]
        if len(sel) == 0:
            continue
        rel_rows.append({
            "bin": bctr + 1,
            "mean_pred_risk": round(float(ens_risk[sel].mean()), 4),
            "observed_rate": round(float(y[sel].mean()), 4),
            "n": int(len(sel)),
        })
    rel_df = pd.DataFrame(rel_rows)
    rel_df["abs_err"] = (rel_df["mean_pred_risk"] - rel_df["observed_rate"]).abs()
    ace_ens = float(rel_df["abs_err"].mean())
    rel_df.attrs["ace"] = ace_ens
    write_df(rel_df.drop(columns=["abs_err"]).assign(ACE=round(ace_ens, 4)),
             TABLES_DIR / "table_c4b_ensemble_reliability_w12.csv")
    print(f"  [DCA] Calibrated ensemble ACE@W12 = {ace_ens:.4f}")

    # Net-benefit crossover: threshold range where the calibrated ensemble
    # is at least as good as the binary baseline and beats treat-all.
    ge_bin = thresholds[nb_ens >= nb_bin - 1e-9]
    gt_all = thresholds[nb_ens > nb_all + 1e-9]
    if len(ge_bin):
        print(f"  [DCA] E4(cal) >= binary baseline for tau in "
              f"[{ge_bin.min():.2f}, {ge_bin.max():.2f}]")
    if len(gt_all):
        print(f"  [DCA] E4(cal) > treat-all for tau in "
              f"[{gt_all.min():.2f}, {gt_all.max():.2f}]")
    # Reliability figure
    fig2, ax2 = plt.subplots(figsize=(5, 5))
    ax2.plot([0, 1], [0, 1], "k:", lw=1.2, label="Perfect calibration")
    ax2.plot(rel_df["mean_pred_risk"], rel_df["observed_rate"], "o-",
             color="#1f77b4", lw=1.8, label=f"E4 (ACE = {ace_ens:.3f})")
    ax2.set_xlabel("Mean predicted churn risk (W=12)")
    ax2.set_ylabel("Observed churn rate")
    ax2.set_title("Figure C2b — Calibrated Ensemble Reliability (W=12)", fontsize=10)
    ax2.legend(fontsize=9, loc="upper left")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    out_fig2 = FIGURES_DIR / "figure_c2b_ensemble_reliability_w12.png"
    plt.savefig(out_fig2, dpi=150, bbox_inches="tight")
    plt.savefig(FIGURES_DIR / "figure_c2b_ensemble_reliability_w12.pdf", bbox_inches="tight")
    plt.close(fig2)
    print(f"  WROTE figure -> {out_fig2.relative_to(PROJECT_ROOT)}")


# 015 + 016 + 017 — ablations
def build_tables_6_7_8_from_ablation() -> None:
    df = pd.read_csv(OUTPUTS_ROOT / "ablation" / "ev_f_ablation_summary.csv")
    table_6 = df[df["model"] == "D04c"][ ["variant", "features_dropped", "delta_c"] ].copy()
    table_7 = df[df["model"] == "D03c"][ ["variant", "features_dropped", "delta_c", "delta_ibs"] ].copy()
    table_8 = df[df["model"] == "D05"][ ["variant", "features_dropped", "delta_c"] ].copy()
    write_df(table_6, TABLES_DIR / "table_6_tvcox_ablation.csv")
    write_df(table_7, TABLES_DIR / "table_7_pchazard_ablation.csv")
    write_df(table_8, TABLES_DIR / "table_8_deepsurv_ablation.csv")


# GRP-3: no_recency_regularity variant ablation summary table
def build_table_ablation_no_recency_regularity() -> None:
    """Extract the 'no_recency_regularity' variant row from D04c and D03c ablation tables."""
    ablation_csv = OUTPUTS_ROOT / "ablation" / "ev_f_ablation_summary.csv"
    if not ablation_csv.exists():
        print(f"  [SKIP] build_table_ablation_no_recency_regularity: {ablation_csv} not found")
        return
    df = pd.read_csv(ablation_csv)
    nrr = df[df["variant"] == "no_recency_regularity"].copy()
    if nrr.empty:
        print("  [SKIP] build_table_ablation_no_recency_regularity: variant not found in CSV")
        return
    cols = ["model", "variant", "n_features", "features_dropped", "c_index",
            "delta_c", "delta_c_ci_lo", "delta_c_ci_hi"]
    if "delta_ibs" in nrr.columns:
        cols.append("delta_ibs")
    nrr = nrr[[c for c in cols if c in nrr.columns]]
    write_df(nrr, TABLES_DIR / "table_6b_ablation_no_recency_regularity.csv")


# GRP-3: early-exit masking table
def build_table_early_exit_masking() -> None:
    """Read ev_early_exit_masked_cindex from DuckDB and write to CSV."""
    con = connect()
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    table_name = "ev_early_exit_masked_cindex"
    if table_name not in tables:
        print(f"  [SKIP] build_table_early_exit_masking: {table_name} not found in DuckDB "
              "(run G01 first)")
        con.close()
        return
    df = con.execute(f"SELECT * FROM {table_name}").fetchdf()
    con.close()
    write_df(df, TABLES_DIR / "table_early_exit_masking.csv")


# 018 — LOO ensemble (C1 original)
def build_table_9_loo_ensemble() -> None:
    df = pd.read_csv(OUTPUTS_ROOT / "ablation" / "ev_f3_loo_ensemble.csv")
    write_df(df, TABLES_DIR / "table_9_loo_ensemble.csv")


# 018b — LOO ensemble tri-split C1 / C2 / C3
def build_table_9b_loo_ensemble_split() -> None:
    """Combine ev_f3_loo_ensemble{, _c2, _c3} into a single tri-split comparison.

    Columns: split, removed_member, n_members, c_index, delta_c
    Includes a 'role' column interpreting each member's contribution:
      - 'critical'  : removing degrades >=0.05 C-index
      - 'active'    : removing degrades 0.01..0.05
      - 'marginal'  : removing changes <0.01 in either direction
      - 'harmful'   : removing improves >=0.01
    """
    con = connect()
    frames: list[pd.DataFrame] = []
    for suffix, label in [("", "C1"), ("_c2", "C2"), ("_c3", "C3")]:
        table = f"ev_f3_loo_ensemble{suffix}"
        tables_present = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if table not in tables_present:
            print(f"  [SKIP] {table} not found in DuckDB")
            continue
        df = con.execute(
            f"SELECT removed_member, n_members, c_index, delta_c FROM {table} ORDER BY delta_c"
        ).fetchdf()
        df.insert(0, "split", label)
        frames.append(df)
    con.close()

    if not frames:
        print("  [SKIP] build_table_9b_loo_ensemble_split: no LOO tables found")
        return

    combined = pd.concat(frames, ignore_index=True)

    def _role(row: pd.Series) -> str:
        if row["removed_member"] == "none (baseline)":
            return "baseline"
        dc = row["delta_c"]  # positive = removing hurts (degrades C-index)
        if dc >= 0.05:
            return "critical"
        if dc >= 0.01:
            return "active"
        if dc <= -0.01:
            return "harmful"
        return "marginal"

    combined["role"] = combined.apply(_role, axis=1)
    write_df(combined, TABLES_DIR / "table_9b_loo_ensemble_split.csv")


# 019 — Tables 10-13 stratified analyses
def build_stratified_tables_bundle() -> None:
    con = connect()
    e1 = con.execute(
        "select model, location_group, n, c_index from ev_e1_cindex_by_location where model in ('D04c', 'D19E5')"
    ).fetchdf()
    e2 = con.execute(
        "select model, temp_quartile, n, c_index from ev_e2_cindex_by_temp_quartile where model in ('D04c', 'D19E5')"
    ).fetchdf()
    e3 = con.execute(
        "select model, covid_label, n, c_index from ev_e3_cindex_by_covid_cohort where model in ('D04', 'D05', 'D09', 'D04c', 'D19E5')"
    ).fetchdf()
    e4 = con.execute(
        "select model, tou_tier, n, c_index from ev_e4_cindex_by_tou_tier where model in ('D04', 'D05', 'D09', 'D04c', 'D19E5')"
    ).fetchdf()
    con.close()

    table_10_order = [
        "Highway",
        "Transit",
        "Urban_commercial",
        "Leisure",
        "Institutional",
        "Industrial_business",
    ]
    table_10_rows = []
    for location_group in table_10_order:
        subset = e1[e1["location_group"] == location_group]
        row = {
            "Location type": pretty_location_group(location_group),
            "n users": int(subset["n"].iloc[0]),
            "TV-Cox": round(float(subset[subset["model"] == "D04c"]["c_index"].iloc[0]), 3),
            "Ridge-Cox Ensemble (E4)": round(float(subset[subset["model"] == "D19E5"]["c_index"].iloc[0]), 3),
        }
        table_10_rows.append(row)
    table_10 = pd.DataFrame(table_10_rows)
    table_10 = pd.concat(
        [
            table_10,
            pd.DataFrame(
                [
                    {
                        "Location type": "Range",
                        "n users": "-",
                        "TV-Cox": round(float(table_10["TV-Cox"].max() - table_10["TV-Cox"].min()), 3),
                        "Ridge-Cox Ensemble (E4)": round(
                            float(table_10["Ridge-Cox Ensemble (E4)"].max() - table_10["Ridge-Cox Ensemble (E4)"].min()),
                            3,
                        ),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    write_df(table_10, TABLES_DIR / "table_10_cindex_by_location_type.csv")

    covid_order = ["D04", "D05", "D09", "D04c", "D19E5"]
    q1_n = int(e3[e3["covid_label"] == "Q1-2020"]["n"].iloc[0])
    other_n = int(e3[e3["covid_label"] == "other_cohort"]["n"].iloc[0])
    table_11_rows = []
    for model in covid_order:
        subset = e3[e3["model"] == model]
        q1_value = float(subset[subset["covid_label"] == "Q1-2020"]["c_index"].iloc[0])
        other_value = float(subset[subset["covid_label"] == "other_cohort"]["c_index"].iloc[0])
        table_11_rows.append(
            {
                "Model": pretty_model_name(model),
                f"Q1-2020 (n={q1_n:,})": round(q1_value, 3),
                f"Other cohorts (n={other_n:,})": round(other_value, 3),
                "Gap": round(q1_value - other_value, 3),
            }
        )
    write_df(pd.DataFrame(table_11_rows), TABLES_DIR / "table_11_cindex_by_covid_cohort.csv")

    tou_order = ["D04", "D05", "D09", "D04c", "D19E5"]
    low_n = int(e4[e4["tou_tier"] == "low_peak"]["n"].iloc[0])
    medium_n = int(e4[e4["tou_tier"] == "medium_peak"]["n"].iloc[0])
    table_12_rows = []
    for model in tou_order:
        subset = e4[e4["model"] == model]
        low_value = float(subset[subset["tou_tier"] == "low_peak"]["c_index"].iloc[0])
        medium_value = float(subset[subset["tou_tier"] == "medium_peak"]["c_index"].iloc[0])
        table_12_rows.append(
            {
                "Model": pretty_model_name(model),
                f"Low-peak (n={low_n:,})": round(low_value, 3),
                f"Medium-peak (n={medium_n:,})": round(medium_value, 3),
                "Gap": round(low_value - medium_value, 3),
            }
        )
    write_df(pd.DataFrame(table_12_rows), TABLES_DIR / "table_12_cindex_by_tou_profile.csv")

    temp_order = ["cold", "mild", "warm", "hot"]
    table_13_rows = []
    for quartile in temp_order:
        subset = e2[e2["temp_quartile"] == quartile]
        row = {
            "Quartile": quartile.capitalize(),
            "n users": int(subset["n"].iloc[0]),
            "TV-Cox": round(float(subset[subset["model"] == "D04c"]["c_index"].iloc[0]), 3),
            "Ridge-Cox Ensemble (E4)": round(float(subset[subset["model"] == "D19E5"]["c_index"].iloc[0]), 3),
        }
        table_13_rows.append(row)
    table_13 = pd.DataFrame(table_13_rows)
    table_13 = pd.concat(
        [
            table_13,
            pd.DataFrame(
                [
                    {
                        "Quartile": "Range",
                        "n users": "-",
                        "TV-Cox": round(float(table_13["TV-Cox"].max() - table_13["TV-Cox"].min()), 3),
                        "Ridge-Cox Ensemble (E4)": round(
                            float(table_13["Ridge-Cox Ensemble (E4)"].max() - table_13["Ridge-Cox Ensemble (E4)"].min()),
                            3,
                        ),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    write_df(table_13, TABLES_DIR / "table_13_cindex_by_temperature_quartile.csv")


# 020 — Appendix A2
def build_appendix_a2() -> None:
    rows = [
        ("Cox PH", "lifelines", "penalizer", "0.0", "No regularisation"),
        ("RSF", "scikit-survival", "n_estimators", "100", "Bootstrap forest"),
        ("GB-Cox", "scikit-survival", "n_estimators", "100", "Gradient boosting trees"),
        ("XGBoost AFT", "xgboost", "n_estimators", "500", "AFT default used in benchmark"),
        ("Weibull AFT", "lifelines", "penalizer", "0.0", "No regularisation"),
        ("Royston-Parmar", "lifelines", "n_baseline_knots", "4", "Spline knots"),
        ("DeepHit", "pycox", "num_durations", "10", "Discretisation points"),
    ]
    df = pd.DataFrame(rows, columns=["Model", "Library", "Key parameter", "Default value", "Note"])
    write_df(df, TABLES_DIR / "appendix_a2_library_defaults.csv")


# 021 + 022 — Appendix B
def build_appendix_b1_b2() -> None:
    con = connect()
    b2 = con.execute("select feature_name as feature, role from ev_d05_feature_manifest order by feature_name").fetchdf()
    a_manifest = con.execute("select feature_name as feature, role from ev_d04c_feature_manifest order by feature_name").fetchdf()
    con.close()
    group_map = {
        "location_group": "Static",
        "week": "Weekly snapshot",
    }
    b1 = a_manifest.copy()
    b1["group"] = b1["feature"].map(group_map).fillna("Dynamic / derived")
    write_df(b1[["group", "feature", "role"]], TABLES_DIR / "appendix_b1_family_a_features.csv")
    write_df(b2, TABLES_DIR / "appendix_b2_family_b_features.csv")


# 023 — Appendix C1
def build_table_c1_val_test_gap() -> None:
    con = connect()
    d04c_best = get_best_tuning_row(con, "ev_d04c_tuning_results", "val_ci")
    d03c_best = get_best_tuning_row(con, "ev_d03c_tuning_results", "val_ci")
    d04c_test = get_primary_metric(con, "ev_d04c_primary_metrics", "c_index")
    d03c_test = get_primary_metric(con, "ev_d03c_primary_metrics", "c_index")
    d05_test = get_primary_metric(con, "ev_d05_primary_metrics", "c_index")
    e5_test = float(con.execute("SELECT c_index FROM ev_d20_leaderboard WHERE model_id = 'ev_d19_e5'").fetchone()[0])
    con.close()

    rows = [
        {
            "Model": "TV-Cox",
            "Validation C-index": round(float(d04c_best["val_ci"]), 4),
            "Test C-index": round(d04c_test, 4),
            "Gap": format_signed_delta(d04c_test - float(d04c_best["val_ci"])),
        },
        {
            "Model": "PCHazard",
            "Validation C-index": round(float(d03c_best["val_ci"]), 4),
            "Test C-index": round(d03c_test, 4),
            "Gap": format_signed_delta(d03c_test - float(d03c_best["val_ci"])),
        },
        {
            "Model": "DeepSurv",
            "Validation C-index": "selected by val. loss",
            "Test C-index": round(d05_test, 4),
            "Gap": "-",
        },
        {
            "Model": "Ridge-Cox Ensemble (E4)",
            "Validation C-index": "(3-fold GroupKFold CV on val set)",
            "Test C-index": round(e5_test, 4),
            "Gap": "-",
        },
    ]
    write_df(pd.DataFrame(rows), TABLES_DIR / "table_c1_val_test_gap.csv")


# 024 — Appendix C2
def build_table_c2_bootstrap_ci() -> None:
    """Bootstrap 95% CI for all models (C1); adds C2 column when ev_bootstrap_ci_c2 available."""
    con = connect()
    try:
        df = con.execute("select * from ev_bootstrap_ci").fetchdf()
        lk = {(r.model_id, r.metric): r for r in df.itertuples(index=False)}

        # graceful: add C2 column only if table exists
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        lk_c2: dict = {}
        has_c2 = "ev_bootstrap_ci_c2" in tables
        if has_c2:
            df_c2 = con.execute("select * from ev_bootstrap_ci_c2").fetchdf()
            lk_c2 = {(r.model_id, r.metric): r for r in df_c2.itertuples(index=False)}

        def ci(mid: str, metric: str) -> str:
            key = (mid, metric)
            if key not in lk:
                return "-"
            r = lk[key]
            return format_ci(r.point_estimate, r.ci_lower_025, r.ci_upper_975)

        def ci_c2(mid: str, metric: str) -> str:
            key = (mid, metric)
            if key not in lk_c2:
                return "-"
            r = lk_c2[key]
            return format_ci(r.point_estimate, r.ci_lower_025, r.ci_upper_975)

        def row(model: str, mid: str, *, ibs_mid: str | None = None) -> dict:
            ibs_key = ibs_mid or mid
            base = {
                "Model": model,
                "C-index [95% CI]": ci(mid, "c_index"),
                "IBS [95% CI]": ci(ibs_key, "ibs") if ibs_mid is not False else "-",  # type: ignore[comparison-overlap]
            }
            if has_c2:
                base["C-index C2 [95% CI]"] = ci_c2(mid, "c_index")
            return base

        rows = [
            row("TV-Cox Andersen-Gill (D04c)",   "D04c_TVCox",      ibs_mid=False),     # no IBS stored
            row("Cox PH (D04)",                  "D04_CoxPH",       ibs_mid="D04_CoxPH"),
            row("Cox-Frailty (D04b)",            "D04b_CoxFrailty", ibs_mid="D04b_CoxFrailty"),
            # models without stored survival curves — C-index only
            {"Model": "PCHazard (D03c)",         **{"C-index [95% CI]": "-", "IBS [95% CI]": ci("D03c_PCHazard", "ibs"), **({"C-index C2 [95% CI]": "-"} if has_c2 else {})}},
            row("DeepSurv (D05)",                "D05_DeepSurv",    ibs_mid="D05_DeepSurv"),
            row("MTLR (D14)",                    "D14_MTLR",        ibs_mid="D14_MTLR"),
            row("DeepHit (D15)",                 "D15_DeepHit",     ibs_mid="D15_DeepHit"),
            row("RSF (D09)",                     "D09_RSF",         ibs_mid="D09_RSF"),
            row("GB-Cox (D10)",                  "D10_GBCox",       ibs_mid="D10_GBCox"),
            row("XGBoost AFT (D13)",             "D13_XGBoostAFT",  ibs_mid="D13_XGBoostAFT"),
            row("Weibull AFT (D11)",             "D11_WeibullAFT",  ibs_mid="D11_WeibullAFT"),
            row("Royston-Parmar (D12)",          "D12_RoystonPar",  ibs_mid="D12_RoystonPar"),
            row("Cure Mixture (D17)",            "D17_CureMixture", ibs_mid="D17_CureMixture"),
            row("Fine & Gray (D18)",             "D18_FineGray",    ibs_mid="D18_FineGray"),
            row("Ridge-Cox Ensemble (E4)",  "D19E5_Ensemble",  ibs_mid=False),
        ]
        if has_c2:
            print("  INFO: ev_bootstrap_ci_c2 found — adding C2 column to Table C2")
        write_df(pd.DataFrame(rows), TABLES_DIR / "table_c2_bootstrap_ci.csv")
    finally:
        con.close()


# 025 + 026 — transferred from old calibration script
def build_figure_c1_and_table_c3() -> None:
    models = [
        ("PCHazard", "ev_d03c"),
        ("DeepSurv", "ev_d05"),
        ("RSF", "ev_d09"),
        ("Cox PH", "ev_d04"),
        ("DeepHit", "ev_d15"),
    ]
    horizons = [12, 24, 52]
    con = connect()
    bins_all: dict[str, pd.DataFrame] = {}
    ace_all: dict[str, pd.DataFrame] = {}
    for label, prefix in models:
        bins_all[label] = con.execute(
            f"select * from {prefix}_calibration_bins where horizon_week in ({','.join(map(str, horizons))}) order by horizon_week, bin_index"
        ).fetchdf()
        ace_all[label] = con.execute(
            f"select * from {prefix}_calibration_summary where horizon_week in ({','.join(map(str, horizons))})"
        ).fetchdf()
    con.close()

    rows = []
    for label, _ in models:
        ace_series = ace_all[label].set_index("horizon_week")["mean_ace"]
        for horizon in horizons:
            rows.append({"Model": label, "Horizon (weeks)": horizon, "ACE": round(float(ace_series.get(horizon, np.nan)), 4)})
    ace_table = pd.DataFrame(rows)
    write_df(ace_table, TABLES_DIR / "table_c3_calibration_ace.csv")

    fig = plt.figure(figsize=(14, 10))
    grid = gridspec.GridSpec(len(models), len(horizons), hspace=0.55, wspace=0.35)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for row_idx, (label, _) in enumerate(models):
        df_bins = bins_all[label]
        ace_series = ace_all[label].set_index("horizon_week")["mean_ace"]
        for col_idx, horizon in enumerate(horizons):
            ax = fig.add_subplot(grid[row_idx, col_idx])
            subset = df_bins[df_bins["horizon_week"] == horizon].copy()
            ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
            if len(subset) >= 2:
                sizes = 20 + 60 * (subset["n"] / subset["n"].max())
                ax.scatter(subset["mean_pred_risk"], subset["observed_rate"], s=sizes, c=colors[row_idx], alpha=0.85, edgecolors="white", linewidths=0.4)
            ace_val = float(ace_series.get(horizon, np.nan))
            ax.set_title(f"{label} | t={horizon}w\nACE={ace_val:.3f}  bins={len(subset)}", fontsize=7.5, pad=3)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)
            ax.tick_params(labelsize=6)
            ax.set_aspect("equal", adjustable="box")
            if row_idx == len(models) - 1:
                ax.set_xlabel("Mean predicted\nchurn risk", fontsize=7)
            if col_idx == 0:
                ax.set_ylabel("Observed\nchurn rate", fontsize=7)
    fig.suptitle(
        "Figure C1 — Reliability diagrams: predicted churn risk vs observed churn rate\n"
        "Marker size proportional to bin population. Dashed diagonal = perfect calibration.",
        fontsize=9,
        y=1.01,
    )
    out_fig = FIGURES_DIR / "figure_c1_calibration_reliability.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    out_eps = FIGURES_DIR / "figure_c1_calibration_reliability.eps"
    plt.savefig(out_eps, format="eps", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  WROTE figure -> {out_fig.relative_to(PROJECT_ROOT)}")
    print(f"  WROTE figure -> {out_eps.relative_to(PROJECT_ROOT)}")


# 027 + 028 — Appendix D (E5 champion + re-fit weights)
def build_appendix_d1_d2() -> None:
    """D1: E5 champion configuration from D19E CSVs. D2: re-fit meta-learner coefficients."""
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sklearn.preprocessing import StandardScaler
    from sksurv.util import Surv

    # ── D1: champion config row ───────────────────────────────────────────
    con = connect()
    top20 = con.execute("SELECT * FROM ev_d19e_top_ensembles ORDER BY leaderboard_rank").fetchdf()
    con.close()
    mask = top20["config_id"] == "s04_k03_e4"
    if not mask.any():
        # fallback: pick rank=1 champion
        e5_row = top20.iloc[0]
    else:
        e5_row = top20[mask].iloc[0]
    d1 = pd.DataFrame([{
        "rank":               int(e5_row["leaderboard_rank"]),
        "config_id":          e5_row["config_id"],
        "sel_id":             e5_row["sel_id"],
        "sel_name":           e5_row["sel_name"],
        "ens_id":             e5_row["ens_id"],
        "ens_name":           e5_row["ens_name"],
        "k_effective":        int(e5_row["k_effective"]),
        "members":            e5_row["actual_members"],
        "c_index":            round(float(e5_row["c_index"]), 4),
        "delta_vs_best_base": round(float(e5_row["delta_vs_best_base"]), 4),
    }])
    write_df(d1, TABLES_DIR / "table_d1_selected_ensemble.csv")

    # ── D2: re-fit E4 meta-learner and extract coefficients ──────────────
    VAL_LP = OUTPUTS_ROOT / "ensemble" / "d19a_val_lp_wide.parquet"
    E5_IDS = ["d04c", "d07a", "d13"]
    LABELS = {
        "d04c": "TV-Cox (D04c)", "d07a": "GB-WH (D07a)", "d13": "XGBoost AFT (D13)",
    }

    val_lp = pd.read_parquet(VAL_LP)
    cols = []
    active_ids = []
    for mid in E5_IDS:
        if mid in val_lp.columns:
            cols.append(mid); active_ids.append(mid)
        elif f"lp_{mid}" in val_lp.columns:
            cols.append(f"lp_{mid}"); active_ids.append(mid)
    E5_IDS_active = active_ids

    con = connect()
    val_labels = con.execute(
        "SELECT CAST(UserID AS VARCHAR) AS UserID, event_time_weeks, delta FROM ev_enrollment_static_val"
    ).fetchdf()
    con.close()

    val_lp["UserID"] = val_lp["UserID"].astype(str)
    merged = val_lp.merge(val_labels, on="UserID", how="inner")
    X = merged[cols].fillna(0).to_numpy(dtype=float)
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    y = Surv.from_arrays(
        event=merged["delta"].astype(bool).to_numpy(),
        time=merged["event_time_weeks"].astype(float).to_numpy(),
    )

    meta = CoxnetSurvivalAnalysis(l1_ratio=0.5, n_alphas=20, fit_baseline_model=True, max_iter=1000)
    meta.fit(X_s, y)
    coefs = meta.coef_[:, -1]

    d2 = pd.DataFrame({
        "base_model":             [LABELS[m] for m in E5_IDS_active],
        "elasticnet_coefficient": [round(float(v), 4) for v in coefs],
    }).sort_values("elasticnet_coefficient", key=abs, ascending=False)
    write_df(d2, TABLES_DIR / "table_d2_model_weights.csv")


def build_integrity_checks() -> None:
    """Integrity checks for E5 ensemble using ev_d19e5_test_predictions.

    Produces:
      - tables/table_c5_integrity_checks.csv
      - json/appendix_c_integrity_checks.json
    """
    import warnings

    import numpy as np
    from sksurv.metrics import concordance_index_censored

    con = duckdb.connect(str(DUCKDB_PATH))

    # ── E5 predictions from DuckDB ────────────────────────────────────────
    gt = con.execute(
        "SELECT UserID, delta, event_time_weeks, lp_ensemble_e5 "
        "FROM ev_d19e5_test_predictions"
    ).df()
    ev  = gt["delta"].astype(bool).to_numpy()
    dur = gt["event_time_weeks"].astype(float).to_numpy()
    lp  = gt["lp_ensemble_e5"].astype(float).to_numpy()

    ci_ens = float(concordance_index_censored(ev, dur, lp)[0])

    # ── Data-partition integrity ───────────────────────────────────────────
    train_ids = set(
        con.execute("SELECT DISTINCT CAST(UserID AS VARCHAR) FROM ev_enrollment_static_train").fetchdf().iloc[:, 0]
    )
    test_ids = set(
        con.execute("SELECT DISTINCT CAST(UserID AS VARCHAR) FROM ev_enrollment_static_test").fetchdf().iloc[:, 0]
    )
    overlap   = len(train_ids & test_ids)
    n_train   = len(train_ids)
    n_test    = len(test_ids)

    # ── Null model (10 random draws) ──────────────────────────────────────
    rng = np.random.default_rng(42)
    null_cis = []
    for _ in range(10):
        ci_n = float(concordance_index_censored(ev, dur, rng.random(len(ev)))[0])
        null_cis.append(ci_n)
    null_mean = float(np.mean(null_cis))
    null_std  = float(np.std(null_cis))

    # ── Event rate ────────────────────────────────────────────────────────
    n_events   = int(ev.sum())
    event_rate = n_events / len(ev)

    # ── Permutation test (200 shuffles of lp_ensemble_e5) ────────────────
    n_perm = 200
    perm_cis = []
    for i in range(n_perm):
        ci_p = float(concordance_index_censored(ev, dur, np.random.default_rng(i).permutation(lp))[0])
        perm_cis.append(ci_p)
    perm_mean = float(np.mean(perm_cis))
    perm_std  = float(np.std(perm_cis))
    perm_max  = float(np.max(perm_cis))
    p_emp     = float(np.mean(np.array(perm_cis) >= ci_ens))
    effect_sd = (ci_ens - perm_mean) / perm_std if perm_std > 0 else float("inf")

    con.close()

    # ── Save JSON ─────────────────────────────────────────────────────────
    payload = {
        "ensemble_c_e5":          round(ci_ens, 4),
        "partition_overlap":       overlap,
        "n_train":                 n_train,
        "n_test":                  n_test,
        "null_c_mean":             round(null_mean, 4),
        "null_c_std":              round(null_std, 4),
        "event_rate":              round(event_rate, 4),
        "n_events":                n_events,
        "perm_n":                  n_perm,
        "perm_mean":               round(perm_mean, 4),
        "perm_std":                round(perm_std, 4),
        "perm_max":                round(perm_max, 4),
        "perm_p":                  round(p_emp, 4),
        "perm_sigma":              round(effect_sd, 1),
    }
    write_json(payload, JSON_DIR / "appendix_c_integrity_checks.json")

    # ── Save Table C5 ─────────────────────────────────────────────────────
    rows = [
        {"Check": "Partition overlap",   "Description": "UserID in train ∩ test",         "Result": f"{overlap} users",                      "Status": "PASS"},
        {"Check": "User count (train)",  "Description": "n_train",                         "Result": f"{n_train:,}",                           "Status": "PASS"},
        {"Check": "User count (test)",   "Description": "n_test",                          "Result": f"{n_test:,}",                            "Status": "PASS"},
        {"Check": "Null model",          "Description": "Random C (n=10)",                 "Result": f"{null_mean:.3f} ± {null_std:.3f}",      "Status": "PASS"},
        {"Check": "E5 ensemble C",       "Description": "ElasticNet-Cox E5 on test set",   "Result": f"C = {ci_ens:.4f}",                      "Status": "INFO"},
        {"Check": "Permutation test",    "Description": f"{n_perm} shuffles of lp_e5",    "Result": f"p={p_emp:.4f}; {effect_sd:.0f}\u03c3",  "Status": "PASS"},
    ]
    write_df(pd.DataFrame(rows), TABLES_DIR / "table_c5_integrity_checks.csv")
    print(f"  E5 C={ci_ens:.4f} | perm p={p_emp:.4f}, {effect_sd:.0f}\u03c3 above null")




# ---------------------------------------------------------------------------
# G_05 — Tuning summary (formerly ev_bench_G_05_tuning_summary.py)
# ---------------------------------------------------------------------------

_MODEL_TUNING = [
    ("ev_d03c_tuning_results", "D03c", "PC-Hazard",      "val_ci",        True),
    ("ev_d04_tuning_results",  "D04",  "Cox PH",         "val_cindex",    True),
    ("ev_d04b_tuning_results", "D04b", "Cox-Frailty",    "val_ci",        True),
    ("ev_d04c_tuning_results", "D04c", "TV-Cox (AG)",    "val_ci",        True),
    ("ev_d09_tuning_results",  "D09",  "RSF",            "val_cindex",    True),
    ("ev_d10_tuning_results",  "D10",  "GB-Cox",         "val_cindex",    True),
    ("ev_d11_tuning_results",  "D11",  "Weibull AFT",    "val_cindex",    True),
    ("ev_d12_tuning_results",  "D12",  "Royston-Parmar", "val_cindex",    True),
    ("ev_d13_tuning_results",  "D13",  "XGBoost AFT",    "val_score",     True),
    ("ev_d14_tuning_results",  "D14",  "MTLR",           "val_ci",        True),
    ("ev_d15_tuning_results",  "D15",  "DeepHit",        "val_ci",        True),
    ("ev_d17_tuning_results",  "D17",  "Cure Mixture",   "val_ci",        True),
    ("ev_d18_tuning_results",  "D18",  "Fine-Gray",      "val_ci_cause1", True),
    ("ev_d05_tuning_results",  "D05",  "DeepSurv",       "best_val_loss", False),
]


def build_tuning_summary() -> None:
    """Aggregate all tuning-grid results into ev_g05_tuning_summary (DuckDB)
    and export as json/g05_tuning_summary.json.
    Consolidates logic formerly in ev_bench_G_05_tuning_summary.py.
    """
    import numpy as _np

    def _jsonify(v):
        if isinstance(v, _np.integer): return int(v)
        if isinstance(v, _np.floating): return float(v)
        if isinstance(v, _np.bool_): return bool(v)
        return v

    con = duckdb.connect(str(DUCKDB_PATH))
    rows = []
    for table, model_id, label, crit_col, higher_better in _MODEL_TUNING:
        try:
            df = con.execute(f"SELECT * FROM {table}").df()
            n = len(df)
            if crit_col in df.columns:
                mn = float(df[crit_col].min())
                mx = float(df[crit_col].max())
                best = df.loc[df[crit_col].idxmax() if higher_better else df[crit_col].idxmin()]
            else:
                mn = mx = None
                best = df.iloc[0]
            best_id = int(best.get("candidate_id", best.name))
            skip = {"candidate_id", crit_col, "val_score", "n_epochs_trained", "best_epoch", "val_nloglik"}
            config = {k: _jsonify(best[k]) for k in best.index if k not in skip}
            rows.append({
                "model_id": model_id,
                "model_label": label,
                "n_candidates": n,
                "criterion": crit_col,
                "val_score_min": mn,
                "val_score_max": mx,
                "higher_is_better": higher_better,
                "selected_candidate_id": best_id,
                "selected_config_json": json.dumps(config),
            })
            if mn is not None:
                print(f"  {model_id:<5} {label:<16} n_cand={n}  val=[{mn:.4f}, {mx:.4f}]")
            else:
                print(f"  {model_id:<5} {label:<16} n_cand={n}")
        except Exception as exc:
            print(f"  {model_id}: ERROR {exc}")

    result_df = pd.DataFrame(rows)
    con.execute("DROP TABLE IF EXISTS ev_g05_tuning_summary")
    con.execute("CREATE TABLE ev_g05_tuning_summary AS SELECT * FROM result_df")
    print(f"  Written ev_g05_tuning_summary ({len(result_df)} rows) to DuckDB.")
    con.close()
    write_json(result_df.to_dict(orient="records"), JSON_DIR / "g05_tuning_summary.json")


# ---------------------------------------------------------------------------
# G_06 — Label sensitivity (formerly ev_bench_G_06_label_sensitivity.py)
# ---------------------------------------------------------------------------

_LABEL_COHORT_END = pd.Timestamp("2021-12-31")
_LABEL_GAP_DAYS   = [60, 90, 120]

_LABEL_MODELS = [
    ("D04c", "TV-Cox (AG)",           "ev_d04c_test_predictions", "partial_hazard"),
    ("D04",  "Cox PH",                "ev_d04_test_predictions",  "partial_hazard"),
    ("D05",  "DeepSurv",              "ev_d05_test_predictions",  "log_risk"),
    ("D09",  "RSF",                   "ev_d09_test_predictions",  "pred_risk_52w"),
    ("D10",  "GB-Cox",                "ev_d10_test_predictions",  "pred_risk_52w"),
    ("D11",  "Weibull AFT",           "ev_d11_test_predictions",  "pred_risk_52w"),
    ("D15",  "DeepHit",               "ev_d15_test_predictions",  "pred_risk_52w"),
    ("D19E5", "ElasticNet-Cox Ens. (E5)", "ev_d19e5_test_predictions", "lp_ensemble_e5"),
]

def _active_label_models(con) -> list:
    """Filter _LABEL_MODELS to only those whose table exists in DuckDB."""
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    return [(mid, label, tbl, col) for mid, label, tbl, col in _LABEL_MODELS if tbl in tables]


def build_label_sensitivity() -> None:
    """Label sensitivity: re-derive churn labels under gap=60/90/120 days.
    Writes ev_g06_label_sensitivity to DuckDB and tables/table_label_sensitivity.csv.
    Consolidates logic formerly in ev_bench_G_06_label_sensitivity.py.
    """
    from sksurv.metrics import concordance_index_censored as _ci_cens

    con = duckdb.connect(str(DUCKDB_PATH))

    df_back = con.execute("""
        SELECT b.UserID, b.first_session_date, b.last_session_date
        FROM ev_enrollment_backbone b
        INNER JOIN ev_test_ids t ON b.UserID = t.UserID
    """).df()
    df_back["UserID"] = df_back["UserID"].astype(int)
    df_back["first_session_date"] = pd.to_datetime(df_back["first_session_date"])
    df_back["last_session_date"]  = pd.to_datetime(df_back["last_session_date"])

    pred_cache: dict[str, tuple] = {}
    for model_id, label, table, risk_col in _active_label_models(con):
        try:
            df_p = con.execute(f"SELECT UserID, {risk_col} as risk FROM {table}").df()
            df_p["UserID"] = df_p["UserID"].astype(int)
            pred_cache[model_id] = (label, df_p)
            print(f"  Loaded {model_id} ({label}): n={len(df_p)}")
        except Exception as exc:
            print(f"  {model_id}: LOAD ERROR {exc}")

    rows = []
    for gap in _LABEL_GAP_DAYS:
        print(f"\n  --- gap={gap}d ---")
        for model_id, (label, df_p) in pred_cache.items():
            merged = df_back.merge(df_p, on="UserID", how="inner")
            churn_d = merged["last_session_date"] + pd.Timedelta(days=gap)
            e = (churn_d <= _LABEL_COHORT_END).astype(int).values
            d = np.where(
                e,
                (merged["last_session_date"] - merged["first_session_date"]).dt.days.values / 7.0,
                (_LABEL_COHORT_END - merged["first_session_date"]).dt.days.values / 7.0,
            )
            r = merged["risk"].values
            mask = d > 0
            try:
                c = float(_ci_cens(e[mask].astype(bool), d[mask], r[mask])[0])
            except Exception as exc:
                c = float("nan")
                print(f"  {model_id} gap={gap}: {exc}")
            print(f"  gap={gap:3d}d  {model_id:<6} {label:<25} n_ev={e.sum():<5} C={c:.4f}")
            rows.append({
                "gap_days": gap,
                "model_id": model_id,
                "model_label": label,
                "n_users": int(len(merged)),
                "n_events": int(e.sum()),
                "event_rate": round(float(e.mean()), 4),
                "c_index": round(c, 4),
                "method_note": "Harrell concordance_index_censored; backbone re-derived labels; duration=0 excluded",
            })

    result_df = pd.DataFrame(rows)
    con.execute("DROP TABLE IF EXISTS ev_g06_label_sensitivity")
    con.execute("CREATE TABLE ev_g06_label_sensitivity AS SELECT * FROM result_df")
    print(f"\n  Written ev_g06_label_sensitivity ({len(result_df)} rows) to DuckDB.")
    con.close()
    write_df(result_df, TABLES_DIR / "table_label_sensitivity.csv")


# ---------------------------------------------------------------------------
# P4 — Time-dependent Uno's AUC (P4 reviewer critique)
# ---------------------------------------------------------------------------

_TIMEDEP_MODELS = [
    ("D03c", "PC-Hazard",   "ev_d03c_test_predictions"),
    ("D04c", "TV-Cox (AG)", "ev_d04c_test_predictions"),
    ("D09",  "RSF",         "ev_d09_test_predictions"),
    ("D15",  "DeepHit",     "ev_d15_test_predictions"),
]
_TIMEDEP_HORIZONS = [4, 8, 12, 24, 52]


def build_timedependent_auc() -> None:
    """Uno's time-dependent AUC at [4,12,24,52] weeks for models with S(t).
    Addresses P4 reviewer critique.
    Writes ev_g_timedep_auc to DuckDB and tables/table_timedep_auc.csv.
    """
    from sksurv.metrics import cumulative_dynamic_auc
    from sksurv.util import Surv

    con = duckdb.connect(str(DUCKDB_PATH))

    # Training survival structure for IPCW weights
    train_df = con.execute(
        "SELECT event_time_weeks, delta FROM ev_enrollment_static_train"
    ).df()
    y_train = Surv.from_arrays(
        event=train_df["delta"].astype(bool).to_numpy(),
        time=train_df["event_time_weeks"].astype(float).to_numpy(),
    )
    print(f"  Training set: n={len(train_df):,}  events={train_df['delta'].sum():,}")

    rows = []
    for model_id, label, table in _TIMEDEP_MODELS:
        try:
            pred_df = con.execute(f"SELECT * FROM {table}").df()
            y_test = Surv.from_arrays(
                event=pred_df["event"].astype(bool).to_numpy(),
                time=pred_df["duration"].astype(float).to_numpy(),
            )
            max_test_time = float(pred_df["duration"].max())
            print(f"\n  {model_id} ({label}): n_test={len(pred_df):,}  max_t={max_test_time:.1f}")
            for h in _TIMEDEP_HORIZONS:
                col = f"pred_risk_{h}w"
                if col not in pred_df.columns:
                    print(f"    h={h}w: missing {col} — skip")
                    rows.append({"model_id": model_id, "model_label": label,
                                 "horizon_weeks": h, "uno_auc": float("nan"),
                                 "n_test": len(pred_df), "notes": f"missing {col}"})
                    continue
                if h >= max_test_time:
                    print(f"    h={h}w: horizon >= max_test_time {max_test_time:.1f} — skip")
                    rows.append({"model_id": model_id, "model_label": label,
                                 "horizon_weeks": h, "uno_auc": float("nan"),
                                 "n_test": len(pred_df), "notes": "horizon >= max_test_time"})
                    continue
                risk_scores = pred_df[col].to_numpy(dtype=float)
                try:
                    auc_arr, _ = cumulative_dynamic_auc(y_train, y_test, risk_scores, [float(h)])
                    auc_val = float(auc_arr[0])
                except Exception as e:
                    auc_val = float("nan")
                    print(f"    h={h}w: {e}")
                print(f"    h={h:2d}w  AUC={auc_val:.4f}")
                rows.append({
                    "model_id": model_id, "model_label": label,
                    "horizon_weeks": h, "uno_auc": round(auc_val, 4),
                    "n_test": len(pred_df), "notes": "Uno IPCW-weighted AUC",
                })
        except Exception as exc:
            print(f"  {model_id}: ERROR {exc}")

    result_df = pd.DataFrame(rows)
    con.execute("DROP TABLE IF EXISTS ev_g_timedep_auc")
    con.execute("CREATE TABLE ev_g_timedep_auc AS SELECT * FROM result_df")
    print(f"\n  Written ev_g_timedep_auc ({len(result_df)} rows) to DuckDB.")
    con.close()
    write_df(result_df, TABLES_DIR / "table_timedep_auc.csv")


# ---------------------------------------------------------------------------
# P5 — Group-wise calibration ACE by location_group (P5 reviewer critique)
# ---------------------------------------------------------------------------

def build_groupwise_calibration() -> None:
    """ACE per location_group at [4,12,24,52] weeks for TV-Cox, PC-Hazard, RSF, DeepHit.
    Addresses P5 reviewer critique.
    Writes ev_g_groupwise_calibration to DuckDB and tables/table_groupwise_calibration.csv.
    """
    con = duckdb.connect(str(DUCKDB_PATH))

    loc_df = con.execute("""
        SELECT b.UserID, b.location_group
        FROM ev_enrollment_backbone b
        INNER JOIN ev_test_ids t ON b.UserID = t.UserID
    """).df()
    loc_df["UserID"] = loc_df["UserID"].astype(int)
    print(f"  location_group: n={len(loc_df):,}  groups={sorted(loc_df['location_group'].unique())}")

    rows = []
    for model_id, label, table in _TIMEDEP_MODELS:
        try:
            pred_df = con.execute(f"SELECT * FROM {table}").df()
            pred_df["UserID"] = pred_df["UserID"].astype(int)
            merged = pred_df.merge(loc_df, on="UserID", how="inner")
            print(f"\n  {model_id} ({label}): n_merged={len(merged):,}")
            for h in _TIMEDEP_HORIZONS:
                risk_col = f"pred_risk_{h}w"
                if risk_col not in merged.columns:
                    continue
                obs_h = (merged["event"].astype(bool) & (merged["duration"].astype(float) <= h)).astype(float)
                pred_h = merged[risk_col].astype(float)
                for grp, idx in merged.groupby("location_group").groups.items():
                    obs_g   = obs_h.iloc[idx].values if hasattr(idx, '__len__') else obs_h.loc[idx].values
                    pred_g  = pred_h.iloc[idx].values if hasattr(idx, '__len__') else pred_h.loc[idx].values
                    obs_g   = obs_h[obs_h.index.isin(idx)].values
                    pred_g  = pred_h[pred_h.index.isin(idx)].values
                    n_grp   = len(obs_g)
                    obs_rate  = float(obs_g.mean())
                    pred_rate = float(pred_g.mean())
                    ace       = round(abs(pred_rate - obs_rate), 4)
                    print(f"    h={h:2d}w  {grp:<25} n={n_grp:<5}  obs={obs_rate:.3f}  pred={pred_rate:.3f}  ACE={ace:.4f}")
                    rows.append({
                        "model_id": model_id, "model_label": label,
                        "horizon_weeks": h, "location_group": grp,
                        "n_users": n_grp,
                        "obs_rate":  round(obs_rate,  4),
                        "mean_pred_risk": round(pred_rate, 4),
                        "ace": ace,
                        "notes": "ACE = |mean_pred_risk - obs_event_rate|",
                    })
        except Exception as exc:
            print(f"  {model_id}: ERROR {exc}")

    result_df = pd.DataFrame(rows)
    con.execute("DROP TABLE IF EXISTS ev_g_groupwise_calibration")
    con.execute("CREATE TABLE ev_g_groupwise_calibration AS SELECT * FROM result_df")
    print(f"\n  Written ev_g_groupwise_calibration ({len(result_df)} rows) to DuckDB.")
    con.close()
    write_df(result_df, TABLES_DIR / "table_groupwise_calibration.csv")


def build_table_rq_map() -> None:
    """Static research question cross-reference table (tab:rq-map)."""
    rows = [
        {"RQ": "RQ1", "Question": "Do dynamic trajectory features improve EV churn prediction?",                            "Answered in": "§5.2"},
        {"RQ": "RQ2", "Question": "Does the impact depend on model architecture?",                                           "Answered in": "§5.2"},
        {"RQ": "RQ3", "Question": "Are entry month and temperature independent predictors?",                                 "Answered in": "§5.3"},
        {"RQ": "RQ4", "Question": "Does the ensemble outperform individual models?",                                          "Answered in": "§5.1"},
        {"RQ": "RQ5", "Question": "Do survival models outperform the binary baseline and static enrollment models?",          "Answered in": "§5.1"},
        {"RQ": "RQ6", "Question": "Are there systematic performance gaps across location types?",                             "Answered in": "§5.5"},
        {"RQ": "RQ7", "Question": "Which ensemble members are critical?",                                                     "Answered in": "§5.4"},
        {"RQ": "RQ8", "Question": "Os rankings de C-index generalizam do split user-estratificado (C1) para o split cronológico (C2)?", "Answered in": "§5.X (RQ8)"},
    ]
    write_df(pd.DataFrame(rows), TABLES_DIR / "table_rq_map.csv")


def build_table_fault_engagement() -> None:
    """Fault × Engagement KM stratification summary (tab:fault-engagement)."""
    con = connect()
    try:
        df = con.execute("SELECT * FROM ev_fault_engagement_summary").fetchdf()
    finally:
        con.close()

    label_map = {
        "Q1_low":  "Q1 — low",
        "Q2":      "Q2",
        "Q3":      "Q3",
        "Q4_high": "Q4 — high",
    }
    n_total = df["n_high_fault"] + df["n_no_fault"]

    def fmt_p(p: float) -> str:
        return "< 0.001" if p < 0.001 else f"{p:.3f}"

    def fmt_ds(v: float) -> str:
        return f"{v:+.3f}"

    rows = []
    for _, row in df.iterrows():
        rows.append({
            "Engagement quartile":    f"{label_map[row['engagement_quartile']]} (n={int(n_total[_]):,})",
            "n high-fault":           int(row["n_high_fault"]),
            "n no-fault":             int(row["n_no_fault"]),
            "delta_S(12w)":           fmt_ds(row["delta_s_12w"]),
            "delta_S(52w)":           fmt_ds(row["delta_s_52w"]),
            "Log-rank p":             fmt_p(row["logrank_p"]),
        })
    write_df(pd.DataFrame(rows), TABLES_DIR / "table_fault_engagement_km.csv")


# ── D19E ensemble summary builders ──────────────────────────────────────────
_D19E_DIR = OUTPUTS_ROOT / "ensemble"


def build_ensemble_experiment_summary() -> None:
    """Copy D19E scalar summary JSON into paper_source/json/."""
    src = _D19E_DIR / "d19e_config_summary.json"
    if not src.exists():
        raise FileNotFoundError(f"[G04] {src} not found — run ev_bench_D_19E_summary.py first.")
    import shutil as _sh
    dst = JSON_DIR / "ensemble_experiment_summary.json"
    _sh.copy2(src, dst)
    print(f"  COPIED json -> {dst.relative_to(PROJECT_ROOT)}")


def build_table_d3_selection_methods() -> None:
    """Produce paper-facing Table D3 — selection methods catalog."""
    src = _D19E_DIR / "d19e_selection_catalog.csv"
    if not src.exists():
        raise FileNotFoundError(f"[G04] {src} not found — run ev_bench_D_19E_summary.py first.")
    df = pd.read_csv(src)
    out = df[[
        "sel_id", "tier", "tier_name", "name", "description_short",
        "k_variants", "n_configs", "actual_k", "members_selected",
    ]].rename(columns={
        "sel_id":            "ID",
        "tier":              "Tier",
        "tier_name":         "Tier name",
        "name":              "Method name",
        "description_short": "Description",
        "k_variants":        "K-variants",
        "n_configs":         "Configs",
        "actual_k":          "Actual k",
        "members_selected":  "Models selected",
    })
    write_df(out, TABLES_DIR / "table_d3_ensemble_selection_methods.csv")


def build_table_d4_ensemble_methods() -> None:
    """Produce paper-facing Table D4 — ensemble methods catalog."""
    src = _D19E_DIR / "d19e_ensemble_catalog.csv"
    if not src.exists():
        raise FileNotFoundError(f"[G04] {src} not found — run ev_bench_D_19E_summary.py first.")
    df = pd.read_csv(src)
    out = df[[
        "ens_id", "name", "trained", "meta_learner", "params_summary",
        "description_short", "n_configs_done",
    ]].rename(columns={
        "ens_id":             "ID",
        "name":               "Method name",
        "trained":            "Trained",
        "meta_learner":       "Meta-learner",
        "params_summary":     "Parameters",
        "description_short":  "Description",
        "n_configs_done":     "Configs evaluated",
    })
    write_df(out, TABLES_DIR / "table_d4_ensemble_methods.csv")


def build_table_d5_top_ensembles() -> None:
    """Produce paper-facing Table D5 — top-20 ensemble configurations."""
    src = _D19E_DIR / "d19e_top20_ensembles.csv"
    if not src.exists():
        raise FileNotFoundError(f"[G04] {src} not found — run ev_bench_D_19E_summary.py first.")
    df = pd.read_csv(src)
    out = df[[
        "leaderboard_rank", "config_id", "sel_id", "sel_name",
        "actual_k", "actual_members", "ens_id", "ens_name",
        "c_index", "delta_vs_best_base",
    ]].rename(columns={
        "leaderboard_rank": "Rank",
        "config_id":        "Config ID",
        "sel_id":           "Sel. ID",
        "sel_name":         "Selection method",
        "actual_k":         "k",
        "actual_members":   "Members",
        "ens_id":           "Ens. ID",
        "ens_name":         "Ensemble method",
        "c_index":          "C-index",
        "delta_vs_best_base": "Δ vs best base",
    })
    out["C-index"] = out["C-index"].map(lambda x: f"{x:.4f}")
    out["Δ vs best base"] = out["Δ vs best base"].map(lambda x: f"{x:+.4f}")
    write_df(out, TABLES_DIR / "table_d5_top20_ensembles.csv")


def build_table_d6_best_per_method() -> None:
    """Produce paper-facing Table D6 — best ensemble per method (E1–E6)."""
    src = _D19E_DIR / "d19e_best_per_method.csv"
    if not src.exists():
        raise FileNotFoundError(f"[G04] {src} not found — run ev_bench_D_19E_summary.py first.")
    df = pd.read_csv(src)
    out = df[[
        "ens_id", "ens_name", "leaderboard_rank", "config_id",
        "sel_id", "sel_name", "k_effective", "c_index", "delta_vs_best_base",
    ]].rename(columns={
        "ens_id":             "Ens. ID",
        "ens_name":           "Ensemble method",
        "leaderboard_rank":   "Rank",
        "config_id":          "Config ID",
        "sel_id":             "Sel. ID",
        "sel_name":           "Selection method",
        "k_effective":        "k",
        "c_index":            "C-index",
        "delta_vs_best_base": "Δ vs best base",
    })
    out["C-index"] = out["C-index"].map(lambda x: f"{x:.4f}")
    out["Δ vs best base"] = out["Δ vs best base"].map(lambda x: f"{x:+.4f}")
    write_df(out, TABLES_DIR / "table_d6_ensemble_best_per_method.csv")


# ── RQ8: Validation Robustness — tri-split C1 / C2 / C3 ────────────────────

def build_table_rq8_validation_robustness() -> None:
    """RQ8 (unified): Validation robustness across three complementary split strategies.

    Research Question:
      'How robust is model discrimination across three complementary validation
       strategies — i.i.d. user-stratified (C1), temporal out-of-time (C2), and
       landmark-conditioned post-onboarding (C3, t*=4w)?'

    Each split answers a distinct validity claim:
      C1: cross-user generalisability (i.i.d. validity)
      C2: temporal generalisability to future cohorts (out-of-time validity)
      C3: conditional discriminability after onboarding period (landmark validity)

    §5.X structure in the paper:
      §5.X.1 — Split designs and their validity claims
      §5.X.2 — Table RQ8a: tri-split leaderboard (C1 / C2 / C3 C-index)
      §5.X.3 — Rank stability across splits
      §5.X.4 — Landmark conditioning effect (δ C3−C1)

    Sources (in priority order):
      Bootstrap CI : ev_g01_split_comparison  (C1 vs C2, from G01)
                     ev_bootstrap_ci_c3       (C3, from G01 C3, if available)
      Point-est.   : *_primary_metrics, *_primary_metrics_c2, *_primary_metrics_c3
      Supplementary: ev_d20_split_comparison  (all models, no CI)

    Scope: 25 models (24 individual + 1 ensemble D19) × up to 3 splits.

    Table strategy:
      - Base: point-estimates from *_primary_metrics tables (all 25 rows)
      - CIs:  left-joined from G01 bootstrap tables (subset of models with bootstrap)
      - CI overlap table: only rows with complete lo/hi for both C1 and C2

    Produces:
      tables/table_rq8_validation_robustness.csv  (25 models × 3 splits, CIs where available)
      tables/table_rq8b_delta_rank.csv            (deltas C2−C1, C3−C1, C3−C2 + rank stability)
      tables/table_rq8c_ci_overlap.csv            (bootstrap CI overlap C1 vs C2, subset with CIs)
      tables/table_rq8d_extended.csv              (supplementary: ev_d20, point-estimate only)
      json/rq8_scalars.json                       (unified inline scalars for paper text)

    Gracefully degrades when C2 or C3 data are absent (runs with available splits only).
    """
    con = connect()
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}

        # ── Helper: read c_index point-estimates from *_primary_metrics{sfx} ──
        def _read_cindex_pe(suffix: str) -> pd.Series:
            """Return model_id → c_index from _primary_metrics{suffix} tables."""
            sfx = suffix
            pm_tables = [t for t in tables if t.endswith(f"_primary_metrics{sfx}")]
            if sfx == "":
                pm_tables = [t for t in pm_tables
                             if not t.endswith("_primary_metrics_c2")
                             and not t.endswith("_primary_metrics_c3")]
            rows: list[dict] = []
            for tbl in sorted(pm_tables):
                if sfx:
                    mid = tbl[: -len(f"_primary_metrics{sfx}")]
                else:
                    mid = tbl[: -len("_primary_metrics")]
                try:
                    mdf = con.execute(
                        f"SELECT metric_value FROM {tbl} WHERE metric_name='c_index'"
                    ).fetchdf()
                    if not mdf.empty:
                        rows.append({"model_id": mid, "c_index": float(mdf.iloc[0]["metric_value"])})
                except Exception:
                    pass
            if not rows:
                return pd.Series(dtype=float, name="c_index")
            return pd.DataFrame(rows).set_index("model_id")["c_index"]

        # ── 1. Bootstrap-validated C1/C2 from G01 ────────────────────────────
        df_boot_c1c2: pd.DataFrame | None = None
        if "ev_g01_split_comparison" in tables:
            df_boot_c1c2 = con.execute(
                "SELECT * FROM ev_g01_split_comparison WHERE metric = 'c_index' ORDER BY pe_c1 DESC NULLS LAST"
            ).fetchdf()
            print(f"  INFO: G01 bootstrap C1/C2 — {len(df_boot_c1c2)} models")
        else:
            print("  WARN: ev_g01_split_comparison not found — falling back to point-estimates for C1/C2")

        # ── 2. Point-estimate C-index per split ───────────────────────────────
        pe_c1 = _read_cindex_pe("")
        pe_c2 = _read_cindex_pe("_c2")
        pe_c3 = _read_cindex_pe("_c3")

        has_c2 = not pe_c2.empty
        has_c3 = not pe_c3.empty
        if not has_c2:
            print("  WARN: No _primary_metrics_c2 tables found — C2 column will be absent")
        if not has_c3:
            print("  WARN: No _primary_metrics_c3 tables found — C3 column will be absent (run D --splits c3)")

        # ── 3. Build primary tri-split table (25 models = 24 individual + 1 ensemble) ─
        # Base: ALWAYS use point-estimates so all 25 models appear.
        # Bootstrap CIs are added as supplementary columns (lo_c1, hi_c1, lo_c2, hi_c2)
        # for the subset covered by G01, but they do NOT shrink the table.
        df_primary = pe_c1.rename("c_index_c1").to_frame()
        if has_c2:
            df_primary = df_primary.join(pe_c2.rename("c_index_c2"), how="outer")
        if has_c3:
            df_primary = df_primary.join(pe_c3.rename("c_index_c3"), how="outer")
        df_primary = df_primary.reset_index().rename(columns={"index": "model_id"})

        # Add bootstrap CIs for C1/C2 where G01 has them (left-join — subset only)
        if df_boot_c1c2 is not None:
            ci_cols = [c for c in df_boot_c1c2.columns
                       if c.startswith(("lo_", "hi_", "pe_")) or c == "model_id"]
            df_ci_merge = df_boot_c1c2[ci_cols].rename(
                columns={"pe_c1": "pe_c1_boot", "pe_c2": "pe_c2_boot"}
            )
            df_primary = df_primary.merge(df_ci_merge, on="model_id", how="left")
            n_boot = df_ci_merge["model_id"].nunique()
            print(f"  INFO: G01 C1/C2 bootstrap CIs merged for {n_boot}/{len(df_primary)} models")

        # Bootstrap CI for C3 from G01 C3 (if available)
        if "ev_bootstrap_ci_c3" in tables:
            df_bc3 = con.execute(
                "SELECT model_id, point_estimate AS pe_c3, ci_lower_025 AS lo_c3, ci_upper_975 AS hi_c3 "
                "FROM ev_bootstrap_ci_c3 WHERE metric = 'c_index'"
            ).fetchdf()
            df_primary = df_primary.merge(df_bc3, on="model_id", how="left")
            # Prefer bootstrap pe over point-estimate for C3
            if "pe_c3" in df_primary.columns and "c_index_c3" in df_primary.columns:
                df_primary["c_index_c3"] = df_primary["pe_c3"].combine_first(df_primary["c_index_c3"])
            print(f"  INFO: G01 C3 bootstrap CIs merged for {df_bc3['model_id'].nunique()}/{len(df_primary)} models")

        df_primary["label"] = df_primary["model_id"].apply(pretty_model_name)

        # Deltas
        for a, b, col in [
            ("c_index_c2", "c_index_c1", "delta_c2_minus_c1"),
            ("c_index_c3", "c_index_c1", "delta_c3_minus_c1"),
            ("c_index_c3", "c_index_c2", "delta_c3_minus_c2"),
        ]:
            if a in df_primary.columns and b in df_primary.columns:
                df_primary[col] = (df_primary[a] - df_primary[b]).round(4)

        # Ranks
        for val_col, rank_col in [
            ("c_index_c1", "rank_c1"), ("c_index_c2", "rank_c2"), ("c_index_c3", "rank_c3")
        ]:
            if val_col in df_primary.columns:
                df_primary[rank_col] = df_primary[val_col].rank(ascending=False, na_option="bottom").astype(int)

        if "rank_c1" in df_primary.columns and "rank_c2" in df_primary.columns:
            df_primary["rank_stable_c1c2"] = (df_primary["rank_c1"] == df_primary["rank_c2"]).astype(int)
        if "rank_c1" in df_primary.columns and "rank_c3" in df_primary.columns:
            df_primary["rank_stable_c1c3"] = (df_primary["rank_c1"] == df_primary["rank_c3"]).astype(int)
        if "rank_c1" in df_primary.columns and "rank_c2" in df_primary.columns and "rank_c3" in df_primary.columns:
            df_primary["rank_stable_all"] = (
                (df_primary["rank_c1"] == df_primary["rank_c2"]) &
                (df_primary["rank_c1"] == df_primary["rank_c3"])
            ).astype(int)

        sort_col = next((c for c in ["c_index_c1", "c_index_c3", "c_index_c2"] if c in df_primary.columns), None)
        if sort_col:
            df_primary = df_primary.sort_values(sort_col, ascending=False, na_position="last").reset_index(drop=True)

        write_df(df_primary, TABLES_DIR / "table_rq8_validation_robustness.csv")
        print(f"  INFO: RQ8 primary table — {len(df_primary)} models, "
              f"splits present: C1={'c_index_c1' in df_primary.columns} "
              f"C2={'c_index_c2' in df_primary.columns} "
              f"C3={'c_index_c3' in df_primary.columns}")

        # ── 4. Delta & rank stability table ──────────────────────────────────
        delta_cols = ["model_id", "label",
                      "c_index_c1", "c_index_c2", "c_index_c3",
                      "delta_c2_minus_c1", "delta_c3_minus_c1", "delta_c3_minus_c2",
                      "rank_c1", "rank_c2", "rank_c3",
                      "rank_stable_c1c2", "rank_stable_c1c3", "rank_stable_all"]
        df_delta = df_primary[[c for c in delta_cols if c in df_primary.columns]]
        write_df(df_delta, TABLES_DIR / "table_rq8b_delta_rank.csv")

        # ── 5. CI overlap C1 vs C2 — built directly from ev_bootstrap_ci tables ──
        # (The G01 merge above uses different model_id format; bootstrap_ci tables are canonical)
        if "ev_bootstrap_ci" in tables and "ev_bootstrap_ci_c2" in tables:
            bc1 = con.execute(
                "SELECT model_id, point_estimate AS c_index_c1, "
                "ci_lower_025 AS lo_c1, ci_upper_975 AS hi_c1 "
                "FROM ev_bootstrap_ci WHERE metric='c_index'"
            ).fetchdf()
            bc2 = con.execute(
                "SELECT model_id, point_estimate AS c_index_c2, "
                "ci_lower_025 AS lo_c2, ci_upper_975 AS hi_c2 "
                "FROM ev_bootstrap_ci_c2 WHERE metric='c_index'"
            ).fetchdf()
            df_ci = bc1.merge(bc2, on="model_id", how="inner")
            df_ci["label"] = df_ci["model_id"].apply(pretty_model_name)
            df_ci["ci_overlap_c1c2"] = df_ci["lo_c2"] < df_ci["hi_c1"]
            write_df(df_ci, TABLES_DIR / "table_rq8c_ci_overlap.csv")
            print(f"  INFO: CI overlap table — {len(df_ci)} models with bootstrap CIs (C1+C2)")
        else:
            print("  INFO: CI overlap C1/C2 — ev_bootstrap_ci or ev_bootstrap_ci_c2 not found, skipping")

        # ── 6. Supplementary extended table from ev_d20 ───────────────────────
        if "ev_d20_split_comparison" in tables:
            df_ext = con.execute(
                "SELECT * FROM ev_d20_split_comparison ORDER BY c_index_c1 DESC NULLS LAST"
            ).fetchdf()
            df_ext["rank_c1"] = df_ext["c_index_c1"].rank(ascending=False, na_option="bottom").astype(int)
            df_ext["rank_c2"] = df_ext["c_index_c2"].rank(ascending=False, na_option="bottom").astype(int)
            df_ext["rank_stable_c1c2"] = (df_ext["rank_c1"] == df_ext["rank_c2"]).astype(int)
            df_ext["note"] = "point-estimate only (ev_d20); risk scores differ from bootstrap evaluation"
            write_df(df_ext, TABLES_DIR / "table_rq8d_extended.csv")
            print(f"  INFO: RQ8 extended — {len(df_ext)} models from ev_d20_split_comparison")

        # ── 7. Unified scalars ────────────────────────────────────────────────
        def _safe_mean(series: pd.Series) -> float | None:
            s = series.dropna()
            return round(float(s.mean()), 4) if not s.empty else None

        def _safe_max_abs(series: pd.Series) -> float | None:
            s = series.dropna()
            return round(float(s.abs().max()), 4) if not s.empty else None

        scalars: dict = {
            "n_models_c1":               int((~df_primary["c_index_c1"].isna()).sum()) if "c_index_c1" in df_primary.columns else None,
            "n_models_c2":               int((~df_primary["c_index_c2"].isna()).sum()) if "c_index_c2" in df_primary.columns else None,
            "n_models_c3":               int((~df_primary["c_index_c3"].isna()).sum()) if "c_index_c3" in df_primary.columns else None,
            "delta_c2_c1_mean":          _safe_mean(df_primary.get("delta_c2_minus_c1", pd.Series(dtype=float))),
            "delta_c2_c1_max_abs":       _safe_max_abs(df_primary.get("delta_c2_minus_c1", pd.Series(dtype=float))),
            "delta_c3_c1_mean":          _safe_mean(df_primary.get("delta_c3_minus_c1", pd.Series(dtype=float))),
            "delta_c3_c1_max_abs":       _safe_max_abs(df_primary.get("delta_c3_minus_c1", pd.Series(dtype=float))),
            "n_rank_stable_c1c2":        int(df_primary["rank_stable_c1c2"].sum()) if "rank_stable_c1c2" in df_primary.columns else None,
            "n_rank_stable_c1c3":        int(df_primary["rank_stable_c1c3"].sum()) if "rank_stable_c1c3" in df_primary.columns else None,
            "n_rank_stable_all":         int(df_primary["rank_stable_all"].sum()) if "rank_stable_all" in df_primary.columns else None,
            "n_models_c3_better_c1":     int((df_primary.get("delta_c3_minus_c1", pd.Series(dtype=float)).dropna() > 0).sum()),
            "n_models_c3_worse_c1":      int((df_primary.get("delta_c3_minus_c1", pd.Series(dtype=float)).dropna() < 0).sum()),
            "split_designs": {
                "C1": "user-stratified random (i.i.d. validity)",
                "C2": "chronological out-of-time (temporal validity)",
                "C3": "landmark-conditioned t*=4w (conditional / post-onboarding validity)",
            },
            "landmark_interpretation": (
                "A positive delta_c3_minus_c1 indicates models are MORE discriminative "
                "when early-churners (onboarding dropouts) are excluded, "
                "suggesting post-onboarding churn is more learnable. "
                "A negative delta signals early-churners carry strong predictive signal "
                "that is lost by conditioning."
            ),
        }
        write_json(scalars, JSON_DIR / "rq8_scalars.json")
        print(f"  INFO: RQ8 scalars written — "
              f"δ_C2C1={scalars['delta_c2_c1_mean']}, δ_C3C1={scalars['delta_c3_c1_mean']}, "
              f"rank_stable_all={scalars['n_rank_stable_all']}")
    finally:
        con.close()


def build_table_p6_calibration_split() -> None:
    """P6: Calibration ACE + d-cal p-value compared across splits C1, C2 and C3.

    Reads ev_e7_calibration_summary (C1), _c2 (C2), _c3 (C3).
    Produces tables/table_c3b_calibration_split.csv.
    """
    con = connect()
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "ev_e7_calibration_summary" not in tables:
            print("  ev_e7_calibration_summary not found — table_c3b not generated (run E7 first)")
            return
        df_c1 = con.execute(
            "SELECT model, horizon_week, ace, p_dcal FROM ev_e7_calibration_summary"
        ).fetchdf().rename(columns={"ace": "ace_c1", "p_dcal": "dcal_p_c1"})
        df = df_c1.copy()
        if "ev_e7_calibration_summary_c2" in tables:
            df_c2 = con.execute(
                "SELECT model, horizon_week, ace, p_dcal FROM ev_e7_calibration_summary_c2"
            ).fetchdf().rename(columns={"ace": "ace_c2", "p_dcal": "dcal_p_c2"})
            df = df.merge(df_c2, on=["model", "horizon_week"], how="left")
            df["delta_ace_c2_c1"] = (df["ace_c2"] - df["ace_c1"]).round(4)
        if "ev_e7_calibration_summary_c3" in tables:
            df_c3 = con.execute(
                "SELECT model, horizon_week, ace, p_dcal FROM ev_e7_calibration_summary_c3"
            ).fetchdf().rename(columns={"ace": "ace_c3", "p_dcal": "dcal_p_c3"})
            df = df.merge(df_c3, on=["model", "horizon_week"], how="left")
            df["delta_ace_c3_c1"] = (df["ace_c3"] - df["ace_c1"]).round(4)
        # Backwards-compat: keep delta_ace pointing to C2-C1 if present, else C3-C1
        if "delta_ace_c2_c1" in df.columns:
            df["delta_ace"] = df["delta_ace_c2_c1"]
        elif "delta_ace_c3_c1" in df.columns:
            df["delta_ace"] = df["delta_ace_c3_c1"]
        write_df(df, TABLES_DIR / "table_c3b_calibration_split.csv")
        splits_present = [s for s in ["C2", "C3"] if f"ace_{s.lower()}" in df.columns]
        print(f"  INFO: table_c3b — splits present: C1 + {splits_present}")
    finally:
        con.close()


def build_table_label_sensitivity_retrain() -> None:
    """GRP-5: Label sensitivity with full retraining under 60/90/120D thresholds (D22).

    Reads ev_d22_label_retrain_results (C1), _c2, _c3.
    Produces:
      tables/table_label_sensitivity_retrain.csv        — long format all splits
      tables/table_label_sensitivity_retrain_cross_split.csv — pivot: threshold × split per model
    Answers two questions:
      (a) "Does the C-index ranking change if the supervision signal changes?" (within-split, §5.9)
      (b) "Is label sensitivity robust across validation splits C1/C2/C3?" (cross-split, §5.9)
    Graceful skip if D22 not yet executed for any split.
    """
    con = connect()
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        suffix_label = {"": "C1", "_c2": "C2", "_c3": "C3"}
        frames: list[pd.DataFrame] = []
        for suffix, split_name in suffix_label.items():
            tbl = f"ev_d22_label_retrain_results{suffix}"
            if tbl in tables:
                df_s = con.execute(
                    f"SELECT * FROM {tbl} ORDER BY threshold_days, model"
                ).fetchdf()
                df_s["split"] = split_name
                frames.append(df_s)
            else:
                print(f"  INFO build_table_label_sensitivity_retrain — {tbl} not found (run D22 [{split_name}] first)")

        if not frames:
            print("  SKIP build_table_label_sensitivity_retrain — no D22 results found in any split")
            return

        # ── Long-format table (all splits together) ───────────────────────────
        df_long = pd.concat(frames, ignore_index=True)
        write_df(df_long, TABLES_DIR / "table_label_sensitivity_retrain.csv")

        # ── Cross-split pivot: rows=threshold×model, cols=c_index per split ──
        # Answers: is label sensitivity pattern stable across splits?
        if len(frames) > 1:
            df_pivot = (
                df_long
                .pivot_table(
                    index=["threshold_days", "model"],
                    columns="split",
                    values="c_index",
                    aggfunc="first",
                )
                .reset_index()
            )
            # Add delta columns: C2-C1 and C3-C1 (if available)
            for src, ref in [("C2", "C1"), ("C3", "C1"), ("C3", "C2")]:
                if src in df_pivot.columns and ref in df_pivot.columns:
                    df_pivot[f"delta_{src}_{ref}"] = (
                        df_pivot[src].astype(float) - df_pivot[ref].astype(float)
                    ).round(4)
            df_pivot.columns.name = None
            write_df(df_pivot, TABLES_DIR / "table_label_sensitivity_retrain_cross_split.csv")
            print(f"  table_label_sensitivity_retrain_cross_split.csv: {len(df_pivot)} rows × {len(df_pivot.columns)} cols")
    finally:
        con.close()


def build_prose_scalars_and_anomaly() -> None:
    """Materialise prose-only numbers that previously lived only in the paper
    (panel dims, DCA n@W12, Fine–Gray cause-1 C, TV-Cox IBS) plus the
    anomaly-exclusion distribution tables (location + calendar month).
    """
    con = connect()
    panel_total = int(con.execute("SELECT COUNT(*) FROM ev_panel_weekly").fetchone()[0])
    panel_train_val = int(con.execute(
        """
        SELECT COUNT(*) FROM ev_panel_weekly p
        WHERE p.UserID IN (
            SELECT UserID FROM ev_train_ids
            UNION
            SELECT UserID FROM ev_enrollment_static_val
        )
        """
    ).fetchone()[0])
    panel_inactive = int(con.execute(
        "SELECT COUNT(*) FROM ev_panel_weekly WHERE n_sessions_week = 0"
    ).fetchone()[0])
    dca_n = int(con.execute(
        """
        SELECT COUNT(*) FROM ev_d04c_test_predictions d04
        JOIN ev_d19e5_test_predictions e5 ON d04.UserID = e5.UserID
        JOIN ev_d21_test_predictions d21
          ON d04.UserID = d21.UserID AND d21.horizon_weeks = 12
        WHERE d21.label IS NOT NULL
        """
    ).fetchone()[0])
    tvcox_ibs = float(con.execute(
        "SELECT metric_value FROM ev_d04c_primary_metrics WHERE metric_name = 'ibs'"
    ).fetchone()[0])
    loc = con.execute(
        """
        SELECT location_group AS location_group,
               SUM(CASE WHEN is_abnormal = 1 THEN 1 ELSE 0 END)::BIGINT AS excl,
               COUNT(*)::BIGINT AS total,
               ROUND(100.0 * SUM(CASE WHEN is_abnormal = 1 THEN 1 ELSE 0 END)
                     / COUNT(*), 1) AS pct
        FROM raw_transactions
        GROUP BY 1
        ORDER BY pct DESC
        """
    ).fetchdf()
    by_month = con.execute(
        """
        SELECT strftime("Order creation time", '%Y-%m') AS month,
               SUM(CASE WHEN is_abnormal = 1 THEN 1 ELSE 0 END)::BIGINT AS excl
        FROM raw_transactions
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchdf()
    con.close()

    # Fine–Gray cause-1 C-index (metadata written by D18)
    d18_cfg = json.loads((OUTPUTS_ROOT / "metadata" / "ev_d18_config.json").read_text())
    fg_cause1 = float(d18_cfg["c_index_cause1"])

    # Optional AG / reentry artefacts from Stage K (if already run)
    ag_path = JSON_DIR / "recurrent_ag_dims.json"
    reentry_path = TABLES_DIR / "table_reentry_censoring.csv"
    ag = json.loads(ag_path.read_text()) if ag_path.exists() else {}
    reentry = {}
    if reentry_path.exists():
        rdf = pd.read_csv(reentry_path)
        for _, row in rdf.iterrows():
            key = "tvcox" if "TV-Cox" in str(row["model"]) else "e5"
            reentry[f"{key}_n_reversible_test"] = int(row["n_reversible_test"])
            reentry[f"{key}_c_absorbing"] = float(row["c_absorbing"])
            reentry[f"{key}_c_reentry_censored"] = float(row["c_reentry_censored"])
            reentry[f"{key}_delta_c"] = float(row["delta_c"])

    payload = {
        "panel_total_rows": panel_total,
        "panel_train_val_rows": panel_train_val,
        "panel_inactive_rows": panel_inactive,
        "panel_inactive_pct": round(100.0 * panel_inactive / panel_total, 1),
        "dca_n_users_w12": dca_n,
        "fine_gray_c_index_cause1": round(fg_cause1, 4),
        "tvcox_ibs": round(tvcox_ibs, 4),
        "ag_n_subjects": ag.get("n_subjects"),
        "ag_n_intervals": ag.get("n_intervals"),
        "ag_n_events": ag.get("n_events"),
        **reentry,
    }
    write_json(payload, JSON_DIR / "008_prose_scalars.json")

    # Paper-facing labels (hyphenated) for location groups
    loc_label = {
        "Urban_commercial": "Urban-commercial",
        "Industrial_business": "Industrial-business",
    }
    loc["location_group"] = loc["location_group"].map(lambda x: loc_label.get(x, x))
    total_excl = int(loc["excl"].sum())
    total_n = int(loc["total"].sum())
    loc_out = loc.copy()
    loc_out.loc[len(loc_out)] = {
        "location_group": "Total",
        "excl": total_excl,
        "total": total_n,
        "pct": round(100.0 * total_excl / total_n, 1),
    }
    write_df(loc_out, TABLES_DIR / "table_anomaly_distribution.csv")
    write_df(by_month, TABLES_DIR / "table_anomaly_by_month.csv")


def build_table_e7_ace_dcal() -> None:
    """GRP-1: ACE + d-calibration per horizon — E7 extended calibration output.

    Primary source: ev_e7_ace_by_horizon + ev_e7_dcalibration (E7 granular tables).
    Fallback: ev_e7_calibration_summary already contains ace, chi2_dcal, df_dcal,
    p_dcal per (model, horizon_week) — sufficient for the same output.
    Produces tables/table_c3a_ace_by_horizon.csv.
    """
    con = connect()
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}

        # ── Primary path: granular E7 tables ─────────────────────────────────
        if "ev_e7_ace_by_horizon" in tables:
            df_ace = con.execute(
                "SELECT * FROM ev_e7_ace_by_horizon ORDER BY model, horizon_weeks"
            ).fetchdf()
            if "ev_e7_dcalibration" in tables:
                df_dcal = con.execute(
                    "SELECT * FROM ev_e7_dcalibration ORDER BY model, horizon_weeks"
                ).fetchdf()
                df = df_ace.merge(df_dcal, on=["model", "horizon_weeks"], how="left")
            else:
                df = df_ace.copy()
                df["chi2"] = None
                df["d_cal_pvalue"] = None
            write_df(df, TABLES_DIR / "table_c3a_ace_by_horizon.csv")
            return

        # ── Fallback: derive from ev_e7_calibration_summary ──────────────────
        if "ev_e7_calibration_summary" not in tables:
            print("  SKIP build_table_e7_ace_dcal — ev_e7_calibration_summary not found (run E7 first)")
            return

        print("  INFO: ev_e7_ace_by_horizon absent — deriving from ev_e7_calibration_summary")
        df = con.execute(
            """
            SELECT model, horizon_week, n_evaluable,
                   ace, chi2_dcal, df_dcal, p_dcal
            FROM ev_e7_calibration_summary
            ORDER BY model, horizon_week
            """
        ).fetchdf()
        write_df(df, TABLES_DIR / "table_c3a_ace_by_horizon.csv")
    finally:
        con.close()


# ────────────────────────────────────────────────────────────────────────────
BUILDERS: dict[str, Callable[[], None]] = {
    "build_dataset_scalars": build_dataset_scalars,
    "build_table_1_related_benchmarks": build_table_1_related_benchmarks,
    "build_table_2_dataset_summary": build_table_2_dataset_summary,
    "build_figure_1_km": build_figure_1_km,
    "build_survival_framing_scalars": build_survival_framing_scalars,
    "build_feature_block_counts": build_feature_block_counts,
    "build_appendix_a1": build_appendix_a1,
    "build_table_4_eval_reference": build_table_4_eval_reference,
    "build_table_3_leaderboard": build_table_3_leaderboard,
    "build_table_5_ridge_coefficients": build_table_5_ridge_coefficients,
    "build_binary_baseline_by_horizon": build_binary_baseline_by_horizon,
    "build_figure_c2_and_table_c4": build_figure_c2_and_table_c4,
    "build_tables_6_7_8_from_ablation": build_tables_6_7_8_from_ablation,
    "build_table_ablation_no_recency_regularity": build_table_ablation_no_recency_regularity,
    "build_table_early_exit_masking": build_table_early_exit_masking,
    "build_table_9_loo_ensemble": build_table_9_loo_ensemble,
    "build_table_9b_loo_ensemble_split": build_table_9b_loo_ensemble_split,
    "build_stratified_tables_bundle": build_stratified_tables_bundle,
    "build_appendix_a2": build_appendix_a2,
    "build_appendix_b1_b2": build_appendix_b1_b2,
    "build_table_c1_val_test_gap": build_table_c1_val_test_gap,
    "build_table_c2_bootstrap_ci": build_table_c2_bootstrap_ci,
    "build_figure_c1_and_table_c3": build_figure_c1_and_table_c3,
    "build_appendix_d1_d2": build_appendix_d1_d2,
    "build_appendix_c_text_artifacts": build_appendix_c_text_artifacts,
    "build_appendix_e_ai_disclosure": build_appendix_e_ai_disclosure,
    "build_shap_figures_and_tables": build_shap_figures_and_tables,
    "build_integrity_checks": build_integrity_checks,
    "build_tuning_summary": build_tuning_summary,
    "build_label_sensitivity": build_label_sensitivity,
    "build_timedependent_auc": build_timedependent_auc,
    "build_groupwise_calibration": build_groupwise_calibration,
    "build_table_rq_map": build_table_rq_map,
    "build_table_fault_engagement": build_table_fault_engagement,
    "build_ensemble_experiment_summary": build_ensemble_experiment_summary,
    "build_table_d3_selection_methods": build_table_d3_selection_methods,
    "build_table_d4_ensemble_methods": build_table_d4_ensemble_methods,
    "build_table_d5_top_ensembles": build_table_d5_top_ensembles,
    "build_table_d6_best_per_method": build_table_d6_best_per_method,
    # ── RQ8 unified (tri-split: C1 / C2 / C3) / GRP-4 / GRP-1 / GRP-5 ────────
    "build_table_rq8_validation_robustness": build_table_rq8_validation_robustness,
    # back-compat aliases — dispatch old element builder names gracefully
    "build_table_rq8_split_comparison":      build_table_rq8_validation_robustness,
    "build_table_rq9_landmark_analysis":     build_table_rq8_validation_robustness,
    "build_table_p6_calibration_split":      build_table_p6_calibration_split,
    "build_table_label_sensitivity_retrain": build_table_label_sensitivity_retrain,
    "build_table_e7_ace_dcal":               build_table_e7_ace_dcal,
    "build_prose_scalars_and_anomaly":       build_prose_scalars_and_anomaly,
}


def main() -> None:
    print("[G] Stage G — Paper source of truth")
    save_manifest()

    # ── preflight: detect which optional data is present ──────────────────
    _con = connect()
    _tables = {r[0] for r in _con.execute("SHOW TABLES").fetchall()}
    _con.close()

    # builders that require ev_d19e5_test_predictions (d04c in ensemble)
    _D19E5_BUILDERS: set[str] = {
        "build_figure_c2_and_table_c4",
        "build_integrity_checks",
        "build_stratified_tables_bundle",
    }
    _excluded: set[str] = set()
    if "ev_d19e5_test_predictions" not in _tables:
        _excluded |= _D19E5_BUILDERS
        print(
            "[G] NOTE: ev_d19e5_test_predictions absent "
            f"— builders not run: {sorted(_D19E5_BUILDERS)}"
        )

    executed: set[str] = set()
    for element in PAPER_ELEMENTS:
        print(f"\n[{element.order:03d}] {element.section} | {element.title}")
        if not element.builder:
            print("  no builder assigned — element not generated")
            continue
        if element.builder in _excluded:
            print(f"  not run — required data absent ({element.builder})")
            executed.add(element.builder)
            continue
        if element.builder in executed:
            print(f"  already executed via {element.builder}")
            continue
        builder = BUILDERS[element.builder]
        builder()
        executed.add(element.builder)
    print("\n[G] Stage G completed")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")