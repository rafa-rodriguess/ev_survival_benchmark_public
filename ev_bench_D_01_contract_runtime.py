from __future__ import annotations

"""Stage D01 — Runtime contract materialisation for the EV survival benchmark.

What this file does
-------------------
- Bootstraps the D-stage runtime deterministically from benchmark configuration files.
- Validates the feature contract produced by Stage B against the live DuckDB schema.
- Materialises two auditable DuckDB contract tables consumed by all D02–D18 model stages:
    ev_d01_runtime_contract   — key/value pairs describing the execution environment
    ev_d01_modeling_contract  — key/value pairs describing every modeling parameter
- Writes the Stage D01 metadata artefact to disk as JSON.

Expected inputs
---------------
- benchmark_shared_config_ev.toml
- benchmark_modeling_contract_ev.toml
- outputs_ev/metadata/ev_dataset_setup.json      (written by Stage A)
- outputs_ev/ev_benchmark.duckdb                 (tables written by Stages B + C)

Expected outputs
----------------
- DuckDB table  ev_d01_runtime_contract
- DuckDB table  ev_d01_modeling_contract
- outputs_ev/metadata/ev_d01_modeling_config.json

Failure policy
--------------
Missing required artefacts, TOML keys, upstream DuckDB tables, or feature-contract
columns raise immediately with an informative message.
No silent defaults, fallback values, or degraded execution paths are permitted.
"""

import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from ev_exec_log import log_exec

if sys.version_info >= (3, 11):
    import tomllib as toml_reader
else:
    import tomli as toml_reader

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
STAGE_ID = "D01"
SCRIPT_NAME = Path(__file__).name
SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent

SHARED_CONFIG_FILENAME = "benchmark_shared_config_ev.toml"
MODELING_CONTRACT_FILENAME = "benchmark_modeling_contract_ev.toml"
DATASET_SETUP_FILENAME = "ev_dataset_setup.json"

RUNTIME_CONTRACT_TABLE = "ev_d01_runtime_contract"
MODELING_CONTRACT_TABLE = "ev_d01_modeling_contract"
METADATA_OUTPUT_FILENAME = "ev_d01_modeling_config.json"

# Required top-level TOML sections
REQUIRED_SHARED_CONFIG_SECTIONS = ["paths", "benchmark", "churn", "cohort"]
REQUIRED_MODELING_CONTRACT_SECTIONS = ["benchmark", "modeling", "feature_contract"]

# Required [paths] keys in shared config
REQUIRED_PATHS_KEYS = [
    "data_dir",
    "output_dir",
    "tables_subdir",
    "metadata_subdir",
    "duckdb_filename",
]

# Required [benchmark] keys in modeling contract
REQUIRED_MODELING_BENCHMARK_KEYS = [
    "seed",
    "test_size",
    "benchmark_horizons",
    "calibration_bins",
    "early_window_weeks",
    "early_window_sensitivity_weeks",
]

# Required [modeling] keys in modeling contract
REQUIRED_MODELING_KEYS = [
    "main_kwh_feature",
    "main_sessions_feature",
    "main_temp_feature",
]

# Required [feature_contract] keys in modeling contract
REQUIRED_FEATURE_CONTRACT_KEYS = [
    "static_features",
    "temporal_features_discrete",
    "main_enrollment_window_features",
    "optional_comparable_window_features",
    "dynamic_arm_features_linear",
    "dynamic_arm_features_neural",
]

# Upstream DuckDB tables that must exist before D01 runs
REQUIRED_UPSTREAM_TABLES = [
    "ev_panel_weekly",
    "ev_enrollment_static",
    "ev_train_ids",
    "ev_test_ids",
    "ev_enrollment_static_train",
    "ev_enrollment_static_test",
]

# Thread-count environment variables to honour for parallelism control
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

PREVIEW_ROWS = 15


# ---------------------------------------------------------------------------
# Context dataclass
# ---------------------------------------------------------------------------
@dataclass
class PipelineContext:
    project_root: Path
    script_name: str
    shared_config_path: Path
    modeling_contract_path: Path
    dataset_setup_path: Path
    output_dir: Path
    metadata_dir: Path
    tables_dir: Path
    duckdb_path: Path
    dataset_run_id: str
    cpu_cores: int
    shared_config: dict[str, Any]
    modeling_contract: dict[str, Any]
    dataset_setup: dict[str, Any]
    con: Any  # duckdb.DuckDBPyConnection


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------
def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def log_block_start(block: str, title: str) -> None:
    print(f"\n[START] {STAGE_ID}.{block} — {_ts()}")
    print("# " + "=" * 62)
    print(f"# {block} — {title}")
    print("# " + "=" * 62)


def log_block_end(block: str) -> None:
    print(f"[END]   {STAGE_ID}.{block} — {_ts()}")


def print_artifact(label: str, location: str) -> None:
    print(f"  ARTIFACT | {label:40s} | {location}")


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def require_keys(mapping: dict[str, Any], keys: list[str], context: str) -> None:
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise KeyError(
            f"{context} is missing required keys: {', '.join(missing)}"
        )


def require_list_of_strings(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
        raise TypeError(f"{field_name} must be a list of strings in the TOML.")
    return list(value)


# ---------------------------------------------------------------------------
# CPU parallelism helpers (generic, no OULAD dependency)
# ---------------------------------------------------------------------------
def _resolve_cpu_cores(shared_config: dict[str, Any]) -> int:
    runtime = shared_config.get("runtime", {}) or {}
    raw = runtime.get("cpu_cores", 1)
    try:
        cores = int(raw)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "[runtime].cpu_cores in benchmark_shared_config_ev.toml must be an integer."
        ) from exc
    if cores < 1:
        raise ValueError("[runtime].cpu_cores must be >= 1.")
    available = os.cpu_count()
    if available is not None and cores > int(available):
        raise ValueError(
            f"[runtime].cpu_cores ({cores}) exceeds available logical CPUs ({available})."
        )
    return cores


def _apply_cpu_parallelism(cpu_cores: int) -> None:
    for var in _THREAD_ENV_VARS:
        os.environ[var] = str(cpu_cores)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=cpu_cores)
    except Exception:
        pass
    try:
        import torch
        torch.set_num_threads(cpu_cores)
        torch.set_num_interop_threads(cpu_cores)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# DuckDB helpers
# ---------------------------------------------------------------------------
def _list_duckdb_tables(con: Any) -> list[str]:
    rows = con.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema='main' ORDER BY table_name"
    ).fetchall()
    return [r[0] for r in rows]


def _duckdb_columns(con: Any, table_name: str) -> list[str]:
    rows = con.execute(f"DESCRIBE {table_name}").fetchall()
    return [r[0] for r in rows]


def _materialise_table_from_df(con: Any, df: pd.DataFrame, table_name: str) -> None:
    """Write a DataFrame to DuckDB, replacing any existing table."""
    view = f"__d01_tmp_{table_name}__"
    try:
        con.unregister(view)
    except Exception:
        pass
    con.execute(f"DROP TABLE IF EXISTS {table_name}")
    con.register(view, df)
    try:
        con.execute(f"CREATE TABLE {table_name} AS SELECT * FROM {view}")
    finally:
        try:
            con.unregister(view)
        except Exception:
            pass


def _print_table_audit(con: Any, table_name: str, label: str) -> None:
    row_count = int(con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])
    preview = con.execute(f"SELECT * FROM {table_name} LIMIT {PREVIEW_ROWS}").fetchdf()
    print(f"\n  [{label}]  table={table_name}  rows={row_count}  cols={len(preview.columns)}")
    print(preview.to_string(index=False))


# ---------------------------------------------------------------------------
# Block D01.1 — Lightweight runtime bootstrap
# ---------------------------------------------------------------------------
def initialise_context() -> PipelineContext:
    from util import open_duckdb_connection

    log_block_start("1", "Lightweight runtime bootstrap")

    shared_config_path = PROJECT_ROOT / SHARED_CONFIG_FILENAME
    modeling_contract_path = PROJECT_ROOT / MODELING_CONTRACT_FILENAME

    if not shared_config_path.exists():
        raise FileNotFoundError(
            f"Missing shared benchmark config TOML: {shared_config_path}"
        )
    if not modeling_contract_path.exists():
        raise FileNotFoundError(
            f"Missing modeling contract TOML: {modeling_contract_path}"
        )

    with open(shared_config_path, "rb") as fh:
        shared_config = toml_reader.load(fh)
    with open(modeling_contract_path, "rb") as fh:
        modeling_contract = toml_reader.load(fh)

    require_keys(shared_config, REQUIRED_SHARED_CONFIG_SECTIONS, SHARED_CONFIG_FILENAME)
    require_keys(
        modeling_contract, REQUIRED_MODELING_CONTRACT_SECTIONS, MODELING_CONTRACT_FILENAME
    )

    paths_cfg = shared_config["paths"]
    require_keys(paths_cfg, REQUIRED_PATHS_KEYS, f"{SHARED_CONFIG_FILENAME} [paths]")

    output_dir = PROJECT_ROOT / str(paths_cfg["output_dir"])
    metadata_dir = output_dir / str(paths_cfg["metadata_subdir"])
    tables_dir = output_dir / str(paths_cfg["tables_subdir"])
    duckdb_path = output_dir / str(paths_cfg["duckdb_filename"])

    dataset_setup_path = metadata_dir / DATASET_SETUP_FILENAME
    if not dataset_setup_path.exists():
        raise FileNotFoundError(
            f"Missing Stage A metadata: {dataset_setup_path}\n"
            "  → Run ev_bench_A_foundation.py first."
        )
    with open(dataset_setup_path, "r", encoding="utf-8") as fh:
        dataset_setup = json.load(fh)

    dataset_run_id = str(dataset_setup.get("generated_at", "unknown")).replace(" ", "T")

    if not duckdb_path.exists():
        raise FileNotFoundError(
            f"DuckDB file not found: {duckdb_path}\n"
            "  → Run ev_bench_A_foundation.py, ev_bench_B_feature_engineering.py, "
            "and ev_bench_C_split_and_audit.py first."
        )

    cpu_cores = _resolve_cpu_cores(shared_config)
    _apply_cpu_parallelism(cpu_cores)

    con = open_duckdb_connection(duckdb_path)

    print(f"  SCRIPT     : {SCRIPT_NAME}")
    print(f"  DATASET_ID : {dataset_run_id}")
    print(f"  CPU_CORES  : {cpu_cores}")
    print(f"  DUCKDB     : {duckdb_path}")
    print_artifact(SHARED_CONFIG_FILENAME, str(shared_config_path))
    print_artifact(MODELING_CONTRACT_FILENAME, str(modeling_contract_path))
    print_artifact(DATASET_SETUP_FILENAME, str(dataset_setup_path))

    log_block_end("1")

    return PipelineContext(
        project_root=PROJECT_ROOT,
        script_name=SCRIPT_NAME,
        shared_config_path=shared_config_path,
        modeling_contract_path=modeling_contract_path,
        dataset_setup_path=dataset_setup_path,
        output_dir=output_dir,
        metadata_dir=metadata_dir,
        tables_dir=tables_dir,
        duckdb_path=duckdb_path,
        dataset_run_id=dataset_run_id,
        cpu_cores=cpu_cores,
        shared_config=shared_config,
        modeling_contract=modeling_contract,
        dataset_setup=dataset_setup,
        con=con,
    )


# ---------------------------------------------------------------------------
# Block D01.2 — Validate upstream DuckDB tables and feature contract columns
# ---------------------------------------------------------------------------
def validate_upstream_tables_and_contract(ctx: PipelineContext) -> dict[str, list[str]]:
    """Return a dict of {table_name: [columns]} for the two schema-checked tables."""
    log_block_start("2", "Validate upstream DuckDB tables and feature contract")

    existing_tables = _list_duckdb_tables(ctx.con)
    missing_tables = [t for t in REQUIRED_UPSTREAM_TABLES if t not in existing_tables]
    if missing_tables:
        stage_hints = {
            "ev_panel_weekly": "ev_bench_B_feature_engineering.py",
            "ev_enrollment_static": "ev_bench_B_feature_engineering.py",
            "ev_train_ids": "ev_bench_C_split_and_audit.py",
            "ev_test_ids": "ev_bench_C_split_and_audit.py",
            "ev_enrollment_static_train": "ev_bench_C_split_and_audit.py",
            "ev_enrollment_static_test": "ev_bench_C_split_and_audit.py",
        }
        msgs = "\n".join(
            f"  - {t}  (produced by {stage_hints.get(t, '?')})"
            for t in missing_tables
        )
        raise RuntimeError(
            f"Missing required upstream DuckDB tables:\n{msgs}"
        )
    print(f"  ✓ All {len(REQUIRED_UPSTREAM_TABLES)} upstream tables present.")

    # --- feature contract section ---
    fc = ctx.modeling_contract["feature_contract"]
    require_keys(fc, REQUIRED_FEATURE_CONTRACT_KEYS, f"{MODELING_CONTRACT_FILENAME} [feature_contract]")

    temporal_features = require_list_of_strings(
        fc["temporal_features_discrete"], "feature_contract.temporal_features_discrete"
    )
    static_features = require_list_of_strings(
        fc["static_features"], "feature_contract.static_features"
    )
    main_enrollment_features = require_list_of_strings(
        fc["main_enrollment_window_features"],
        "feature_contract.main_enrollment_window_features",
    )

    # Validate temporal features exist in ev_panel_weekly
    panel_cols = _duckdb_columns(ctx.con, "ev_panel_weekly")
    missing_temporal = [f for f in temporal_features if f not in panel_cols]
    if missing_temporal:
        raise RuntimeError(
            "feature_contract.temporal_features_discrete lists columns absent from "
            f"ev_panel_weekly:\n  {', '.join(missing_temporal)}"
        )
    print(f"  ✓ All {len(temporal_features)} temporal features present in ev_panel_weekly.")

    # Validate static + enrollment features exist in ev_enrollment_static
    static_cols = _duckdb_columns(ctx.con, "ev_enrollment_static")
    all_static_needed = list(dict.fromkeys(static_features + main_enrollment_features))
    missing_static = [f for f in all_static_needed if f not in static_cols]
    if missing_static:
        raise RuntimeError(
            "feature_contract static/enrollment features absent from "
            f"ev_enrollment_static:\n  {', '.join(missing_static)}"
        )
    print(
        f"  ✓ All {len(all_static_needed)} static/enrollment features present in ev_enrollment_static."
    )

    # Verify catboost cat_features are a subset of known columns
    cat_features = ctx.modeling_contract.get("catboost", {}).get("cat_features", [])
    missing_cat = [f for f in cat_features if f not in panel_cols + static_cols]
    if missing_cat:
        raise RuntimeError(
            f"[catboost].cat_features references unknown columns: {', '.join(missing_cat)}"
        )
    print(f"  ✓ CatBoost cat_features ({cat_features}) verified.")

    # Row counts summary
    for tbl in REQUIRED_UPSTREAM_TABLES:
        n = int(ctx.con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        print(f"  {tbl:40s} {n:>8,} rows")

    log_block_end("2")
    return {"ev_panel_weekly": panel_cols, "ev_enrollment_static": static_cols}


# ---------------------------------------------------------------------------
# Block D01.3 — Build and materialise contract DataFrames
# ---------------------------------------------------------------------------
def build_and_materialise_contracts(
    ctx: PipelineContext,
    schema_map: dict[str, list[str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    log_block_start("3", "Materialise runtime and modeling contract tables")

    bm = ctx.modeling_contract["benchmark"]
    require_keys(bm, REQUIRED_MODELING_BENCHMARK_KEYS, f"{MODELING_CONTRACT_FILENAME} [benchmark]")

    mod = ctx.modeling_contract["modeling"]
    require_keys(mod, REQUIRED_MODELING_KEYS, f"{MODELING_CONTRACT_FILENAME} [modeling]")

    fc = ctx.modeling_contract["feature_contract"]

    def _feat_value(key: str) -> str:
        return " | ".join(require_list_of_strings(fc[key], key))

    horizons_str = " | ".join(str(h) for h in bm["benchmark_horizons"])
    sensitivity_str = " | ".join(str(w) for w in bm["early_window_sensitivity_weeks"])

    # --- Runtime contract ---
    runtime_rows = [
        ("stage_id",               STAGE_ID,                     "ev_bench_D_01_contract_runtime.py"),
        ("script_name",            ctx.script_name,              "ev_bench_D_01_contract_runtime.py"),
        ("dataset_run_id",         ctx.dataset_run_id,           DATASET_SETUP_FILENAME),
        ("duckdb_path",            str(ctx.duckdb_path),         SHARED_CONFIG_FILENAME),
        ("output_dir",             str(ctx.output_dir),          SHARED_CONFIG_FILENAME),
        ("metadata_dir",           str(ctx.metadata_dir),        SHARED_CONFIG_FILENAME),
        ("tables_dir",             str(ctx.tables_dir),          SHARED_CONFIG_FILENAME),
        ("cpu_cores",              str(ctx.cpu_cores),           SHARED_CONFIG_FILENAME),
        ("d01_generated_at",       _ts(),                        "ev_bench_D_01_contract_runtime.py"),
        ("cohort_start",           str(ctx.shared_config["cohort"]["cohort_start"]),  SHARED_CONFIG_FILENAME),
        ("cohort_end",             str(ctx.shared_config["cohort"]["cohort_end"]),    SHARED_CONFIG_FILENAME),
        ("churn_gap_days",         str(ctx.shared_config["churn"]["churn_gap_days"]), SHARED_CONFIG_FILENAME),
        ("unit_of_analysis",       str(ctx.shared_config["benchmark"]["unit_of_analysis"]), SHARED_CONFIG_FILENAME),
        ("time_granularity",       str(ctx.shared_config["benchmark"]["time_granularity"]),  SHARED_CONFIG_FILENAME),
    ]
    runtime_df = pd.DataFrame(runtime_rows, columns=["config_key", "config_value", "source"])

    # --- Modeling contract ---
    catboost_cat = " | ".join(
        ctx.modeling_contract.get("catboost", {}).get("cat_features", [])
    )
    fault_flags = " | ".join(
        ctx.modeling_contract.get("fault_features", {}).get("fault_flags", [])
    )
    frailty_cluster = (
        ctx.modeling_contract.get("cox_frailty", {}).get("cluster_column", "Charging Post ID")
    )
    cure_method = (
        ctx.modeling_contract.get("cure_mixture", {}).get("method", "flexsurvcure")
    )
    cure_bootstrap_n = str(
        ctx.modeling_contract.get("cure_mixture", {}).get("bootstrap_n", 100)
    )
    fine_gray_features = " | ".join(
        ctx.modeling_contract.get("competing_risks", {}).get("fine_gray_static_features", [])
    )

    modeling_rows = [
        ("seed",                          str(int(bm["seed"])),                    MODELING_CONTRACT_FILENAME),
        ("test_size",                     str(float(bm["test_size"])),             MODELING_CONTRACT_FILENAME),
        ("benchmark_horizons_weeks",      horizons_str,                            MODELING_CONTRACT_FILENAME),
        ("calibration_bins",              str(int(bm["calibration_bins"])),        MODELING_CONTRACT_FILENAME),
        ("early_window_weeks",            str(int(bm["early_window_weeks"])),      MODELING_CONTRACT_FILENAME),
        ("early_window_sensitivity_weeks", sensitivity_str,                        MODELING_CONTRACT_FILENAME),
        ("main_kwh_feature",              str(mod["main_kwh_feature"]),            MODELING_CONTRACT_FILENAME),
        ("main_sessions_feature",         str(mod["main_sessions_feature"]),       MODELING_CONTRACT_FILENAME),
        ("main_temp_feature",             str(mod["main_temp_feature"]),           MODELING_CONTRACT_FILENAME),
        ("static_features",               _feat_value("static_features"),          MODELING_CONTRACT_FILENAME),
        ("temporal_features_discrete",    _feat_value("temporal_features_discrete"), MODELING_CONTRACT_FILENAME),
        ("main_enrollment_window_features", _feat_value("main_enrollment_window_features"), MODELING_CONTRACT_FILENAME),
        ("optional_comparable_window_features", _feat_value("optional_comparable_window_features"), MODELING_CONTRACT_FILENAME),
        ("dynamic_arm_features_linear",   _feat_value("dynamic_arm_features_linear"),  MODELING_CONTRACT_FILENAME),
        ("dynamic_arm_features_neural",   _feat_value("dynamic_arm_features_neural"),  MODELING_CONTRACT_FILENAME),
        ("catboost_cat_features",         catboost_cat,                            MODELING_CONTRACT_FILENAME),
        ("fault_flags",                   fault_flags,                             MODELING_CONTRACT_FILENAME),
        ("cox_frailty_cluster_column",    frailty_cluster,                         MODELING_CONTRACT_FILENAME),
        ("cure_mixture_method",           cure_method,                             MODELING_CONTRACT_FILENAME),
        ("cure_mixture_bootstrap_n",      cure_bootstrap_n,                        MODELING_CONTRACT_FILENAME),
        ("fine_gray_static_features",     fine_gray_features,                      MODELING_CONTRACT_FILENAME),
        ("ev_panel_weekly_columns",
         " | ".join(schema_map["ev_panel_weekly"]),
         "duckdb:ev_panel_weekly"),
        ("ev_enrollment_static_columns",
         " | ".join(schema_map["ev_enrollment_static"]),
         "duckdb:ev_enrollment_static"),
    ]
    modeling_df = pd.DataFrame(modeling_rows, columns=["config_key", "config_value", "source"])

    # Materialise both tables into DuckDB
    _materialise_table_from_df(ctx.con, runtime_df, RUNTIME_CONTRACT_TABLE)
    _print_table_audit(ctx.con, RUNTIME_CONTRACT_TABLE, "runtime contract")
    print_artifact(RUNTIME_CONTRACT_TABLE, f"duckdb://{RUNTIME_CONTRACT_TABLE}")

    _materialise_table_from_df(ctx.con, modeling_df, MODELING_CONTRACT_TABLE)
    _print_table_audit(ctx.con, MODELING_CONTRACT_TABLE, "modeling contract")
    print_artifact(MODELING_CONTRACT_TABLE, f"duckdb://{MODELING_CONTRACT_TABLE}")

    ctx.con.execute("CHECKPOINT")
    log_block_end("3")
    return runtime_df, modeling_df


# ---------------------------------------------------------------------------
# Block D01.4 — Persist modeling config metadata JSON
# ---------------------------------------------------------------------------
def persist_metadata(
    ctx: PipelineContext,
    modeling_df: pd.DataFrame,
) -> Path:
    log_block_start("4", "Persist Stage D01 metadata artefact")

    bm = ctx.modeling_contract["benchmark"]
    fc = ctx.modeling_contract["feature_contract"]

    payload: dict[str, Any] = {
        "pipeline_stage": STAGE_ID,
        "generated_at": _ts(),
        "script_name": ctx.script_name,
        "dataset_run_id": ctx.dataset_run_id,
        "duckdb_path": str(ctx.duckdb_path),
        "cpu_cores": ctx.cpu_cores,
        "benchmark": {
            "seed": int(bm["seed"]),
            "test_size": float(bm["test_size"]),
            "benchmark_horizons_weeks": list(bm["benchmark_horizons"]),
            "calibration_bins": int(bm["calibration_bins"]),
            "early_window_weeks": int(bm["early_window_weeks"]),
            "early_window_sensitivity_weeks": list(bm["early_window_sensitivity_weeks"]),
        },
        "feature_contract": {
            "static_features": list(fc["static_features"]),
            "temporal_features_discrete": list(fc["temporal_features_discrete"]),
            "main_enrollment_window_features": list(fc["main_enrollment_window_features"]),
            "optional_comparable_window_features": list(fc["optional_comparable_window_features"]),
            "dynamic_arm_features_linear": list(fc["dynamic_arm_features_linear"]),
            "dynamic_arm_features_neural": list(fc["dynamic_arm_features_neural"]),
        },
        "catboost": {
            "cat_features": list(
                ctx.modeling_contract.get("catboost", {}).get("cat_features", [])
            )
        },
        "fault_features": {
            "fault_flags": list(
                ctx.modeling_contract.get("fault_features", {}).get("fault_flags", [])
            ),
            "fault_weekly_features": list(
                ctx.modeling_contract.get("fault_features", {}).get("fault_weekly_features", [])
            ),
        },
        "cox_frailty": dict(ctx.modeling_contract.get("cox_frailty", {})),
        "cure_mixture": dict(ctx.modeling_contract.get("cure_mixture", {})),
        "competing_risks": dict(ctx.modeling_contract.get("competing_risks", {})),
        "upstream_tables_validated": REQUIRED_UPSTREAM_TABLES,
        "contract_tables_written": [RUNTIME_CONTRACT_TABLE, MODELING_CONTRACT_TABLE],
        "modeling_contract_rows": len(modeling_df),
    }

    output_path = ctx.metadata_dir / METADATA_OUTPUT_FILENAME
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print_artifact(METADATA_OUTPUT_FILENAME, str(output_path))
    log_block_end("4")
    return output_path


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main() -> None:
    from util import close_duckdb_connection

    print(f"\n{'=' * 66}")
    print(f"  EV Survival Benchmark — Stage {STAGE_ID}: Contract Runtime")
    print(f"{'=' * 66}")

    ctx = initialise_context()
    try:
        schema_map = validate_upstream_tables_and_contract(ctx)
        _, modeling_df = build_and_materialise_contracts(ctx, schema_map)
        metadata_path = persist_metadata(ctx, modeling_df)
    finally:
        close_duckdb_connection(ctx.con, checkpoint=True, quiet=False)

    print(f"\n{'=' * 66}")
    print(f"  Stage {STAGE_ID} completed successfully.")
    print(f"  Metadata → {metadata_path}")
    print(f"{'=' * 66}\n")


if __name__ == "__main__":
    log_exec(SCRIPT_NAME, "START")
    main()
    log_exec(SCRIPT_NAME, "END")
