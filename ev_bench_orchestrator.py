#!/usr/bin/env python3
"""ev_bench_orchestrator.py — Orquestrador completo do benchmark dual-split.

Executa TODOS os estágios (A → G) para os splits C1 (user-stratified) e C2
(chronological), gerenciando variáveis de ambiente, logging e status de retomada.

Uso:
  # Executa pipeline completo (C1 + C2)
  python ev_bench_orchestrator.py

  # Retoma da última etapa com falha (pula steps com status 'ok')
  python ev_bench_orchestrator.py --resume

  # Executa apenas estágios específicos
  python ev_bench_orchestrator.py --stages A,B,C,D

  # Executa apenas splits específicos
  python ev_bench_orchestrator.py --splits c1
  python ev_bench_orchestrator.py --splits c1,c2

  # Modo dry-run — lista steps sem executar
  python ev_bench_orchestrator.py --dry-run

  # Exclui modelos do pool de ensemble (ex: sem D04c)
  python ev_bench_orchestrator.py --ensemble-blacklist d04c

Variáveis de ambiente respeitadas:
  PYTHON        — interpretador Python (padrão: python do venv local)
  EV_CPU_CORES  — override de cpu_cores (padrão: usa benchmark_shared_config_ev.toml)

Arquivos gerados:
  run_logs/orchestrator_YYYYMMDD_HHMMSS.log   — log completo com timestamps
  run_logs/orchestrator_status.json           — estado por step (ok/failed/pending)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Configuração
# ─────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
STATUS_FILE  = PROJECT_ROOT / "run_logs" / "orchestrator_status.json"

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        print("ERROR: tomllib (Python ≥ 3.11) ou tomli necessário. pip install tomli")
        sys.exit(1)

def _load_cpu_cores() -> int:
    cfg_path = PROJECT_ROOT / "benchmark_shared_config_ev.toml"
    if cfg_path.exists():
        with open(cfg_path, "rb") as fh:
            cfg = tomllib.load(fh)
        return int(cfg.get("runtime", {}).get("cpu_cores", 4))
    return 4

CPU_CORES = int(os.environ.get("EV_CPU_CORES", _load_cpu_cores()))

# Python interpreter: prefer local venv
_VENV_PY = PROJECT_ROOT / ".venv" / "bin" / "python3"
PYTHON = os.environ.get("PYTHON", str(_VENV_PY) if _VENV_PY.exists() else sys.executable)


# ─────────────────────────────────────────────────────────────────────────────
# Estrutura de um passo do pipeline
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Step:
    stage: str          # "A", "B", "C", "D", "E", "F", "G"
    label: str          # Descrição curta (ex: "D02A [C1]")
    script: str         # Nome do arquivo .py (relativo à raiz)
    split: str          # "" = C1, "_c2" = C2
    extra_env: dict     = field(default_factory=dict)   # variáveis extras além de split
    c1_only: bool       = False  # True = só executa no pass C1 (ignora --splits c2)
    once: bool          = False  # True = executa uma única vez (sem split variant)


def _step_id(step: Step) -> str:
    """ID único reproduzível para persistência de status."""
    if step.once:
        split_tag = "once"
    elif step.split == "_c2":
        split_tag = "c2"
    else:
        split_tag = "c1"
    return f"{step.label.replace(' ', '_').replace('[','').replace(']','')}__{split_tag}"


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline completo — ordem de execução
# ─────────────────────────────────────────────────────────────────────────────
def build_pipeline(ensemble_blacklist: str = "") -> list[Step]:
    """Constrói a lista ordenada de todos os steps do benchmark."""

    S = Step  # alias curto

    # ── Variáveis de ambiente globais do ensemble ──────────────────────────
    ens_env: dict = {}
    if ensemble_blacklist:
        ens_env["EV_ENSEMBLE_BLACKLIST"] = ensemble_blacklist

    # ── Ordem de execução: model-first (C1→C2 por modelo) ─────────────────
    # Benefício: ao completar um modelo, resultados dos 2 splits ficam
    # disponíveis imediatamente para monitoramento e detecção precoce de erros.
    # Dependências respeitadas:
    #   - D19 (ensemble) só começa após D02A-D21 completados para cada split
    #   - D20 (consolidation) só começa após D19E para cada split
    #   - G01 (bootstrap) só começa após D20 para cada split

    SPLITS = [("" , "C1"), ("_c2", "C2")]

    # ── Modelos individuais (D02A–D21): cada modelo roda C1→C2 ──────────
    _INDIVIDUAL: list[tuple[str, str, str]] = [
        ("D02A", "Linear DTH",              "ev_bench_D_02A_linear_discrete_hazard.py"),
        ("D02B", "Linear DTH Weighted",     "ev_bench_D_02B_weighted_sensibility.py"),
        ("D03A", "Neural DTH",              "ev_bench_D_03A_neural_discrete_hazard.py"),
        ("D03B", "Neural DTH Weighted",     "ev_bench_D_03B_neural_discrete_hazard_weighted.py"),
        ("D03c", "PCHazard",               "ev_bench_D_03c_pc_hazard.py"),
        ("D04 ", "Cox PH",                 "ev_bench_D_04_cox_early_window.py"),
        ("D04b", "Stratified Cox",         "ev_bench_D_04b_strat_cox.py"),
        ("D04c", "TV-Cox",                 "ev_bench_D_04c_tv_cox.py"),
        ("D05 ", "DeepSurv",              "ev_bench_D_05_deepsurv.py"),
        ("D06A", "Poisson Piecewise",      "ev_bench_D_06A_poisson_piecewise.py"),
        ("D06B", "Poisson Piecewise Wtd",  "ev_bench_D_06B_weighted_sensibility.py"),
        ("D07A", "GB Weekly Hazard",       "ev_bench_D_07A_gb_weekly_hazard.py"),
        ("D07B", "GB Weekly Hazard Wtd",   "ev_bench_D_07B_gb_weighted_sensibility.py"),
        ("D08A", "CatBoost Weekly Hazard", "ev_bench_D_08A_catboost_weekly_hazard.py"),
        ("D08B", "CatBoost Weekly Wtd",    "ev_bench_D_08B_catboost_weighted_sensibility.py"),
        ("D09 ", "RSF",                    "ev_bench_D_09_rsf.py"),
        ("D10 ", "GB Cox",                 "ev_bench_D_10_gb_cox.py"),
        ("D11 ", "Weibull AFT",            "ev_bench_D_11_weibull_aft.py"),
        ("D12 ", "Royston-Parmár",         "ev_bench_D_12_royston_parmar.py"),
        ("D13 ", "XGBoost AFT",            "ev_bench_D_13_xgboost_aft.py"),
        ("D14 ", "MTLR",                   "ev_bench_D_14_mtlr.py"),
        ("D15 ", "DeepHit",               "ev_bench_D_15_deephit.py"),
        ("D17 ", "Cure Mixture",           "ev_bench_D_17_cure_mixture.py"),
        ("D18 ", "Fine & Gray",            "ev_bench_D_18_fine_gray.py"),
        ("D21 ", "Binary Baseline",        "ev_bench_D_21_binary_baseline.py"),
    ]

    # ── Ensemble (D19–D19E): cada script roda C1→C2 ─────────────────────
    _ENSEMBLE: list[tuple[str, str, str, dict]] = [
        ("D19 ", "Ensemble Contract",    "ev_bench_D_19_ensemble_contract.py",  ens_env),
        ("D19A", "Ensemble Val Pool",    "ev_bench_D_19A_val_pool.py",          ens_env),
        ("D19B", "Ensemble Selection",   "ev_bench_D_19B_selection.py",         ens_env),
        ("D19C", "Ensemble Train+Eval",  "ev_bench_D_19C_train_eval.py",        ens_env),
        ("D19D", "Ensemble Leaderboard", "ev_bench_D_19D_leaderboard.py",       ens_env),
        ("D19E", "Ensemble Summary",     "ev_bench_D_19E_summary.py",           ens_env),
    ]

    steps: list[Step] = []

    # ══════════════════════════════════════════════════════════════════
    # ESTÁGIO A — Fundação (uma vez)
    # ══════════════════════════════════════════════════════════════════
    steps += [
        S("A", "A  — Foundation",          "ev_bench_A_foundation.py",  "", once=True),
        S("A", "A5 — EDA",                 "ev_bench_A5_eda.py",        "", once=True),
    ]

    # ══════════════════════════════════════════════════════════════════
    # ESTÁGIO B — Feature Engineering (uma vez)
    # ══════════════════════════════════════════════════════════════════
    steps.append(S("B", "B  — Feature Engineering", "ev_bench_B_feature_engineering.py", "", once=True))

    # ══════════════════════════════════════════════════════════════════
    # ESTÁGIO C — Splits (uma vez cada)
    # ══════════════════════════════════════════════════════════════════
    steps += [
        S("C", "C  — Split C1 (user-stratified)", "ev_bench_C_split_and_audit.py", "",    once=True),
        S("C", "C  — Split C2 (chronological)",   "ev_bench_C2_chron_split.py",   "_c2", once=True),
    ]

    # ══════════════════════════════════════════════════════════════════
    # ESTÁGIO D — D01 (C1 only, uma vez)
    # ══════════════════════════════════════════════════════════════════
    steps.append(S("D", "D01  [C1] — Contract Runtime", "ev_bench_D_01_contract_runtime.py", "", c1_only=True))

    # ══════════════════════════════════════════════════════════════════
    # ESTÁGIO D — Modelos individuais: para cada modelo, C1 → C2
    # ══════════════════════════════════════════════════════════════════
    for code, name, script in _INDIVIDUAL:
        for split, tag in SPLITS:
            steps.append(S("D", f"{code} [{tag}] — {name}", script, split))

    # ══════════════════════════════════════════════════════════════════
    # ESTÁGIO D — D22 Label Sensitivity Retrain: C1 → C2
    # Executado após todos os modelos individuais (usa configs de D04/D04c)
    # ══════════════════════════════════════════════════════════════════
    for split, tag in SPLITS:
        steps.append(S("D", f"D22  [{tag}] — Label Sensitivity Retrain",
                       "ev_bench_D_22_label_sensitivity_retrain.py", split))

    # ══════════════════════════════════════════════════════════════════
    # ESTÁGIO D — Ensemble: para cada script, C1 → C2
    # Dependência: todos os modelos individuais de cada split concluídos
    # ══════════════════════════════════════════════════════════════════
    for code, name, script, env in _ENSEMBLE:
        for split, tag in SPLITS:
            steps.append(S("D", f"{code} [{tag}] — {name}", script, split, extra_env=env))

    # ══════════════════════════════════════════════════════════════════
    # ESTÁGIO D — D20 Consolidation: C1 → C2
    # ══════════════════════════════════════════════════════════════════
    for split, tag in SPLITS:
        steps.append(S("D", f"D20  [{tag}] — Consolidation",
                       "ev_bench_D_20_consolidation.py", split))

    # ══════════════════════════════════════════════════════════════════
    # ESTÁGIO E — Posthoc Audits: C1 → C2
    # ══════════════════════════════════════════════════════════════════
    for split, tag in SPLITS:
        steps.append(S("E", f"E    [{tag}] — Posthoc Audits",
                       "ev_bench_E_posthoc_audits.py", split))

    # ══════════════════════════════════════════════════════════════════
    # ESTÁGIO F — Ablation Stability: C1 → C2
    # ══════════════════════════════════════════════════════════════════
    for split, tag in SPLITS:
        steps.append(S("F", f"F    [{tag}] — Ablation Stability",
                       "ev_bench_F_ablation_stability.py", split))

    # ══════════════════════════════════════════════════════════════════
    # ESTÁGIO G — G01 Bootstrap CI: C1 → C2
    # ══════════════════════════════════════════════════════════════════
    for split, tag in SPLITS:
        steps.append(S("G", f"G01  [{tag}] — Bootstrap CI",
                       "ev_bench_G_01_bootstrap_ci.py", split))

    # ══════════════════════════════════════════════════════════════════
    # ESTÁGIO G — G02, G03 (C1 only); G04 (once)
    # ══════════════════════════════════════════════════════════════════
    steps.append(S("G", "G02  [C1] — Fault Engagement",
                   "ev_bench_G_02_fault_engagement_interaction.py", ""))
    steps.append(S("G", "G03  [C1] — SHAP Tree-based",
                   "ev_bench_G_03_shap_treebased.py", ""))
    steps.append(S("G", "G04       — Paper Source",
                   "ev_bench_G_04_paper_source.py", "", once=True))

    return steps


# ─────────────────────────────────────────────────────────────────────────────
# Status persistence
# ─────────────────────────────────────────────────────────────────────────────
def load_status() -> dict[str, dict]:
    if STATUS_FILE.exists():
        return json.loads(STATUS_FILE.read_text())
    return {}


def save_status(status: dict[str, dict]) -> None:
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATUS_FILE.write_text(json.dumps(status, indent=2))


# ─────────────────────────────────────────────────────────────────────────────
# Execução de um step
# ─────────────────────────────────────────────────────────────────────────────
def run_step(step: Step, log_fh, verbose: bool = True) -> tuple[bool, float]:
    """Executa um step e retorna (success, elapsed_seconds)."""
    env = os.environ.copy()

    # Split variant
    if not step.once:
        env["EV_SPLIT_VARIANT"] = step.split

    # Paralelismo — propaga para todas as libs
    env["OMP_NUM_THREADS"]    = str(CPU_CORES)
    env["MKL_NUM_THREADS"]    = str(CPU_CORES)
    env["OPENBLAS_NUM_THREADS"] = str(CPU_CORES)
    env["NUMEXPR_NUM_THREADS"] = str(CPU_CORES)

    # Vars extras (ex: EV_ENSEMBLE_BLACKLIST)
    env.update(step.extra_env)

    script_path = str(PROJECT_ROOT / step.script)
    cmd = [PYTHON, script_path]

    t0 = time.monotonic()
    # Use a temp file instead of PIPE to avoid grandchild processes (e.g. PyTorch
    # DataLoader workers spawned via fork) keeping the write-end of a pipe open
    # after the main child exits, which would block the orchestrator forever on
    # `for line in proc.stdout`.
    with tempfile.TemporaryFile(mode='w+', suffix='.log', encoding='utf-8',
                                errors='replace') as tmp_out:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=tmp_out,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        proc.wait()  # returns as soon as the direct child exits
        elapsed = time.monotonic() - t0
        success = proc.returncode == 0

        # Read the captured output (grandchildren may still be writing, but we
        # only care about what the main script produced).
        tmp_out.seek(0)
        for line in tmp_out:
            log_fh.write(line)
            log_fh.flush()
            if verbose:
                print(line, end="", flush=True)

    return success, elapsed


# ─────────────────────────────────────────────────────────────────────────────
# Logging helpers
# ─────────────────────────────────────────────────────────────────────────────
def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _banner(msg: str, char: str = "═", width: int = 72) -> str:
    return f"\n{char * width}\n  {msg}\n{char * width}"


def _fmt_elapsed(secs: float) -> str:
    h, rem = divmod(int(secs), 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


# ─────────────────────────────────────────────────────────────────────────────
# Filtro de steps por argumentos CLI
# ─────────────────────────────────────────────────────────────────────────────
def filter_steps(
    steps: list[Step],
    stages: list[str] | None,
    splits: list[str] | None,
) -> list[Step]:
    result = []
    for s in steps:
        # Filtro de estágio
        if stages and s.stage not in stages:
            continue
        # Filtro de split
        if splits and not s.once:
            split_tag = "c2" if s.split == "_c2" else "c1"
            if split_tag not in splits:
                continue
        # C1-only: nunca passa para C2
        if s.c1_only and s.split == "_c2":
            continue
        result.append(s)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Ponto de entrada
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Orquestrador completo do EV Survival Benchmark (dual-split C1 + C2)"
    )
    parser.add_argument("--resume", action="store_true",
                        help="Pula steps com status 'ok' no arquivo de status")
    parser.add_argument("--stages", default="",
                        help="Lista de estágios a executar, separados por vírgula (ex: A,B,D,G)")
    parser.add_argument("--splits", default="c1,c2",
                        help="Splits a executar: c1, c2 ou combinação (padrão: c1,c2)")
    parser.add_argument("--ensemble-blacklist", default="d04c",
                        help="Modelos a excluir do ensemble (padrão: d04c). Use '' para incluir todos.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Lista os steps sem executar")
    parser.add_argument("--quiet", action="store_true",
                        help="Suprime stdout dos scripts (apenas loga no arquivo)")
    args = parser.parse_args()

    # ── Filtros ──────────────────────────────────────────────────────────
    stages_filter = [s.strip().upper() for s in args.stages.split(",") if s.strip()] or None
    splits_filter = [s.strip().lower() for s in args.splits.split(",") if s.strip()]

    pipeline = build_pipeline(ensemble_blacklist=args.ensemble_blacklist)
    steps    = filter_steps(pipeline, stages_filter, splits_filter)

    # ── Dry run ──────────────────────────────────────────────────────────
    if args.dry_run:
        print(f"{'#':>3}  {'STAGE':<5}  {'SPLIT':<4}  LABEL")
        print("─" * 72)
        for i, s in enumerate(steps, 1):
            if s.once:
                split_tag = "once"
            elif s.split == "_c2":
                split_tag = "C2"
            else:
                split_tag = "C1"
            print(f"{i:>3}  {s.stage:<5}  {split_tag:<4}  {s.label}")
        print(f"\nTotal: {len(steps)} steps")
        return

    # ── Setup de log ─────────────────────────────────────────────────────
    log_dir = PROJECT_ROOT / "run_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    run_ts  = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"orchestrator_{run_ts}.log"

    # ── Status de retomada ────────────────────────────────────────────────
    status_db: dict[str, dict] = load_status() if args.resume else {}

    # ── Execução ──────────────────────────────────────────────────────────
    with open(log_path, "w") as log_fh:

        header = _banner(
            f"EV Survival Benchmark — Orquestrador Dual-Split (C1 + C2)\n"
            f"  Início:   {_ts()}\n"
            f"  Python:   {PYTHON}\n"
            f"  CPU:      {CPU_CORES} cores (OMP/MKL/OpenBLAS propagado)\n"
            f"  Steps:    {len(steps)}\n"
            f"  Splits:   {', '.join(s.upper() for s in splits_filter)}\n"
            f"  Estágios: {', '.join(stages_filter) if stages_filter else 'todos'}\n"
            f"  Resume:   {args.resume}\n"
            f"  Log:      {log_path}"
        )
        print(header); log_fh.write(header + "\n")

        total_start = time.monotonic()
        n_ok = n_skip = n_fail = 0
        failed_steps: list[str] = []

        for i, step in enumerate(steps, 1):
            step_id  = _step_id(step)
            if step.once:
                split_tag = "once"
            elif step.split == "_c2":
                split_tag = "C2"
            else:
                split_tag = "C1"
            prefix   = f"[{i:>2}/{len(steps)}]"

            # Verifica skip por resume
            if args.resume and status_db.get(step_id, {}).get("status") == "ok":
                msg = f"{prefix}  ⏭  SKIP  {step.label}  ({split_tag})"
                print(msg); log_fh.write(msg + "\n")
                n_skip += 1
                continue

            # Verifica se script existe
            script_path = PROJECT_ROOT / step.script
            if not script_path.exists():
                msg = f"{prefix}  ⚠  SCRIPT NOT FOUND: {step.script} — pulando"
                print(msg); log_fh.write(msg + "\n")
                status_db[step_id] = {"status": "missing", "ts": _ts()}
                save_status(status_db)
                n_skip += 1
                continue

            step_banner = _banner(
                f"{prefix}  {step.label}  [{split_tag}]\n"
                f"  Script: {step.script}\n"
                f"  Env:    EV_SPLIT_VARIANT={repr(step.split)}"
                + (f"  EV_ENSEMBLE_BLACKLIST={step.extra_env.get('EV_ENSEMBLE_BLACKLIST', '')}"
                   if step.extra_env else ""),
                char="─",
            )
            print(step_banner); log_fh.write(step_banner + "\n")

            success, elapsed = run_step(step, log_fh, verbose=not args.quiet)

            if success:
                msg = f"\n  ✅  OK  {step.label}  [{split_tag}]  ({_fmt_elapsed(elapsed)})"
                status_db[step_id] = {
                    "status": "ok", "elapsed_s": round(elapsed, 1), "ts": _ts()
                }
                n_ok += 1
            else:
                msg = f"\n  ❌  FAILED  {step.label}  [{split_tag}]  ({_fmt_elapsed(elapsed)})"
                status_db[step_id] = {
                    "status": "failed", "elapsed_s": round(elapsed, 1), "ts": _ts()
                }
                n_fail += 1
                failed_steps.append(step.label)

            print(msg); log_fh.write(msg + "\n\n")
            save_status(status_db)

            if not success:
                abort_msg = (
                    f"\n{'!' * 72}\n"
                    f"  PIPELINE ABORTADO em: {step.label} [{split_tag}]\n"
                    f"  Use --resume para retomar a partir daqui.\n"
                    f"  Log completo: {log_path}\n"
                    f"{'!' * 72}\n"
                )
                print(abort_msg); log_fh.write(abort_msg)
                sys.exit(1)

        # ── Sumário final ─────────────────────────────────────────────────
        total_elapsed = time.monotonic() - total_start
        summary = _banner(
            f"PIPELINE CONCLUÍDO — {_ts()}\n"
            f"  Total:    {_fmt_elapsed(total_elapsed)}\n"
            f"  ✅ OK:     {n_ok}\n"
            f"  ⏭ Skip:   {n_skip}\n"
            f"  ❌ Failed: {n_fail}\n"
            + (f"  Falhas:   {', '.join(failed_steps)}\n" if failed_steps else "")
            + f"  Status:   {STATUS_FILE}\n"
            f"  Log:      {log_path}"
        )
        print(summary); log_fh.write(summary + "\n")

    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
