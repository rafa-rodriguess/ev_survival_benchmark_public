"""Lightweight execution logger shared by the ev_bench_* pipeline stages.

Restored from cached bytecode (the original source file was missing from the
working tree). Each stage calls ``log_exec(script_name, "START"|"END")`` at
entry/exit; the record is appended to ``outputs_ev/execution_log.txt`` and
echoed to stdout with an ``[EXEC]`` prefix. A run identifier, if present in
``outputs_ev/.run_id``, is included so records can be grouped per pipeline run.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_OUTPUTS_DIR = _ROOT / "outputs_ev"
_LOG_FILE = _OUTPUTS_DIR / "execution_log.txt"
_RUN_ID_FILE = _OUTPUTS_DIR / ".run_id"


def _get_run_id() -> str:
    try:
        return _RUN_ID_FILE.read_text().strip()
    except FileNotFoundError:
        return "UNKNOWN"


def log_exec(script: str, action: str) -> None:
    now = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    run_id = _get_run_id()
    script_col = script.ljust(45)
    line = f"{now}  |  {run_id}  |  {script_col}  |  {action}\n"
    try:
        _OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(_LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(line)
    except Exception:
        pass
    print(f"[EXEC] {line}", end="")
