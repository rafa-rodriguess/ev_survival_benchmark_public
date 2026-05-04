"""
util.py — Utilitários compartilhados do EV Survival Benchmark.

Fornece helpers de conexão DuckDB reutilizados pelos estágios D em diante.
"""
from __future__ import annotations

from pathlib import Path

import duckdb


def open_duckdb_connection(db_path: Path | str, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Abre e retorna uma conexão DuckDB para *db_path*.

    Parameters
    ----------
    db_path:
        Caminho para o arquivo .duckdb.
    read_only:
        Se True, abre em modo somente-leitura.
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"DuckDB não encontrado em: {path}")
    con = duckdb.connect(str(path), read_only=read_only)
    return con


def close_duckdb_connection(
    con: duckdb.DuckDBPyConnection,
    checkpoint: bool = False,
    quiet: bool = True,
) -> None:
    """Fecha a conexão DuckDB, opcionalmente fazendo checkpoint antes.

    Parameters
    ----------
    con:
        Conexão DuckDB aberta.
    checkpoint:
        Se True, executa CHECKPOINT antes de fechar (persiste WAL em disco).
    quiet:
        Se False, imprime mensagem de confirmação.
    """
    try:
        if checkpoint:
            con.execute("CHECKPOINT")
        con.close()
        if not quiet:
            print(f"[util] DuckDB connection closed (checkpoint={checkpoint}).")
    except Exception:
        pass
