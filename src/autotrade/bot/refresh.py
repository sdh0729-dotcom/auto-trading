"""Data the score needs beyond the daily bars and filings."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from autotrade.data.store import data_root
from autotrade.flows import collect
from autotrade.study import combined, fundamentals

FIRST_YEAR = fundamentals.YEARS.stop        # the research file ends before this year
FINANCIALS_DAYS = 7


def live_financials_path() -> Path:
    """Statements of years after the research file's: kept apart so the study file is never
    rewritten."""
    return data_root() / "kr" / "financials-live.parquet"


def flow_symbols() -> list[str]:
    """The listed stocks the score can rank, the most traded first."""
    covered = combined.covered_symbols()
    return [s for s in collect.universe() if s in covered]


def financials(client, symbols: list[str], today: date) -> dict | None:
    """Annual statements of the years since FIRST_YEAR, at most once in FINANCIALS_DAYS
    (None when still fresh). An empty answer raises and keeps the stored file."""
    path = live_financials_path()
    if path.exists() and (today - date.fromtimestamp(path.stat().st_mtime)).days < FINANCIALS_DAYS:
        return None
    return fundamentals.collect(client, symbols, range(FIRST_YEAR, today.year), path=path)
