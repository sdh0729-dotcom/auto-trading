"""Data the score needs beyond the daily bars and filings."""
from __future__ import annotations

from pathlib import Path

from autotrade.data.store import data_root


def live_financials_path() -> Path:
    """Statements of years after the research file's: kept apart so the study file is never
    rewritten."""
    return data_root() / "kr" / "financials-live.parquet"
