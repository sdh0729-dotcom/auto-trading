"""Dividend cache (yfinance, one parquet per symbol) and daily log total returns."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from autotrade.config import env_path
from autotrade.data.store import write_parquet_atomic

# Symbols whose fetch failed in this process. Module-level; call reset_missing() to clear
# (tests do this). Fetch failures are not cached, so a later call retries them.
_MISSING: set[str] = set()


def cache_dir() -> Path:
    return env_path("AUTOTRADE_ALLOC_CACHE", Path.home() / ".cache" / "autotrade-alloc")


def reset_missing() -> None:
    _MISSING.clear()


def missing_dividends() -> list[str]:
    """Symbols whose dividend fetch failed in this process (sorted)."""
    return sorted(_MISSING)


def _fetch_dividends(sym: str) -> pd.Series:
    import yfinance  # lazy: optional `alloc` extra

    return yfinance.Ticker(sym).dividends


def _normalize(s: pd.Series) -> pd.Series:
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out = pd.Series(s.to_numpy(dtype=float), index=idx.normalize(), name="dividend")
    return out.groupby(level=0).sum().sort_index()


def load_dividends(symbols: list[str], refresh: bool = False) -> dict[str, pd.Series]:
    """ex-date -> cash amount per symbol. Cached; failed fetches give an empty Series and are
    recorded in missing_dividends(). A symbol that never paid (fetch OK, empty) is not missing."""
    out: dict[str, pd.Series] = {}
    for sym in symbols:
        path = cache_dir() / f"{sym}.parquet"
        if path.exists() and not refresh:
            out[sym] = pd.read_parquet(path)["dividend"]
            continue
        try:
            s = _normalize(_fetch_dividends(sym))
        except Exception:
            _MISSING.add(sym)
            out[sym] = pd.Series(dtype=float, name="dividend")
            continue
        _MISSING.discard(sym)
        write_parquet_atomic(s.to_frame("dividend"), path)
        out[sym] = s
    return out


def total_log_returns(close: pd.DataFrame, divs: dict[str, pd.Series]) -> pd.DataFrame:
    """r_t = ln((close_t + D_t) / close_{t-1}). D_t is the dividend with ex-date t; ex-dates
    off the index move to the next index date, those after the last date are ignored. NaN
    close at t or t-1 gives NaN."""
    idx = close.index
    d = pd.DataFrame(0.0, index=idx, columns=close.columns)
    for sym, s in divs.items():
        if sym not in d.columns or s is None or len(s) == 0:
            continue
        pos = idx.searchsorted(pd.DatetimeIndex(s.index), side="left")
        keep = pos < len(idx)
        if keep.any():
            add = pd.Series(s.to_numpy(dtype=float)[keep]).groupby(pos[keep]).sum()
            d.iloc[add.index.to_numpy(), d.columns.get_loc(sym)] = add.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log((close + d) / close.shift(1))
