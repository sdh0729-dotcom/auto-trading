"""Dividend cache (yfinance, one parquet per symbol) and daily log total returns."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from autotrade.config import env_path
from autotrade.data.store import write_parquet_atomic

# Symbols whose fetch failed in this process. Module-level; call reset_missing() to clear
# (tests do this). Fetch failures are not cached, so a later call retries them.
_MISSING: set[str] = set()
# Symbols whose fetch succeeded but returned nothing (never paid, or yfinance gave an empty
# Series on a bad / delisted ticker or a network error). Not cached, so every run retries.
_NO_HISTORY: set[str] = set()
log = logging.getLogger(__name__)


def cache_dir() -> Path:
    return env_path("AUTOTRADE_ALLOC_CACHE", Path.home() / ".cache" / "autotrade-alloc")


def reset_missing() -> None:
    _MISSING.clear()
    _NO_HISTORY.clear()


def missing_dividends() -> list[str]:
    """Symbols whose dividend fetch failed in this process (sorted)."""
    return sorted(_MISSING)


def no_dividend_history() -> list[str]:
    """Symbols whose fetch returned an empty Series in this process (sorted): either they
    never paid or yfinance failed silently. Not cached."""
    return sorted(_NO_HISTORY)


def yf_symbol(sym: str) -> str:
    """Class-share notation: yfinance spells BRK.B as BRK-B."""
    return sym.replace(".", "-")


def _fetch_dividends(sym: str) -> pd.Series:
    try:
        import yfinance  # lazy: optional `alloc` extra
    except ImportError as e:
        raise ImportError("yfinance is not installed: install the alloc extra "
                          "(`uv sync --extra alloc`)") from e
    return yfinance.Ticker(yf_symbol(sym)).dividends


def _normalize(s: pd.Series) -> pd.Series:
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out = pd.Series(s.to_numpy(dtype=float), index=idx.normalize(), name="dividend")
    return out.groupby(level=0).sum().sort_index()


def load_dividends(symbols: list[str], refresh: bool = False,
                   directory: Path | None = None) -> dict[str, pd.Series]:
    """ex-date -> cash amount per symbol. Non-empty results are cached. A raised fetch gives
    an empty Series and is recorded in missing_dividends(); an empty-but-successful fetch is
    NOT cached and is recorded in no_dividend_history() (yfinance returns an empty Series on
    network errors and bad tickers too). A missing yfinance (ImportError) propagates.
    directory: the cache to read and write (default cache_dir()); the Yahoo reproduction
    path keeps its own."""
    out: dict[str, pd.Series] = {}
    for sym in symbols:
        path = (directory or cache_dir()) / f"{sym}.parquet"
        if path.exists() and not refresh:
            out[sym] = pd.read_parquet(path)["dividend"]
            continue
        try:
            s = _normalize(_fetch_dividends(sym))
        except ImportError:
            raise
        except Exception as e:
            log.warning("dividend fetch failed for %s: %r", sym, e)
            _MISSING.add(sym)
            _NO_HISTORY.discard(sym)
            out[sym] = pd.Series(dtype=float, name="dividend")
            continue
        _MISSING.discard(sym)
        if s.empty:
            _NO_HISTORY.add(sym)
            out[sym] = s
            continue
        _NO_HISTORY.discard(sym)
        write_parquet_atomic(s.to_frame("dividend"), path)
        out[sym] = s
    return out


def forward_cache_dir() -> Path:
    return cache_dir() / "forward"


def load_forward_dividends(symbols: list[str]) -> dict[str, pd.Series]:
    """The forward test's dividend histories. The shared cache (the input of validate
    re-runs and of the verify --final preflight) is only read, never written: each symbol
    has its own copy under forward_cache_dir(), seeded from the shared cache. Every call
    refetches; only ex-dates after the last cached one are appended, so cached history never
    changes (restated, removed or back-dated entries are ignored). A symbol cached nowhere
    takes the whole fetched history. A fetch that raises, or comes back empty for a cached
    symbol, keeps the cache and records the symbol in missing_dividends(). A missing
    yfinance (ImportError) propagates."""
    out: dict[str, pd.Series] = {}
    for sym in symbols:
        path = forward_cache_dir() / f"{sym}.parquet"
        source = path if path.exists() else cache_dir() / f"{sym}.parquet"
        old = pd.read_parquet(source)["dividend"] if source.exists() else None
        try:
            new = _normalize(_fetch_dividends(sym))
        except ImportError:
            raise
        except Exception as e:
            log.warning("dividend fetch failed for %s: %r", sym, e)
            new = None
        if new is None or (new.empty and old is not None):
            _MISSING.add(sym)
            _NO_HISTORY.discard(sym)
            merged = old
        else:
            _MISSING.discard(sym)
            if new.empty:
                _NO_HISTORY.add(sym)
                merged = None
            else:
                _NO_HISTORY.discard(sym)
                merged = new if old is None else pd.concat(
                    [old, new[new.index > old.index.max()]]).rename("dividend")
        if merged is None:
            out[sym] = pd.Series(dtype=float, name="dividend")
            continue
        if source != path or not merged.index.equals(old.index):    # seed or append
            write_parquet_atomic(merged.to_frame("dividend"), path)
        out[sym] = merged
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
