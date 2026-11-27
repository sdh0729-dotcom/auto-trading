"""Event helpers of the disclosure-driven day-trade families.

All return (day, symbol) keys named `DAY_SYMBOL` and raise ValueError when `daily.events` is
None (`events._events`). `day` is a trading day of `daily.close.index`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from autotrade.disclosure.events import FRAME_COLUMNS, _events
from autotrade.rules.daytrade.base import DAY_SYMBOL
from autotrade.types import Panel


def _keys(days, symbols) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([pd.DatetimeIndex(days), pd.Index(symbols, dtype=object)],
                                     names=DAY_SYMBOL)


def _selected(daily: Panel, bundle: str) -> pd.DataFrame:
    if bundle not in FRAME_COLUMNS:
        raise ValueError(f"bundle must be one of {FRAME_COLUMNS}, got {bundle!r}")
    ev = _events(daily)
    return ev[ev[bundle].astype(bool) & ev["size_ok"].astype(bool)]


def open_pairs(daily: Panel, bundle: str) -> pd.MultiIndex:
    """(day, symbol) where a `bundle` event with size_ok has its signal date on the daily row
    before `day` (an event on the last row has no next day and is dropped). Sorted, unique."""
    ev = _selected(daily, bundle)
    idx = daily.close.index
    r = idx.get_indexer(pd.DatetimeIndex(ev["signal_date"])) + 1
    ok = (r >= 1) & (r < len(idx))
    pairs = pd.DataFrame({"day": idx[r[ok]], "symbol": ev["symbol"].to_numpy(dtype=object)[ok]})
    pairs = pairs.drop_duplicates().sort_values(DAY_SYMBOL, kind="mergesort")
    return _keys(pairs["day"], pairs["symbol"])


def intraday_times(daily: Panel, bundle: str) -> pd.Series:
    """Earliest `accepted_at` (UTC) per (day, symbol) among `bundle` size_ok events with a
    known acceptance time whose signal date is `day`. Session filtering is the rule's job."""
    ev = _selected(daily, bundle)
    ev = ev[ev["accepted_at"].notna()]
    ts = pd.to_datetime(ev["accepted_at"], utc=True).groupby(
        [pd.DatetimeIndex(ev["signal_date"]), ev["symbol"].to_numpy(dtype=object)]).min()
    ts.index = ts.index.set_names(DAY_SYMBOL)
    ts.name = "accepted_at"
    return ts.sort_index()


def negative_blocked(daily: Panel, lookback: int = 2) -> pd.MultiIndex:
    """(day, symbol) for every day with a direction -1 event whose signal date lies in the
    `lookback` rows strictly before `day` (rows d-lookback .. d-1)."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    ev = _events(daily)
    ev = ev[ev["direction"] == -1]
    idx = daily.close.index
    r = idx.get_indexer(pd.DatetimeIndex(ev["signal_date"]))
    sym = ev["symbol"].to_numpy(dtype=object)
    ok = r >= 0
    rows, syms = [], []
    for k in range(1, lookback + 1):
        t = r[ok] + k
        keep = t < len(idx)
        rows.append(t[keep])
        syms.append(sym[ok][keep])
    pairs = pd.DataFrame({"day": idx[np.concatenate(rows)] if rows else idx[:0],
                          "symbol": np.concatenate(syms) if syms else np.array([], dtype=object)})
    pairs = pairs.drop_duplicates().sort_values(DAY_SYMBOL, kind="mergesort")
    return _keys(pairs["day"], pairs["symbol"])
