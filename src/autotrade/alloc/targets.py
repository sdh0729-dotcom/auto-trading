"""Weekly anchors, the 5-day realized-vol target, and no-look-ahead features."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from autotrade.types import Panel

ANN = 252
FEATURE_COLUMNS = ["rv1", "rv5", "rv22", "parkinson22", "gk22", "mkt_rv22", "mkt_ret63"]


def weekly_anchors(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last index date of each ISO calendar week present in the index."""
    idx = pd.DatetimeIndex(index).sort_values()
    iso = idx.isocalendar()
    key = iso["year"].astype(int) * 100 + iso["week"].astype(int)
    last = pd.Series(idx, index=idx).groupby(key.to_numpy()).max()
    return pd.DatetimeIndex(last.to_numpy(), name=idx.name)


def forward_rv(r: pd.DataFrame, anchors, h: int = 5) -> pd.DataFrame:
    """sqrt(252/h * sum r_{t+1..t+h}^2) at each anchor; NaN if any is NaN or data runs out."""
    fwd = (r ** 2).rolling(h, min_periods=h).sum().shift(-h)
    y = np.sqrt(ANN / h * fwd)
    return y.reindex(pd.DatetimeIndex(anchors))


def label_end(index: pd.DatetimeIndex, anchors, h: int) -> pd.Series:
    """Date of each anchor's h-th following row; NaT if beyond the data."""
    anchors = pd.DatetimeIndex(anchors)
    ai = index.get_indexer(anchors)
    pos = ai + h
    ok = (ai >= 0) & (pos < len(index))
    vals = pd.Series(pd.NaT, index=anchors, name="label_end", dtype="datetime64[ns]")
    vals[ok] = index[pos[ok]]
    return vals


def purge(anchors, index: pd.DatetimeIndex, end: date, h: int) -> pd.DatetimeIndex:
    """Keep anchors whose label window ends on or before `end`."""
    anchors = pd.DatetimeIndex(anchors)
    le = label_end(index, anchors, h)
    keep = le.notna() & (le <= pd.Timestamp(end))
    return anchors[keep.to_numpy()]


def features(r: pd.DataFrame, panel: Panel, anchors, market_symbol: str = "SPY") -> pd.DataFrame:
    """Long frame (anchor, symbol) of annualized vol features using rows <= anchor only."""
    anchors = pd.DatetimeIndex(anchors)
    cols = list(r.columns)
    sq = r ** 2
    rv5 = np.sqrt(ANN * sq.rolling(5, min_periods=5).mean())
    rv22 = np.sqrt(ANN * sq.rolling(22, min_periods=22).mean())

    o, h_, l_, c = (getattr(panel, k).reindex(index=r.index, columns=cols)
                    for k in ("open", "high", "low", "close"))
    hl = np.log(h_ / l_)
    co = np.log(c / o)
    park = hl ** 2 / (4 * np.log(2))
    gk = 0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2
    park22 = np.sqrt(ANN * park.rolling(22, min_periods=22).mean())
    gk22 = np.sqrt(ANN * gk.rolling(22, min_periods=22).mean())

    parts = {"rv1": np.sqrt(ANN) * r.abs(), "rv5": rv5, "rv22": rv22,
             "parkinson22": park22, "gk22": gk22}
    out = _long(parts, anchors)
    if market_symbol in cols:
        mrv = rv22[market_symbol].reindex(anchors)
        mret = r[market_symbol].rolling(63, min_periods=63).sum().reindex(anchors)
    else:
        mrv = mret = pd.Series(np.nan, index=anchors)
    anc = out.index.get_level_values("anchor")
    out["mkt_rv22"] = mrv.reindex(anc).to_numpy()
    out["mkt_ret63"] = mret.reindex(anc).to_numpy()
    return out[FEATURE_COLUMNS]


def _long(parts: dict[str, pd.DataFrame], anchors: pd.DatetimeIndex) -> pd.DataFrame:
    cols = []
    for k, df in parts.items():
        s = df.reindex(anchors)
        s.index.name = "anchor"
        s.columns.name = "symbol"
        cols.append(s.stack(future_stack=True).rename(k))
    return pd.concat(cols, axis=1)
