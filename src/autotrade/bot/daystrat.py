"""The entry rules of the day-trade accounts d1-d4 as plain functions (no I/O).

Numbers are fixed before any result is seen; they are not tuned afterwards.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta
from decimal import Decimal

import pandas as pd

from autotrade.bot.intraday import (Candle, cum_volume, day_open, low_since_open,
                                    opening_high, vwap)

D1_WINDOW = (time(9, 15), time(11, 0))
D2_WINDOW = (time(9, 10), time(11, 30))
D3_WINDOW = (time(9, 5), time(10, 30))
D4_WINDOW = (time(9, 1), time(9, 30))
NO_BUY_AFTER = time(11, 30)         # all trading is over before noon

D1_VOL_SHARE = Decimal("0.10")
D2_STRONG = Decimal("0.03")
D2_NEAR = Decimal("0.003")
D2_BREAK = Decimal("0.005")
D2_GAP = (Decimal("-0.02"), Decimal("0.05"))
D3_FALL = Decimal("-0.05")
D3_REBOUND = Decimal("0.01")
D3_TOP = 100
D3_LOOK = 20
D4_MAX_GAP = Decimal("0.05")


def shifted(window: tuple[time, time], opened: time) -> tuple[time, time]:
    """A 09:00-based window moved to a session that opens at `opened` (e.g. 10:00)."""
    shift = timedelta(hours=opened.hour - 9, minutes=opened.minute)
    base = datetime(2000, 1, 1)
    return tuple((base + timedelta(hours=t.hour, minutes=t.minute) + shift).time()
                 for t in window)


def d1_signal(cs: list[Candle], price: int, avg_daily_volume: float,
              opened: time = time(9, 0)) -> bool:
    """Above the first-15-minute high, after it, with at least 10% of the usual day's volume."""
    high = opening_high(cs, 15, opened)
    if high is None or not cs or cs[-1].end.time() <= shifted((time(9, 15), time(9, 15)), opened)[0]:
        return False
    return price > high and cum_volume(cs) >= Decimal(str(avg_daily_volume)) * D1_VOL_SHARE


def _gap(day_open_: int, prev_close: int) -> Decimal:
    return Decimal(day_open_) / Decimal(prev_close) - 1


def d2_gap_ok(day_open_: int, prev_close: int) -> bool:
    return D2_GAP[0] <= _gap(day_open_, prev_close) <= D2_GAP[1]


def d4_gap_ok(day_open_: int, prev_close: int) -> bool:
    return _gap(day_open_, prev_close) <= D4_MAX_GAP


def d2_state(cs: list[Candle], prev_close: int) -> str:
    """waiting (no +3% yet) / strong (up, not yet back near VWAP) / pulled (back within VWAP
    -0.5%..+0.3% after the surge) / buy (pulled earlier, now closing above VWAP +0.3%) /
    excluded (closed more than 0.5% below VWAP after the surge; stays out for the day)."""
    strong_at = None
    pulled = False
    state = "waiting"
    for i, bar in enumerate(cs):
        if strong_at is None and Decimal(bar.high) >= Decimal(prev_close) * (1 + D2_STRONG):
            strong_at = i
            state = "strong"
        v = vwap(cs[:i + 1])
        if strong_at is None or v is None:
            continue
        close = Decimal(bar.close)
        if close < v * (1 - D2_BREAK):
            return "excluded"
        if i == strong_at:
            continue
        if pulled and close > v * (1 + D2_NEAR):
            state = "buy"
            continue
        if close <= v * (1 + D2_NEAR):
            pulled = True
            state = "pulled"
        else:
            state = "pulled" if pulled else "strong"
    return state


def d3_candidates(close: pd.DataFrame, volume: pd.DataFrame, foreign: pd.DataFrame,
                  inst: pd.DataFrame, asof) -> list[str]:
    """Top-100 by 20-day average turnover that fell >=5% on `asof` while institutions and
    foreigners together net bought. Biggest turnover first."""
    idx = list(close.index)
    pos = idx.index(asof)
    if pos < D3_LOOK:
        return []
    turn = (close * volume).iloc[pos - D3_LOOK + 1:pos + 1].mean()
    top = turn.dropna().sort_values(ascending=False).head(D3_TOP)
    out = []
    for sym in top.index:
        if sym not in foreign.columns or sym not in inst.columns:
            continue                # no flow data for this name (new codes, ETFs): cannot qualify
        c1, c0 = close.at[asof, sym], close.iloc[pos - 1][sym]
        net = foreign.at[asof, sym] + inst.at[asof, sym]
        if pd.isna(c1) or pd.isna(c0) or pd.isna(net) or c0 <= 0:
            continue
        if Decimal(str(c1 / c0 - 1)) <= D3_FALL and net > 0:
            out.append(str(sym))
    return out


def d3_signal(cs: list[Candle], price: int) -> bool:
    low, op = low_since_open(cs), day_open(cs)
    if low is None or op is None:
        return False
    return Decimal(price) >= Decimal(low) * (1 + D3_REBOUND) and price > op
