"""1-minute candles of one day and the plain numbers the day-trade accounts read from them.

A candle is stamped with its END (09:01 = the minute 09:00:00-09:00:59). Anything unreadable
raises `FeedError`; it must never look like "no data".
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal

import pandas as pd

from autotrade.app.paper.feed import FeedError, won
from autotrade.app.paper.ledger import KST

OPEN = time(9, 0)


@dataclass(frozen=True)
class Candle:
    end: datetime
    open: int
    high: int
    low: int
    close: int
    volume: int


def candles(page) -> list[Candle]:
    df = getattr(page, "df", None)
    if not isinstance(df, pd.DataFrame):
        raise FeedError("candle page has no table")
    out = []
    for row in df.itertuples(index=False):
        ts = pd.Timestamp(row.timestamp)
        if ts.tzinfo is None:
            raise FeedError("candle time has no zone")
        end = ts.to_pydatetime().astimezone(KST)
        if end.second or end.microsecond:
            continue
        try:
            vol = Decimal(str(row.volume))
            if vol < 0 or vol != vol.to_integral_value():
                raise FeedError("bad volume")
            out.append(Candle(end, won(row.open, "open"), won(row.high, "high"),
                              won(row.low, "low"), won(row.close, "close"), int(vol)))
        except (TypeError, ValueError, ArithmeticError) as e:
            raise FeedError(f"bad candle ending {end.isoformat()}: {e}") from None
    out.sort(key=lambda b: b.end)
    return out


def day_candles(client, symbol: str, day: date) -> list[Candle]:
    """Every candle of `day` (from the 09:01 one), oldest first, read page by page."""
    start = datetime.combine(day, OPEN, tzinfo=KST)
    got: dict[datetime, Candle] = {}
    before = None
    for _ in range(10):                                  # a session is ~390 candles
        pg = client.get_candles(symbol, "1m", before=before, count=200)
        rows = candles(pg)
        for b in rows:
            if b.end.date() == day and b.end > start:
                got[b.end] = b
        older = bool(rows) and rows[0].end <= start
        nxt = getattr(pg, "next_before", None)
        if older or nxt is None or not rows:
            break
        before = nxt
    return [got[k] for k in sorted(got)]


def vwap(cs: list[Candle]) -> Decimal | None:
    vol = sum(b.volume for b in cs)
    if vol <= 0:
        return None
    total = sum((Decimal(b.high + b.low + b.close) / 3) * b.volume for b in cs)
    return total / vol


def opening_high(cs: list[Candle], minutes: int = 15, opened: time = OPEN) -> int | None:
    """Highest high of the first `minutes` minutes after `opened` (the session's open, which
    is not always 09:00). A minute without a trade has no candle; that is not "no data"."""
    if not cs:
        return None
    start = datetime.combine(cs[0].end.date(), opened, tzinfo=cs[0].end.tzinfo)
    end = start + timedelta(minutes=minutes)
    if cs[-1].end < end:
        return None                 # the window is not over yet
    first = [b for b in cs if start < b.end <= end]
    return max(b.high for b in first) if first else None


def cum_volume(cs: list[Candle]) -> int:
    return sum(b.volume for b in cs)


def low_since_open(cs: list[Candle]) -> int | None:
    return min((b.low for b in cs), default=None)


def day_open(cs: list[Candle]) -> int | None:
    return cs[0].open if cs else None
