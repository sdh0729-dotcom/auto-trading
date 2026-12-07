"""What the order screen shows about a stock, from Toss's read-only answers: the change from
the previous close, today's open / high / low / volume, the limits, and the series to draw.
Unknown stays unknown (None): nothing is guessed or shown as zero."""
from __future__ import annotations

import math
from datetime import date
from typing import Callable

import pandas as pd

from autotrade.app.paper import feed
from autotrade.app.paper.ledger import KST

DAILY_SHOWN = 60
MINUTES_SHOWN = 200


def _int(value) -> int | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if math.isfinite(number) and number > 0 else None


def _table(page) -> pd.DataFrame | None:
    df = getattr(page, "df", None)
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None
    try:
        out = df.assign(_at=pd.to_datetime(df["timestamp"]).dt.tz_convert(KST))
    except (KeyError, TypeError, ValueError):
        return None
    return out.sort_values("_at")


def summarize(daily_page, minute_page, limits, price: int | None, today: date) -> dict:
    """{prev_close, change, rate, open, high, low, volume, upper, lower, daily, minute}."""
    out = {"prev_close": None, "change": None, "rate": None, "open": None, "high": None,
           "low": None, "volume": None, "upper": None, "lower": None, "daily": [],
           "minute": []}
    days = _table(daily_page)
    if days is not None:
        dates = days["_at"].dt.date
        before = days[dates < today]
        if len(before):
            out["prev_close"] = _int(before["close"].iloc[-1])
        now = days[dates == today]
        if len(now):
            row = now.iloc[-1]
            out.update(open=_int(row["open"]), high=_int(row["high"]), low=_int(row["low"]),
                       volume=_int(row["volume"]))
        out["daily"] = [(day, float(v)) for day, v in
                        zip(dates.tail(DAILY_SHOWN), days["close"].tail(DAILY_SHOWN))
                        if _int(v) is not None]
    if price is not None and out["prev_close"] is not None:
        out["change"] = price - out["prev_close"]
        out["rate"] = out["change"] / out["prev_close"]
    minutes = _table(minute_page)
    if minutes is not None:
        minutes = minutes[minutes["_at"].dt.date == today].tail(MINUTES_SHOWN)
        out["minute"] = [(at.strftime("%H:%M"), float(v)) for at, v in
                         zip(minutes["_at"], minutes["close"]) if _int(v) is not None]
    if limits is not None:
        try:
            got = feed.price_limits(limits, today)
        except feed.FeedError:
            got = None
        if got is not None:
            out["lower"], out["upper"] = got
    return out


MOST_SHARES = 999_999           # what one order may hold (the form's six digits)


def quantity_for(total: Callable[[int], int | float], amount: int, cap: int = MOST_SHARES) -> int:
    """The largest quantity (at most `cap`) whose `total(quantity)` (commission included) is
    at most `amount`; 0 when not even one share fits."""
    if amount <= 0 or total(1) > amount:
        return 0
    low, high = 1, cap + 1                  # total(low) fits; total(high) is not tried
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if total(mid) <= amount else (low, mid)
    return low
