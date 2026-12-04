"""Reading the read-only Toss answers the paper engine needs: current prices, 1-minute
candles, the day's price limits and stock warnings.

Anything unreadable raises `FeedError`; it must never look like "no data" (no price, no
warning). Prices are whole won (`int`): the candle DataFrame carries floats, which are
accepted only when they are exact whole numbers.
"""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal, InvalidOperation

import pandas as pd

from autotrade.app.paper.broker import Bar
from autotrade.app.paper.ledger import KST


class FeedError(ValueError):
    """A Toss answer the engine cannot trust."""


def won(value, name: str = "price") -> int:
    """A positive whole number of won from a decimal string, int or exact float."""
    if isinstance(value, bool) or value is None:
        raise FeedError(f"{name} is missing")
    try:
        d = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise FeedError(f"{name} is not a number") from None
    if not d.is_finite() or d <= 0 or d != d.to_integral_value():
        raise FeedError(f"{name} must be a positive whole number of won, got {value!r}")
    return int(d)


def prices(answer, symbols) -> dict[str, int]:
    """symbol -> last price for the symbols in `answer` (`get_prices`). A symbol whose price
    is missing or unreadable is left out (the caller treats it as no quote)."""
    if not isinstance(answer, list):
        raise FeedError("prices answer is not a list")
    out: dict[str, int] = {}
    wanted = set(symbols)
    for item in answer:
        if not isinstance(item, dict) or item.get("symbol") not in wanted:
            continue
        try:
            out[item["symbol"]] = won(item.get("lastPrice"), "lastPrice")
        except FeedError:
            continue
    return out


def bars(page) -> list[Bar]:
    """END-stamped bars of a `get_candles` page, oldest first. Bars not ending on a whole
    minute are skipped (never usable); a malformed bar raises."""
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
            out.append(Bar(end, won(row.open, "open"), won(row.high, "high"),
                           won(row.low, "low"), won(row.close, "close")))
        except (TypeError, ValueError) as e:
            raise FeedError(f"bad candle ending {end.isoformat()}: {e}") from None
    out.sort(key=lambda b: b.end)
    return out


def price_limits(answer, day: date) -> tuple[int, int] | None:
    """(lower, upper) from `get_price_limits` when the answer is dated `day` (KST); None when
    it is another day's (e.g. before the open) or carries no limits."""
    if not isinstance(answer, dict):
        raise FeedError("price limits answer is not an object")
    try:
        at = datetime.fromisoformat(answer["timestamp"])
    except (KeyError, TypeError, ValueError):
        raise FeedError("price limits answer has no readable time") from None
    if at.tzinfo is None or at.astimezone(KST).date() != day:
        return None
    lo, up = answer.get("lowerLimitPrice"), answer.get("upperLimitPrice")
    if lo is None or up is None:
        return None
    lo, up = won(lo, "lowerLimitPrice"), won(up, "upperLimitPrice")
    if lo > up:
        raise FeedError("lower price limit above the upper one")
    return lo, up


def warning_codes(answer) -> list[str]:
    """The `warningType` codes of `get_warnings` (empty list = no warning)."""
    if not isinstance(answer, list):
        raise FeedError("warnings answer is not a list")
    codes = []
    for item in answer:
        code = item.get("warningType") if isinstance(item, dict) else None
        if not isinstance(code, str) or not code:
            raise FeedError("unreadable warning")
        codes.append(code)
    return codes


__all__ = ["FeedError", "won", "prices", "bars", "price_limits", "warning_codes"]
