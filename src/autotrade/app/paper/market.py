"""Pure KR market rules for paper trading: tick rounding, protective exit prices and the
session clock. No I/O beyond loading the market config, no network, no order code.

Money is whole won: prices are `int`, inputs that may carry fractions (an average fill,
a percentage) are `Decimal`; floats never enter the arithmetic.

Pinned rules (plan "Pinned market rules"):
- Ticks come from the `config/markets/kr.yaml` tick table (upper bound exclusive), walking
  across band boundaries. A product other than stock / etf uses the stock table.
- Take-profit trigger = avg × (1 + take) rounded DOWN to a tick; stop trigger = avg × (1 − stop)
  rounded UP (both toward the entry). Take-profit order price = its trigger; stop order price
  = 5 ticks below the stop trigger, not below the day's lower price limit (and never above
  the trigger).
- Register only when take trigger > current price > stop trigger.
- Session: XKRX regular session plus `session_overrides`; continuous trading ends at the
  closing-auction start (10 minutes before the close), then the closing auction to the close.

Auction bars: 1-minute candles are stamped at the bar END. Per the Toss FAQ
(docs/toss/faq.md), the closing-auction print (15:30) lands in the 15:31 bar for symbols that
trade on NXT, but in the 15:30 bar for symbols that do not (that bar also absorbs the
after-hours closing-price trades up to 16:00). So BOTH the bar ending at the close and the bar
ending one minute after it are auction bars (15:30 and 15:31; 16:30 and 16:31 on an override
day); bars ending in (continuous_end, close) are zero-volume filler and stay unused. Callers
must not evaluate take-profit on an auction bar (Task 4); a stop may trigger there.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation
from functools import lru_cache
from typing import Literal
from zoneinfo import ZoneInfo

import pandas as pd

from autotrade.config import MarketConfig, load_market_raw

KST = ZoneInfo("Asia/Seoul")
STOP_TICKS = 5
PRODUCTS = ("stock", "etf")

Direction = Literal["down", "up"]
Phase = Literal["closed", "continuous", "auction"]


# --- ticks -------------------------------------------------------------------

@lru_cache(maxsize=1)
def _tick_tables() -> dict[str, tuple[tuple[Decimal | None, int], ...]]:
    """kr.yaml tick table as (upper bound or None for infinity, tick) with exact numbers."""
    mc = load_market_raw("kr")
    if not mc.tick_table:
        raise ValueError("kr config has no tick table")
    out = {}
    for product, rows in mc.tick_table.items():
        table = []
        for upper, tick in rows:
            if tick != int(tick) or tick <= 0:
                raise ValueError(f"kr {product} tick {tick} is not a whole won")
            bound = None if upper == float("inf") else Decimal(int(upper))
            if bound is not None and bound != Decimal(str(upper)):
                raise ValueError(f"kr {product} band bound {upper} is not a whole won")
            table.append((bound, int(tick)))
        if table[-1][0] is not None:
            raise ValueError(f"kr {product} tick table must end with an infinite bound")
        out[product] = tuple(table)
    return out


def _num(value, name: str) -> Decimal:
    """An exact Decimal from a Decimal, int or numeric str. Floats (binary error: Decimal(0.03)
    is 0.02999...) and bools are refused with TypeError."""
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be Decimal, int or str, got {type(value).__name__}")
    try:
        return Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a number") from None


def _lower_limit(value, product: str) -> int:
    """The day's lower price limit (int, or a str of digits as Toss sends it) rounded UP to a
    valid tick, so a clamped stop price is never below the real limit."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise TypeError(f"lower_limit must be int or str, got {type(value).__name__}")
    if isinstance(value, str) and not (value.isascii() and value.isdigit()):
        raise ValueError("lower_limit must be a whole number of won")
    limit = Decimal(value)
    if limit <= 0:
        raise ValueError("lower_limit must be positive")
    return round_to_tick(limit, product, "up")


def _product(product: str) -> str:
    return product if product in PRODUCTS else "stock"


def tick_table(product: str) -> list[tuple[int | None, int]]:
    """(upper bound or None, tick) of each price band, lowest first."""
    return [(None if upper is None else int(upper), tick)
            for upper, tick in _tick_tables()[_product(product)]]


def tick_size(price: Decimal, product: str) -> int:
    """Tick (whole won) at `price` for `product` (unknown product -> stock table)."""
    for upper, tick in _tick_tables()[_product(product)]:
        if upper is None or price < upper:
            return tick
    raise AssertionError("unreachable")


def _is_tick(price: int, product: str) -> bool:
    return price >= 1 and price % tick_size(Decimal(price), product) == 0


def round_to_tick(price: Decimal, product: str, direction: Direction) -> int:
    """`price` rounded down or up to a valid tick price of its band. Every band bound is a
    multiple of the next band's tick, so rounding up to a bound stays valid."""
    price = _num(price, "price")
    if not price.is_finite() or price <= 0:
        raise ValueError(f"price must be positive, got {price}")
    if direction not in ("down", "up"):
        raise ValueError(f"direction must be 'down' or 'up', got {direction!r}")
    tick = tick_size(price, product)
    mode = ROUND_FLOOR if direction == "down" else ROUND_CEILING
    out = int((price / tick).to_integral_value(rounding=mode)) * tick
    if not _is_tick(out, product):
        raise ValueError(f"tick table gives no valid price near {price}")
    return out


def ticks_below(price: int, n: int, product: str) -> int:
    """The valid price `n` ticks below `price`; each step uses the tick of the price just
    below, so 20,000 steps to 19,990 (stock), not 19,950."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if not _is_tick(price, product):
        raise ValueError(f"{price} is not a valid {_product(product)} tick price")
    p = price
    for _ in range(n):
        p -= tick_size(Decimal(p - 1), product)
        if p < 1:
            raise ValueError(f"{n} ticks below {price} is below the minimum price")
    return p


# --- protective exits ----------------------------------------------------------

@dataclass(frozen=True)
class Protection:
    take_trigger: int
    take_price: int
    stop_trigger: int
    stop_price: int


def protection_prices(avg: Decimal, product: str, stop: Decimal, take: Decimal,
                      lower_limit: int | None) -> Protection:
    """Take-profit / stop prices for an average fill `avg` (fractions `stop`, `take`,
    e.g. Decimal("0.03") and Decimal("0.06"))."""
    avg, stop, take = _num(avg, "avg"), _num(stop, "stop"), _num(take, "take")
    if not avg.is_finite() or avg <= 0:
        raise ValueError(f"average fill must be positive, got {avg}")
    if not (0 < stop < 1):
        raise ValueError(f"stop must be in (0, 1), got {stop}")
    if not (take > 0) or not take.is_finite():
        raise ValueError(f"take must be positive, got {take}")
    take_trigger = round_to_tick(avg * (1 + take), product, "down")
    stop_trigger = round_to_tick(avg * (1 - stop), product, "up")
    if not take_trigger > avg > stop_trigger:
        raise ValueError(f"triggers collapse onto the entry at {avg}: take {take_trigger}, "
                         f"stop {stop_trigger}")
    stop_price = ticks_below(stop_trigger, STOP_TICKS, product)
    if lower_limit is not None:
        # not below the day's lower limit; never above the trigger (a lower limit above the
        # trigger means the stop cannot be reached today; the order stays at the trigger)
        stop_price = min(max(stop_price, _lower_limit(lower_limit, product)), stop_trigger)
    return Protection(take_trigger, take_trigger, stop_trigger, stop_price)


def can_register(p: Protection, current: int) -> bool:
    """OCO condition: take trigger > current price > stop trigger (strict)."""
    return p.take_trigger > current > p.stop_trigger


# --- session clock -------------------------------------------------------------

@dataclass(frozen=True)
class Day:
    open: datetime
    continuous_end: datetime
    close: datetime


def _kst(at: datetime) -> datetime:
    if at.tzinfo is None or at.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return at.astimezone(KST)


class KrSession:
    """KRX regular sessions (exchange_calendars XKRX + kr.yaml `session_overrides`, via
    data/sessions.py). Times are KST-aware. Phases are half-open: continuous [open,
    continuous_end), auction [continuous_end, close), closed otherwise (the close itself is
    closed: DAY orders have expired)."""

    def __init__(self, mc: MarketConfig | None = None):
        self._mc = mc if mc is not None else load_market_raw("kr")
        if self._mc.market != "kr":
            raise ValueError("KrSession needs the kr market config")
        self._days: dict[date, Day | None] = {}

    def for_day(self, day: date) -> Day | None:
        if day not in self._days:
            from autotrade.data.sessions import sessions
            tab = sessions("kr", day, day, self._mc)
            if not len(tab):
                self._days[day] = None
            else:
                row = tab.iloc[0]
                if pd.isna(row["auction"]):
                    raise ValueError("kr config has no closing auction")
                self._days[day] = Day(row["open"].to_pydatetime().astimezone(KST),
                                      row["auction"].to_pydatetime().astimezone(KST),
                                      row["close"].to_pydatetime().astimezone(KST))
        return self._days[day]

    def phase(self, at: datetime) -> Phase:
        at = _kst(at)
        d = self.for_day(at.date())
        if d is None:
            return "closed"
        if d.open <= at < d.continuous_end:
            return "continuous"
        if d.continuous_end <= at < d.close:
            return "auction"
        return "closed"

    def usable_bar(self, end: datetime) -> Literal["continuous", "auction"] | None:
        """Which use an END-stamped 1-minute bar has: bars ending in (open, continuous_end]
        are continuous trading; the bars ending at the close and one minute after it may carry
        the closing-auction print (non-NXT vs NXT symbols, Toss FAQ) and are "auction" (no
        take-profit evaluation there); anything else (bar ending at the open, auction-period
        filler bars, NXT hours) is unused."""
        end = _kst(end)
        if end.second or end.microsecond:
            raise ValueError("bar end must be on a whole minute")
        d = self.for_day(end.date())
        if d is None:
            return None
        if d.open < end <= d.continuous_end:
            return "continuous"
        if end == d.close or end == d.close + timedelta(minutes=1):
            return "auction"
        return None
