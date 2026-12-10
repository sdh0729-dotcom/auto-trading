"""Pure helpers for the market lists: no file, no network, no clock of their own.

The rows come from Toss's ranking answer (`TossClient.get_rankings`); Toss prices are for
the user's own screen only (never logged, committed or sent to an LLM)."""
from __future__ import annotations

import math
import re
from datetime import datetime, time
from decimal import Decimal, InvalidOperation

VOLUME_TOP = 100
SYMBOL_RE = re.compile(r"[0-9A-Z]{6}")
OPEN_AT, CLOSE_AT = time(9, 0), time(15, 30)


def top_volume(rows: list[dict], n: int = VOLUME_TOP) -> list[dict]:
    """The `n` rows with the most shares traded (`volume`), biggest first, ties by symbol.
    A row whose volume is missing, not a number or not above zero is left out: a stock
    that did not trade is not "ranked". Each result carries its `rank` (1-based)."""
    usable = [r for r in rows
              if isinstance(r.get("volume"), (int, float)) and not isinstance(r.get("volume"), bool)
              and math.isfinite(r["volume"]) and r["volume"] > 0]
    usable.sort(key=lambda r: (-r["volume"], r["symbol"]))
    return [{**r, "rank": i} for i, r in enumerate(usable[:max(n, 0)], 1)]


def _decimal(value) -> Decimal | None:
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def parse_ranking(answer) -> tuple[datetime | None, list[dict]] | None:
    """(rankedAt, rows) of a `get_rankings` answer; rows are {symbol, price, rate, volume}
    with price a positive Decimal or None, rate a fraction (0.01 = +1%) or None, volume a
    positive float. None when the answer is not a ranking at all (so a failure never looks
    like "nobody traded"). A row without a valid symbol or volume is left out."""
    if not isinstance(answer, dict) or not isinstance(answer.get("rankings"), list):
        return None
    at = None
    if isinstance(answer.get("rankedAt"), str):
        try:
            at = datetime.fromisoformat(answer["rankedAt"])
        except ValueError:
            at = None
    rows = []
    for item in answer["rankings"]:
        if not isinstance(item, dict) or not isinstance(item.get("symbol"), str) \
                or not SYMBOL_RE.fullmatch(item["symbol"]):
            continue
        price = item.get("price") if isinstance(item.get("price"), dict) else {}
        last, rate, volume = (_decimal(price.get("lastPrice")), _decimal(price.get("changeRate")),
                              _decimal(item.get("tradingVolume")))
        if volume is None or volume <= 0:
            continue
        rows.append({"symbol": item["symbol"], "volume": float(volume),
                     "price": last if last is not None and last > 0 else None, "rate": rate})
    return at, rows


def session_note(now: datetime) -> str:
    """What the screen says about how fresh a Toss value is. Holidays are not known here,
    so outside weekday trading hours it says "last value" without claiming a reason."""
    if now.weekday() < 5 and OPEN_AT <= now.time() <= CLOSE_AT:
        return "장중 · 20초마다 새로 받는 값입니다"
    return "장 마감 또는 휴장 · 마지막으로 받은 값입니다"


def regular_session_bars(df, now: datetime):
    """`df` (daily candles, oldest first, indexed by KST date) without today's bar while the
    session is still open or has just closed: that bar is not final, and a signal must only
    use days that are over."""
    if df is None or len(df) == 0:
        return df
    final = now.time() > time(15, 40) or now.weekday() >= 5
    return df if final else df[[d != now.date() for d in df.index]]
