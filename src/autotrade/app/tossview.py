"""Toss values for the stock screens, behind short in-memory caches.

Uses the app's one Toss client and `stocks.TossCalls` (one call per key at a time, at most a few
under way, a page waits a limited time). Nothing here makes a client, logs a value, writes a
file or sends anything out: Toss data is for the user's own screen only. A call that fails gives
None and the screen says 시세를 받지 못했습니다 (never the reason, never another source).

Load design (the paper engine already asks Toss for prices every ~20 s): every value is cached
per key for CACHE_* seconds across all visitors, so any number of open pages and devices cost
at most one call per key per TTL: rankings 1 / 20 s, prices of one request 1 call (<= MAX_SYMBOLS
symbols) / 20 s, daily candles 1 per stock / 5 min. A page needs at most 1 + 1 + 1 calls."""
from __future__ import annotations

import logging
import threading
import time
from datetime import date
from decimal import Decimal
from typing import Callable

import pandas as pd

from autotrade.app import market, stocks
from autotrade.app.paper.ledger import KST

PRICE_TTL_S = 20.0
RANK_TTL_S = 20.0
CANDLE_TTL_S = 300.0
MAX_SYMBOLS = 30            # symbols asked for in one page's price call
CANDLES = 120               # daily bars asked for (the signal needs 60)
FAILED = "시세를 받지 못했습니다"
log = logging.getLogger(__name__)


class TossView:
    def __init__(self, calls: "stocks.TossCalls | None" = None,
                 now: Callable[[], float] = time.monotonic):
        self._calls = calls or stocks.TossCalls()
        self._now = now
        self._lock = threading.Lock()
        self._cache: dict[tuple, tuple[float, object]] = {}

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def _kept(self, key: tuple, ttl: float, read: Callable):
        """`read()` run through TossCalls, kept `ttl` seconds when it worked; None else."""
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None and self._now() - entry[0] < ttl:
                return entry[1]

        def work():
            value = read()
            if value is None:
                raise ValueError("no value")      # not kept: TossCalls logs only the type
            return value

        value = self._calls.run({key: work})[key]
        if value is not None:
            with self._lock:
                self._cache[key] = (self._now(), value)
        return value

    # ------------------------------------------------------------ rankings
    def volume_top(self, client, n: int = market.VOLUME_TOP) -> dict | None:
        """{"at": rankedAt or None, "rows": [{rank, symbol, name, price, rate, volume}]} of
        the most traded Korean stocks right now (Toss, market wide); None on any failure."""
        if client is None:
            return None

        def read():
            parsed = market.parse_ranking(
                client.get_rankings("MARKET_TRADING_VOLUME", "KR", "realtime",
                                    market.VOLUME_TOP))
            return None if parsed is None else {"at": parsed[0], "rows": parsed[1]}

        got = self._kept(("rank", "volume"), RANK_TTL_S, read)
        if got is None:
            return None
        rows = market.top_volume(got["rows"], n)
        for row in rows:
            stock = stocks.lookup(row["symbol"])
            row["name"] = stock["name"] if stock else row["symbol"]
        return {"at": got["at"], "rows": rows}

    # ------------------------------------------------------------ one stock
    def candles(self, client, symbol: str) -> pd.DataFrame | None:
        """Daily bars (KST date index; open high low close volume), oldest first; None when
        Toss did not answer or gave nothing usable."""
        if client is None or not stocks.SYMBOL_RE.fullmatch(symbol):
            return None

        def read():
            page = client.get_candles(symbol, "1d", count=CANDLES)
            df = getattr(page, "df", None)
            if not isinstance(df, pd.DataFrame) or df.empty:
                return None
            out = df.copy()
            out.index = pd.DatetimeIndex(pd.to_datetime(out["timestamp"])
                                         .dt.tz_convert(KST)).date
            out = out[["open", "high", "low", "close", "volume"]].astype(float)
            out = out[(out[["open", "high", "low", "close"]] > 0).all(axis=1)]
            return out.sort_index() if len(out) else None

        return self._kept(("candles", symbol), CANDLE_TTL_S, read)

    def prices(self, client, symbols: list[str]) -> dict[str, Decimal] | None:
        """symbol -> current price for at most MAX_SYMBOLS symbols (the rest are not asked
        for); None when Toss did not answer."""
        wanted = tuple(dict.fromkeys(s for s in symbols if stocks.SYMBOL_RE.fullmatch(s)))
        wanted = wanted[:MAX_SYMBOLS]
        if client is None or not wanted:
            return None if client is None else {}

        def read():
            found = {}
            for item in client.get_prices(list(wanted)):
                price = stocks._positive(item.get("lastPrice"))
                if price is not None and item.get("symbol") in wanted:
                    found[item["symbol"]] = price
            return found

        return self._kept(("prices", wanted), PRICE_TTL_S, read)

    def change(self, client, symbol: str, price: Decimal | None, today: date) -> dict | None:
        """{prev_close, change, rate} of `price` against the last daily close before `today`
        (both from Toss). None when either is unknown."""
        if price is None:
            return None
        days = self.candles(client, symbol)
        if days is None:
            return None
        before = days[[d < today for d in days.index]]
        if not len(before):
            return None
        prev = Decimal(str(before["close"].iloc[-1]))
        return {"prev_close": prev, "change": price - prev, "rate": (price - prev) / prev}

    def quote(self, client, symbol: str, today: date) -> dict | None:
        """{price, prev_close, change, rate}; None when the price is unknown (the change
        fields are None when the previous close is)."""
        price = (self.prices(client, [symbol]) or {}).get(symbol)
        if price is None:
            return None
        return {"price": price, "prev_close": None, "change": None, "rate": None,
                **(self.change(client, symbol, price, today) or {})}
