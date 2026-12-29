"""What the stocks pages show: stored Korean stock data, and current values from Toss.

Stored data (names, daily closes, filings) always renders. A Toss value that could not be
obtained in time is None (shown as 확인 불가), never 0."""
from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import Counter
from concurrent.futures import Future
from datetime import datetime
from decimal import Decimal
from typing import Callable, Hashable

import pandas as pd

from autotrade.app.account import _dec
from autotrade.data.store import data_root, load_bars, load_meta
from autotrade.disclosure.store import load_filings

SYMBOL_RE = re.compile(r"[0-9A-Z]{6}")
MAX_QUERY = 40
CHART_BARS = 250
FILINGS_SHOWN = 20
CACHE_S = 600.0
INDICES = ("KOSPI", "KOSDAQ")
BOARDS = ("KOSPI", "KOSDAQ")
TOP_N = 100
RANK_SHOWN = 50
SHARES_S = 86400.0              # share counts change rarely
WARNING_LABELS = {"LIQUIDATION_TRADING": "정리매매", "OVERHEATED": "단기과열",
                  "INVESTMENT_WARNING": "투자경고", "INVESTMENT_RISK": "투자위험",
                  "STOCK_WARRANTS": "신주인수권"}
VI_LABEL = "변동성완화장치"      # every VI_* code
TOSS_WAIT_S = 12.0              # the longest a page waits for all of its Toss values
MAX_RUNNING = 6                 # Toss calls under way at once, over all pages
THREAD_NAME = "stocks-toss"
log = logging.getLogger(__name__)
_now = time.monotonic


# ---------------------------------------------------------------- stored data
_cache: dict[tuple, tuple[float, object]] = {}
_cache_lock = threading.Lock()


_toss_cache: dict[tuple, tuple[float, object]] = {}     # filled by Toss reader threads


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()
    _toss_cache.clear()
    _rankings.clear()


def _cached(name: str, read: Callable):
    """`read()`, kept for CACHE_S seconds per data root. None when it cannot be read; a
    failure is not kept."""
    key = (name, data_root())
    with _cache_lock:        # held while reading: a large file is read once, not per page
        entry = _cache.get(key)
        if entry is not None and _now() - entry[0] < CACHE_S:
            return entry[1]
        try:
            value = read()
        except Exception as e:
            log.warning("reading stored %s failed: %s", name, type(e).__name__)
            return None
        _cache[key] = (_now(), value)
        return value


def _text(value) -> str:
    return value if isinstance(value, str) else ""


def _read_stocks() -> dict[str, dict]:
    """symbol -> {symbol, name, delisted}, of the symbols a page can be opened for."""
    meta = load_meta("kr")
    out = {}
    for symbol, name, delisted in zip(meta.index, meta["name"], meta["delisted"]):
        symbol = str(symbol)
        if SYMBOL_RE.fullmatch(symbol):
            out[symbol] = {"symbol": symbol, "name": _text(name) or symbol,
                           "delisted": bool(pd.notna(delisted) and delisted)}
    return out


def search(q: str, limit: int = 30) -> list[dict] | None:
    """Korean stocks whose symbol starts with `q` or whose name contains it, ignoring case.
    Delisted ones come last; within each group symbol matches come first, then by symbol.
    None when the stored list cannot be read."""
    q = q.strip()[:MAX_QUERY]
    if not q:
        return []
    stocks = _cached("meta", _read_stocks)
    if stocks is None:
        return None
    code, name = q.upper(), q.casefold()
    found = [s for s in stocks.values()
             if s["symbol"].startswith(code) or name in s["name"].casefold()]
    # symbol matches first; among name matches the exact name, then names that start with
    # the query, then the rest
    found.sort(key=lambda s: (s["delisted"], not s["symbol"].startswith(code),
                              s["name"].casefold() != name,
                              not s["name"].casefold().startswith(name), s["symbol"]))
    return [dict(s) for s in found[:limit]]


def names() -> list[tuple[str, str]]:
    """(name, symbol) of the listed common shares, by name: what the search box offers as
    you type (an HTML datalist: no script). [] when the stored list cannot be read."""
    boards = _cached("boards", _read_boards)
    return [] if not boards else sorted(((s["name"], s["symbol"]) for s in boards.values()))


def lookup(symbol: str) -> dict | None:
    """{symbol, name, delisted} of a stored Korean stock, or None when it is unknown or the
    stored list cannot be read."""
    if not SYMBOL_RE.fullmatch(symbol):
        return None
    return (_cached("meta", _read_stocks) or {}).get(symbol)


def _closes(symbol: str) -> list[tuple] | None:
    """The last stored (date, close) pairs: [] without any, None when unreadable."""
    try:
        df = load_bars("kr", symbol)
        if df is None:
            return []
        closes = [(day.date(), float(value)) for day, value in df["close"].sort_index().items()]
    except Exception as e:
        log.warning("reading stored prices failed: %s", type(e).__name__)
        return None
    return [(d, v) for d, v in closes if math.isfinite(v) and v > 0][-CHART_BARS:]


def _filings(symbol: str) -> list[dict] | None:
    """The latest filings of `symbol`, newest first; None when they cannot be read."""
    stored = _cached("filings", lambda: load_filings("kr"))
    if stored is None:
        return None
    try:
        own = stored[stored["symbol"] == symbol]
        own = own.assign(_day=pd.to_datetime(own["filed_date"], errors="coerce"))
        own = own.sort_values(["_day", "filing_id"], ascending=False).head(FILINGS_SHOWN)
        return [{"filed_date": None if pd.isna(day) else day.date(), "filing_id": _text(fid),
                 "title": _text(title), "filer": _text(filer)}
                for day, fid, title, filer in zip(own["_day"], own["filing_id"], own["title"],
                                                  own["filer"])]
    except Exception as e:
        log.warning("reading stored filings failed: %s", type(e).__name__)
        return None


# ---------------------------------------------------------------- Toss
class TossCalls:
    """Runs Toss reads in background threads so that a page waits a limited time for them.

    One call per key is under way at once: a page that needs it joins it, and gives up
    when that call is `wait` seconds old. At most MAX_RUNNING calls are under way; beyond
    that a value is unknown at once. So a hanging Toss cannot pile up threads."""

    def __init__(self, wait: float | None = None):
        self._wait = TOSS_WAIT_S if wait is None else wait
        self._lock = threading.Lock()
        self._running: dict[Hashable, tuple[Future, float]] = {}   # result, deadline

    def run(self, calls: dict[Hashable, Callable]) -> dict:
        """key -> the result of its call, or None when it failed or took too long. The
        calls run side by side, so all of them together take at most `wait` seconds."""
        started = {key: self._start(key, call) for key, call in calls.items()}
        return {key: self._result(entry) for key, entry in started.items()}

    def _start(self, key: Hashable, call: Callable) -> tuple[Future, float] | None:
        with self._lock:
            entry = self._running.get(key)
            if entry is None and len(self._running) < MAX_RUNNING:
                entry = (Future(), time.monotonic() + self._wait)
                thread = threading.Thread(target=self._work, args=(key, call, entry[0]),
                                          daemon=True, name=THREAD_NAME)
                thread.start()
                self._running[key] = entry      # `_work` cannot remove it before this
            return entry

    def _work(self, key: Hashable, call: Callable, future: Future) -> None:
        result = None
        try:
            result = call()
        except Exception as e:
            # only the type: a message could carry request details
            log.warning("a Toss read failed: %s", type(e).__name__)
        finally:
            with self._lock:
                self._running.pop(key, None)
            future.set_result(result)

    @staticmethod
    def _result(entry: tuple[Future, float] | None):
        if entry is None:
            return None
        future, deadline = entry
        try:
            return future.result(timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError:
            return None


_default_calls = TossCalls()


def _positive(value) -> Decimal | None:
    number = _dec(value)
    return number if number is not None and number > 0 else None


def _read_price(client, symbol: str) -> dict | None:
    for item in client.get_prices([symbol]):
        if item.get("symbol") == symbol:
            price = _positive(item.get("lastPrice"))
            if price is None:
                return None
            try:
                at = datetime.fromisoformat(item["timestamp"])
            except (KeyError, TypeError, ValueError):
                at = None                      # only the time is lost
            return {"price": price, "currency": item.get("currency") or "KRW", "price_at": at}
    return None


def _read_warnings(client, symbol: str) -> list[str]:
    """Korean labels, each once. An unreadable answer raises: it must not look like
    "no warnings"."""
    answer = client.get_warnings(symbol)
    if not isinstance(answer, list):
        raise ValueError("unreadable warnings")
    labels = []
    for item in answer:
        code = item["warningType"]
        labels.append(VI_LABEL if code.startswith("VI_")
                      else WARNING_LABELS.get(code, f"기타 유의사항 ({code})"))
    return list(dict.fromkeys(labels))


def _read_indices(client) -> dict[str, Decimal | None]:
    return {item["symbol"]: _positive(item.get("lastPrice"))
            for item in client.get_indicator_prices(list(INDICES))}


def indices(client, calls: TossCalls | None = None) -> list[tuple[str, Decimal | None]]:
    """(name, current value or None) of KOSPI and KOSDAQ."""
    values = None
    if client is not None:
        calls = calls or _default_calls
        values = calls.run({"indices": lambda: _read_indices(client)})["indices"]
    return [(name, (values or {}).get(name)) for name in INDICES]


# ---------------------------------------------------------------- top by market cap
def _read_boards() -> dict[str, dict]:
    """symbol -> {symbol, name, board}: the listed common shares of KOSPI and KOSDAQ."""
    meta = load_meta("kr")
    out = {}
    for symbol, row in meta.iterrows():
        symbol = str(symbol)
        if (SYMBOL_RE.fullmatch(symbol) and row["market_board"] in BOARDS
                and row["security_type"] == "STOCK" and row["is_common_share"] == True  # noqa: E712
                and not (pd.notna(row["delisted"]) and row["delisted"])):
            out[symbol] = {"symbol": symbol, "name": _text(row["name"]) or symbol,
                           "board": row["market_board"]}
    return out


def _fresh(key: tuple, seconds: float, read: Callable):
    """`read()` kept for `seconds`; a call that raises keeps nothing. No lock is held while
    reading (TossCalls already runs one call per key at a time)."""
    entry = _toss_cache.get(key)
    if entry is not None and _now() - entry[0] < seconds:
        return entry[1]
    value = read()
    _toss_cache[key] = (_now(), value)
    return value


def _read_top(client, universe: dict[str, dict]) -> dict[str, list[dict]]:
    wanted = sorted(universe)

    def read_shares() -> dict[str, Decimal]:
        found = {item.get("symbol"): _positive(item.get("sharesOutstanding"))
                 for item in client.get_stocks(wanted)}
        if not any(found.values()):
            raise ValueError("no share counts")
        return found

    shares = _fresh(("shares", data_root()), SHARES_S, read_shares)
    rows: dict[str, list[dict]] = {board: [] for board in BOARDS}
    priced = 0
    for item in client.get_prices(wanted):
        stock = universe.get(item.get("symbol"))
        price = _positive(item.get("lastPrice"))
        count = shares.get(item.get("symbol"))
        priced += price is not None
        if stock is None or price is None or count is None:
            continue                       # unknown is left out, never ranked as zero
        rows[stock["board"]].append({**stock, "price": price, "cap": price * count})
    if not priced:
        raise ValueError("no prices")
    for board in BOARDS:
        rows[board].sort(key=lambda r: (-r["cap"], r["symbol"]))
        del rows[board][TOP_N:]
    return rows


def top(client, calls: TossCalls | None = None) -> dict[str, list[dict]] | None:
    """board -> the TOP_N largest by market cap (current price x shares), kept CACHE_S
    seconds. None when it cannot be obtained now."""
    universe = _cached("boards", _read_boards)
    if client is None or not universe:
        return None
    calls = calls or _default_calls
    key = ("top", data_root())
    return calls.run({key: lambda: _fresh(key, CACHE_S,
                                          lambda: _read_top(client, universe))})[key]


# ---------------------------------------------------------------- change and traded value
_rankings: dict = {}                        # data root -> (read at, value)
_ranking_now: set = set()
_ranking_lock = threading.Lock()


def read_rankings() -> dict | None:
    """From the stored daily bars of the listed common shares: {"date", "up", "down",
    "value"}, each at most RANK_SHOWN. The date is the latest one that at least half of
    the stocks end on (one newer file, or a collection half done, does not decide it); only
    stocks whose last bar is on it count. None without anything to rank."""
    try:
        universe = _read_boards()
    except Exception as e:
        log.warning("reading stored stocks failed: %s", type(e).__name__)
        return None
    rows = []
    for symbol, stock in universe.items():
        try:
            bars = load_bars("kr", symbol)
            if bars is None or len(bars) < 2:
                continue
            last = bars.sort_index().tail(2)
            (before, close), volume = last["close"].astype(float), float(last["volume"].iloc[-1])
        except Exception:                   # one unreadable file does not hide the others
            continue
        if not all(math.isfinite(v) for v in (before, close, volume)) or min(before, close) <= 0:
            continue
        rows.append({"symbol": symbol, "name": stock["name"], "day": last.index[-1].date(),
                     "close": close, "change": close / before - 1, "value": close * volume})
    if not rows:
        return None
    ends = Counter(r["day"] for r in rows)
    day = max((d for d, n in ends.items() if n * 2 >= len(rows)),
              default=ends.most_common(1)[0][0])
    rows = [r for r in rows if r["day"] == day]

    def best(key: Callable) -> list[dict]:
        return sorted(rows, key=lambda r: (key(r), r["symbol"]))[:RANK_SHOWN]

    return {"date": day, "up": best(lambda r: -r["change"]), "down": best(lambda r: r["change"]),
            "value": best(lambda r: -r["value"])}


def rankings() -> tuple[bool, dict | None]:
    """(ready, read_rankings()). Thousands of files are read, so it runs in the background,
    once at a time, and is kept CACHE_S seconds; until the first answer it is not ready."""
    key = data_root()
    with _ranking_lock:
        entry = _rankings.get(key)
        stale = entry is None or _now() - entry[0] >= CACHE_S
        if stale and key not in _ranking_now:
            _ranking_now.add(key)
            threading.Thread(target=_rank, args=(key,), daemon=True, name="rankings").start()
    return (False, None) if entry is None else (True, entry[1])


def _rank(key) -> None:
    value = None
    try:
        value = read_rankings()
    except Exception as e:
        log.warning("ranking stored prices failed: %s", type(e).__name__)
    finally:
        with _ranking_lock:
            _rankings[key] = (_now(), value)
            _ranking_now.discard(key)


def watched(symbols: list[str], today, client, calls: TossCalls | None = None) -> list[dict]:
    """Name, current price and change from the last close stored before `today`, for each
    symbol. A value that cannot be obtained is None."""
    prices: dict[str, Decimal | None] = {}
    if client is not None and symbols:
        calls = calls or _default_calls
        key = ("watched", tuple(symbols))
        prices = calls.run({key: lambda: {
            item.get("symbol"): _positive(item.get("lastPrice"))
            for item in client.get_prices(list(symbols))}})[key] or {}
    rows = []
    for symbol in symbols:
        stock = lookup(symbol)
        price = prices.get(symbol)
        before = [v for d, v in (_closes(symbol) or []) if d < today]
        change = (None if price is None or not before
                  else price / Decimal(str(before[-1])) - 1)
        rows.append({"symbol": symbol, "name": stock["name"] if stock else symbol,
                     "price": price, "change": change})
    return rows


def detail(symbol: str, client, calls: TossCalls | None = None) -> dict | None:
    """One stock, or None when `symbol` is not a stored Korean stock. `price`, `warnings`,
    `closes` and `filings` are None when they could not be obtained."""
    if not SYMBOL_RE.fullmatch(symbol):
        return None
    stock = (_cached("meta", _read_stocks) or {}).get(symbol)
    if stock is None:
        return None
    toss = {}
    if client is not None:
        calls = calls or _default_calls
        toss = calls.run({("price", symbol): lambda: _read_price(client, symbol),
                          ("warnings", symbol): lambda: _read_warnings(client, symbol)})
    price = toss.get(("price", symbol)) or {"price": None, "currency": "KRW",
                                            "price_at": None}
    return {**stock, **price, "warnings": toss.get(("warnings", symbol)),
            "closes": _closes(symbol), "filings": _filings(symbol)}


def display_name(symbol: str) -> str:
    """The stock's Korean name, or the code itself when it is not in the list."""
    stock = lookup(symbol)
    return stock["name"] if stock else symbol
