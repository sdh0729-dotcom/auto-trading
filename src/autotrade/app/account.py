"""One read-only snapshot of the Toss account, and a cache that keeps the last good one.

An amount that could not be obtained is None (shown as 확인 불가), never 0. The account
number returned by the accounts lookup is never kept, logged or put in a message."""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Callable
from zoneinfo import ZoneInfo

import httpx

from autotrade.data.store import load_meta
from autotrade.toss.auth import TossApiError
from autotrade.types import TZ

KST = ZoneInfo(TZ["kr"])
SEQ_ENV = "TOSS_ACCOUNT_SEQ"
MARKET_OF = {"KRW": "kr", "USD": "us"}
# the reason given while the first snapshot is still being fetched
LOADING = "아직 계좌 정보를 불러오는 중입니다. 잠시 뒤 화면이 자동으로 갱신됩니다"
log = logging.getLogger(__name__)


class AccountError(Exception):
    """The account to read cannot be determined. The message is shown to the user, so it
    never contains an account number or the value of an environment variable."""


@dataclass(frozen=True)
class Holding:
    symbol: str
    name: str
    market: str                    # "KR" or "US"
    currency: str                  # of avg_price and last_price
    quantity: Decimal | None
    avg_price: Decimal | None
    last_price: Decimal | None
    value_krw: Decimal | None
    pnl_krw: Decimal | None
    pnl_rate: Decimal | None       # a fraction: 0.01 = 1%


@dataclass(frozen=True)
class Fill:
    symbol: str
    name: str
    side: str                      # "BUY" or "SELL"
    quantity: Decimal | None
    avg_price: Decimal | None      # in the order's own currency
    filled_at: datetime | None
    currency: str                  # of avg_price: "KRW" or "USD", as the order reports it


@dataclass(frozen=True)
class Snapshot:
    """`fills` is None when the order query failed (확인 불가); () means there were none.
    `problems` has one line per failed part (cash, exchange rate, fills): its name and why."""
    total_krw: Decimal | None
    day_pnl_krw: Decimal | None
    cash_krw: Decimal | None
    holdings: tuple[Holding, ...]
    fills: tuple[Fill, ...] | None
    usd_krw: Decimal | None            # None: not needed, or not available
    taken_at: datetime                 # timezone-aware, KST
    problems: tuple[str, ...] = ()


def resolve_account_seq(client) -> int:
    """TOSS_ACCOUNT_SEQ if set, else the sequence of the only BROKERAGE account."""
    value = os.environ.get(SEQ_ENV)
    if value:
        try:
            return int(value)
        except ValueError:
            # `from None`: the original message would repeat the value
            raise AccountError(f"{SEQ_ENV} 값이 숫자가 아닙니다. .env 파일을 확인해 주십시오"
                               ) from None
    seqs = [a["accountSeq"] for a in client.get_accounts()
            if a.get("accountType") == "BROKERAGE"]
    if len(seqs) != 1:
        found = "없습니다" if not seqs else "여러 개입니다"
        raise AccountError(f"종합매매 계좌가 {found}. .env 파일에 {SEQ_ENV}를 설정해 주십시오")
    return int(seqs[0])


def _dec(value) -> Decimal | None:
    if value is None:
        return None
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _optional(label: str, part: Callable, problems: list[str]):
    """The result of one optional part of the snapshot. When it fails: None, and a line
    naming the part and the reason is added to `problems`."""
    try:
        return part()
    except Exception as e:
        problems.append(f"{label}: {_reason(e)}")
        return None


def _to_krw(amount: Decimal | None, currency: str, rate: Decimal | None) -> Decimal | None:
    if amount is None or currency not in MARKET_OF:
        return None
    if currency == "KRW" or amount == 0:
        return amount
    return None if rate is None else amount * rate


def _sum(*amounts: Decimal | None) -> Decimal | None:
    return None if any(a is None for a in amounts) else sum(amounts, Decimal(0))


def _by_currency(overview: dict, field: str, currencies: set[str]) -> tuple:
    """(KRW, USD) of an overview amount. A null `usd` means there are no US holdings, so
    it is 0 unless a holding says otherwise. A currency the overview has no field for
    makes both unknown: a sum without it would be too small."""
    if currencies - set(MARKET_OF):
        return None, None
    amount = (overview.get(field) or {}).get("amount") or {}
    usd = amount.get("usd")
    if usd is None and "USD" not in currencies:
        usd = "0"
    return _dec(amount.get("krw")), _dec(usd)


def _read_cash(client, currency: str) -> Decimal:
    amount = _dec(client.get_buying_power(currency))
    if amount is None:
        raise ValueError("unreadable buying power")
    return amount


def _read_rate(client) -> Decimal:
    """KRW per USD for valuation: the mid (base) rate, or the buying rate without one."""
    response = client.get_exchange_rate()
    raw = response.get("midRate")
    rate = _dec(response["rate"] if raw is None else raw)
    if rate is None or rate <= 0:
        raise ValueError("unreadable exchange rate")
    return rate


def _holding(item: dict, rate: Decimal | None) -> Holding:
    currency = item["currency"]
    profit = item.get("profitLoss") or {}
    return Holding(
        symbol=item["symbol"], name=item.get("name") or item["symbol"],
        market=item["marketCountry"], currency=currency,
        quantity=_dec(item.get("quantity")),
        avg_price=_dec(item.get("averagePurchasePrice")),
        last_price=_dec(item.get("lastPrice")),
        value_krw=_to_krw(_dec((item.get("marketValue") or {}).get("amount")), currency, rate),
        pnl_krw=_to_krw(_dec(profit.get("amount")), currency, rate),
        pnl_rate=_dec(profit.get("rate")))


def _stored_name(market: str | None, symbol: str) -> str | None:
    if market is None:
        return None
    try:
        name = load_meta(market).at[symbol, "name"]
    except Exception:             # no meta file or unknown symbol: only the name is lost
        return None
    return name if isinstance(name, str) and name else None


def _fills(client, today: date, names: dict[str, str]) -> tuple[Fill, ...]:
    """Executions of the closed orders placed on `today`, including the filled part of a
    canceled or rejected order."""
    out = []
    for order in client.list_closed_orders(today):
        execution = order["execution"]
        quantity = _dec(execution.get("filledQuantity"))
        if quantity is not None and quantity <= 0:
            continue
        symbol, currency = order["symbol"], order["currency"]
        name = names.get(symbol) or _stored_name(MARKET_OF.get(currency), symbol) or symbol
        at = execution.get("filledAt")
        out.append(Fill(symbol, name, order["side"], quantity,
                        _dec(execution.get("averageFilledPrice")),
                        datetime.fromisoformat(at) if at else None, currency))
    return tuple(out)


def fetch_snapshot(client, today: date) -> Snapshot:
    """Read the account; `today` is the KST date whose fills are listed.

    A failure to determine the account or to read the holdings raises, so that the caller
    keeps its previous snapshot. Cash, the exchange rate and the fills are optional: when
    one fails, what depends on it is None and `problems` says which and why."""
    if client.account_seq is None:
        client.account_seq = resolve_account_seq(client)
    overview = client.get_holdings()
    items = overview["items"]
    currencies = {i["currency"] for i in items}
    value_krw, value_usd = _by_currency(overview, "marketValue", currencies)
    day_krw, day_usd = _by_currency(overview, "dailyProfitLoss", currencies)
    problems: list[str] = []
    krw = _optional("매수 가능 금액", lambda: _read_cash(client, "KRW"), problems)
    usd = _optional("매수 가능 금액", lambda: _read_cash(client, "USD"), problems)

    usd_amounts = [value_usd, day_usd, usd]
    for i in items:
        if i["currency"] == "USD":
            usd_amounts += [_dec((i.get("marketValue") or {}).get("amount")),
                            _dec((i.get("profitLoss") or {}).get("amount"))]
    # None and 0 are both falsy: only a known, non-zero USD amount needs the rate
    rate = (_optional("환율", lambda: _read_rate(client), problems)
            if any(usd_amounts) else None)

    cash = _sum(krw, _to_krw(usd, "USD", rate))
    holdings = tuple(_holding(i, rate) for i in items)
    names = {h.symbol: h.name for h in holdings}
    fills = _optional("체결 내역", lambda: _fills(client, today, names), problems)
    return Snapshot(
        total_krw=_sum(value_krw, _to_krw(value_usd, "USD", rate), cash),
        day_pnl_krw=_sum(day_krw, _to_krw(day_usd, "USD", rate)),
        cash_krw=cash,
        holdings=holdings,
        fills=fills,
        usd_krw=rate,
        taken_at=datetime.now(KST),
        # both cash calls share a name, so the same failure of both is listed once
        problems=tuple(dict.fromkeys(problems)))


def _reason(error: Exception) -> str:
    if isinstance(error, AccountError):
        return str(error)
    if isinstance(error, TossApiError):
        if error.status == 403:
            return "토스 연결 거부(403): 집 IP가 바뀌었을 수 있습니다"
        if error.status == 429:
            return "요청이 너무 잦습니다"
        return f"토스 오류({error.status})"
    if isinstance(error, httpx.TransportError):   # includes timeouts
        return "토스에 연결하지 못했습니다"
    return "토스 응답을 처리하지 못했습니다"       # never the text of an unknown error


class AccountCache:
    """The last good snapshot, refreshed at most once per `ttl` seconds, whether the last
    attempt succeeded or failed. One fetch runs at a time, outside the lock.

    Without `first_wait` the fetch runs in the thread of the caller that found the data
    old: while it runs, other callers get the previous snapshot and reason at once, and
    only when there is no snapshot yet do they wait for it.

    With `first_wait` the fetch runs in a background thread and a slow one holds nobody:
    a snapshot is returned at once. Without a snapshot a caller waits at most that many
    seconds for the running fetch and then gets (None, reason of the latest finished
    attempt), or (None, LOADING) when no attempt has finished yet.

    `on_fresh` is called with every newly fetched snapshot before anyone is given it. Its
    failure is logged by type and changes nothing."""

    def __init__(self, fetch: Callable[[], Snapshot], ttl: float = 30.0,
                 clock: Callable[[], float] = time.monotonic,
                 first_wait: float | None = None,
                 on_fresh: Callable[[Snapshot], None] | None = None):
        self._fetch, self._ttl, self._clock = fetch, ttl, clock
        self._first_wait, self.on_fresh = first_wait, on_fresh
        self._changed = threading.Condition()       # guards everything below
        self._refreshing = False
        self._snapshot: Snapshot | None = None
        self._error: str | None = None
        self._tried_at: float | None = None

    def get(self) -> tuple[Snapshot | None, str | None]:
        """(last good snapshot or None, why the latest finished attempt failed or None)."""
        background = self._first_wait is not None
        with self._changed:
            while not background and self._refreshing and self._snapshot is None:
                self._changed.wait()
            due = not self._refreshing and (
                self._tried_at is None or self._clock() - self._tried_at >= self._ttl)
            if due:
                self._refreshing = True
            if background:
                if due:
                    self._start()
                if self._snapshot is None:
                    self._changed.wait_for(lambda: not self._refreshing, self._first_wait)
                if self._snapshot is None and self._error is None:
                    return None, LOADING
            if background or not due:
                return self._snapshot, self._error
        return self._refresh()

    def _start(self) -> None:
        """Run the refresh just claimed in a thread; give the claim back if there is none."""
        try:
            threading.Thread(target=self._background, daemon=True,
                             name="account-refresh").start()
        except BaseException:
            self._refreshing = False
            raise

    def _background(self) -> None:
        try:
            self._refresh()
        except BaseException as e:
            # only the type: a message or traceback could carry account data
            log.error("account refresh aborted: %s", type(e).__name__)

    def _fresh(self, snapshot: Snapshot) -> None:
        if self.on_fresh is None:
            return
        try:
            self.on_fresh(snapshot)
        except Exception as e:
            log.error("keeping a new snapshot failed: %s", type(e).__name__)

    def _refresh(self) -> tuple[Snapshot | None, str | None]:
        """The one fetch of whoever set `_refreshing`."""
        snapshot, error, finished = None, None, False
        try:
            try:
                snapshot = self._fetch()
            except Exception as e:
                error = _reason(e)
            else:
                self._fresh(snapshot)
            finished = True
        finally:        # also when the fetch is aborted: nobody may be left waiting
            with self._changed:
                if finished:
                    if error is None:
                        self._snapshot = snapshot
                    self._error = error
                    self._tried_at = self._clock()    # after the fetch, which may be slow
                self._refreshing = False
                self._changed.notify_all()
                result = self._snapshot, self._error
        return result
