"""Broker interface and the paper broker (the paper fill model).

`Broker` is what the engine talks to; `PaperBroker` fills against the paper ledger and never
sends anything anywhere. Refusals raise `BrokerError(code, message)` with Toss error codes
(`docs/toss/openapi.json`) and Korean messages.

Pinned paper fill model (plan "Pinned market rules"; never better than live):
- MARKET: fills at once (in the same ledger batch as the order) at the current price ±
  `slippage_ticks` ticks, walking across band boundaries (19,990 + 1 tick = 20,000), capped to
  the day's price limits. "Current price" = the live quote and the close of the last applied
  continuous bar, each only if taken in today's continuous trading and at most 15 s old; a
  quote older than the last applied bar's end is not used; when both are usable the worse one
  for the order is taken (buy: higher, sell: lower). A MARKET order left open by a crash fills
  on the next price (± slippage) or bar (buy at high + slippage, sell at low − slippage: the
  worst price of the bar), capped the same way.
- LIMIT buy fills at its limit only when a later price or bar low is strictly BELOW the limit;
  LIMIT sell only when strictly ABOVE. A bar is used for an order only when it lies entirely
  after the order was created (bar start ≥ creation); a price only when later than creation.
- Take-profit (leg `first`): triggers when bar high ≥ trigger; fills at the limit (= trigger)
  in the same bar only if high > limit, else it stays an open limit sell. Never evaluated on an
  auction bar (15:30 and 15:31), nor on a bar that started before the protection was
  registered.
- Stop (leg `second`): triggers when bar low ≤ trigger (auction bars included, and the bar in
  which the protection was registered, since it ends after the registration). In the
  triggering bar it fills at the limit L if open ≥ L and (low ≥ L or close ≥ L); otherwise it
  stays an open limit sell (flag `stop_unfilled`, `손절 주문 미체결`) that fills later only when
  a price or bar high is strictly above L. No automatic market sell. A stop triggered on an
  auction bar that does not fill there expires at once (order canceled "expired" + `보호 없음`):
  nothing trades after the auction, and end_of_day may already have run.
- LABELLED ASSUMPTION (docs/app.md, Task 7): the stop is evaluated on the bar in which the
  protection was registered (its low may predate the registration), the take-profit is not.
- A single price event is a bar with open = high = low = close = price.
- Both legs touched in one bar: the stop wins. The trigger cancels the sibling leg (the ledger
  moves the protection to ORDERED with one order).
- The bar containing the symbol's last buy fill (bar start < fill time), and prices at or
  before it, never trigger an exit.
- Open orders still open at the close expire (`order_canceled` reason "expired"); a triggered
  protective order that expires leaves the position `보호 없음` (an explicit
  `position_status unprotected`, so a `stop_unfilled` flag does not linger). Orders of an
  earlier day still open when a later price/bar arrives (end_of_day missed) are expired at
  their day's close first.
- Stop order price is per day: when the stop triggers on day D and D's price limits are known
  (`set_price_limits`), the order price is recomputed: 5 ticks below the trigger, not below D's
  lower limit (rounded up to a tick), never above the trigger; the ledger records it as the
  trigger's `order_price`. Unknown limits for D → the stop triggers at the registered leg
  price but does NOT fill (flag `stop_unfilled`) and a triggered stop order does not fill
  while D's limits stay unknown: the engine must `set_price_limits` every day.
- Costs: commission (and sell tax + SEC fee on sells, by meta product, unknown → stock) are
  rounded UP to the whole won per fill.

Replay safety: every fill id is deterministic — `<order>@mkt` (market fill at placement),
`<order>@bar<bar end ISO>`, `<order>@px<price time ISO>` — and decisions are taken from the
ledger state under the ledger lock (`Ledger.transact`), so re-applying a minute (even from a
fresh broker after a restart) writes nothing new. In memory, bars per symbol must move
forward in time: the same bar again is a no-op, an OLDER bar raises `StaleBar` (the engine
records a monitoring gap); older prices are ignored.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import ROUND_CEILING, Decimal
from typing import Callable, Literal, Protocol, runtime_checkable

from autotrade.app.paper import control
from autotrade.app.paper.ledger import (Ledger, OrderRefused, ProtectionRecord, State,
                                        kst_day, triggered_order_id)
from autotrade.app.paper.market import (STOP_TICKS, KrSession, round_to_tick, tick_size,
                                        ticks_below)
from autotrade.app.paper.types import (ConditionalRequest, Order, OrderRequest, check_symbol)
from autotrade.costs.model import CostModel

QUOTE_MAX_AGE = timedelta(seconds=15)
BarKind = Literal["continuous", "auction"]

MESSAGES = {
    "invalid-request": "주문 요청이 올바르지 않습니다.",
    "insufficient-buying-power": "주문 가능 금액이 부족합니다.",
    "order-hours-closed": "현재 해당 주문을 접수할 수 없는 시간입니다.",
    "price-out-of-range": "주문 가격이 허용 범위를 벗어났습니다.",
    "opposite-pending-order-exists": "동일 종목에 반대 방향의 체결 대기 주문이 있습니다.",
    "stock-restricted": "해당 종목은 현재 주문이 제한되어 있습니다.",
    "account-restricted": "현재 새 매수를 할 수 없습니다.",
    "order-not-found": "주문을 찾을 수 없습니다.",
    "conditional-order-not-found": "조건주문을 찾을 수 없습니다.",
    "cancel-restricted": "해당 주문은 취소할 수 없습니다.",
}


class BrokerError(Exception):
    """A refused request. `code` is a Toss error code, `message` Korean, `field` optional."""

    def __init__(self, code: str, message: str | None = None, field: str | None = None):
        self.code = code
        self.message = message or MESSAGES.get(code, "요청을 처리할 수 없습니다.")
        self.field = field
        super().__init__(f"{code}: {self.message}")


class StaleBar(ValueError):
    """A bar older than the last one applied for the symbol: it was NOT applied. The engine
    must record a `monitoring_gap` for it (a stop it would have triggered is missed)."""


@dataclass(frozen=True)
class Bar:
    """A 1-minute candle stamped at its END (whole minute, KST-aware); prices in whole won."""
    end: datetime
    open: int
    high: int
    low: int
    close: int

    def __post_init__(self):
        if not isinstance(self.end, datetime) or self.end.utcoffset() is None:
            raise ValueError("bar end must be a time with a zone")
        for name in ("open", "high", "low", "close"):
            _price(getattr(self, name), name)
        if not (self.low <= min(self.open, self.close) and self.high >= max(self.open,
                                                                            self.close)):
            raise ValueError("bar must have low <= open, close <= high")

    @property
    def start(self) -> datetime:
        return self.end - timedelta(minutes=1)


@runtime_checkable
class Broker(Protocol):
    def place(self, request: OrderRequest, *, token: str,
              check: Callable[[State], list[str]] | None = None) -> Order: ...

    def cancel(self, order_id: str) -> Order: ...

    def place_conditional(self, request: ConditionalRequest, *,
                          current: int | None = None) -> ProtectionRecord: ...

    def cancel_conditional(self, conditional_id: str) -> ProtectionRecord: ...


def _price(value, name: str = "price") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a whole number of won (int), got "
                        f"{type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _aware(at: datetime, name: str = "at") -> datetime:
    if not isinstance(at, datetime) or at.tzinfo is None or at.utcoffset() is None:
        raise ValueError(f"{name} must be a time with a zone")
    return at


def _ceil(x: Decimal) -> int:
    return int(x.to_integral_value(rounding=ROUND_CEILING))


@dataclass
class _Batch:
    """Events being built in one transaction plus the local view they change."""
    state: State
    events: list[dict]
    cash: Decimal
    last_buy: datetime | None

    def add(self, ev: dict) -> int:
        self.events.append(ev)
        return len(self.events) - 1


class PaperBroker:
    def __init__(self, ledger: Ledger, costs: CostModel, session: KrSession, *,
                 clock: Callable[[], datetime] | None = None,
                 restricted: Callable[[str], str | None] | None = None):
        if costs.market.slippage_ticks is None:
            raise ValueError("the paper broker needs slippage_ticks in the market config")
        self.ledger = ledger
        self.costs = costs
        self.session = session
        self.clock = clock or ledger.clock
        self.restricted = restricted
        self._commission = Decimal(str(costs.commission))
        self._sec_fee = Decimal(str(costs.sec_fee or 0))
        self._slippage_ticks = int(costs.market.slippage_ticks)
        self._limits: dict[tuple[str, date], tuple[int, int]] = {}
        self._quotes: dict[str, tuple[int, datetime]] = {}    # continuous-trading quotes
        self._closes: dict[str, tuple[int, datetime]] = {}    # last continuous bar close, end
        self._last_bar: dict[str, datetime] = {}
        self._last_price: dict[str, datetime] = {}

    # --- configuration ------------------------------------------------------------------

    def set_price_limits(self, symbol: str, day: date, *, lower: int, upper: int) -> None:
        """The day's price limits (Toss gives them per symbol and day)."""
        check_symbol(symbol)
        lower, upper = _price(lower, "lower"), _price(upper, "upper")
        if lower > upper:
            raise ValueError("lower limit above upper limit")
        self._limits[(symbol, day)] = (lower, upper)

    def price_limits(self, symbol: str, day: date) -> tuple[int, int] | None:
        return self._limits.get((symbol, day))

    # --- money --------------------------------------------------------------------------

    def product(self, symbol: str) -> str:
        try:
            p = self.costs.product_of(symbol)
        except Exception:
            return "stock"
        return p if p in ("stock", "etf") else "stock"

    def _tax_rate(self, symbol: str) -> Decimal:
        rates = self.costs.market.sell_tax_rate
        return Decimal(str(rates.get(self.product(symbol), rates["stock"])))

    def commission(self, qty: int, price: int) -> int:
        return _ceil(Decimal(qty * price) * self._commission)

    def tax(self, symbol: str, qty: int, price: int) -> int:
        return _ceil(Decimal(qty * price) * (self._tax_rate(symbol) + self._sec_fee))

    def _ticks_up(self, price: int, symbol: str) -> int:
        product = self.product(symbol)
        p = round_to_tick(Decimal(price), product, "up")
        for _ in range(self._slippage_ticks):
            p += tick_size(Decimal(p), product)
        return p

    def _ticks_down(self, price: int, symbol: str) -> int:
        product = self.product(symbol)
        p = round_to_tick(Decimal(price), product, "down")
        return ticks_below(p, self._slippage_ticks, product)

    def _fill(self, b: _Batch, o: Order, price: int, at: datetime, fid: str) -> bool:
        """Append a full fill of `o`'s remainder; a buy the cash cannot cover is canceled."""
        qty = o.remaining
        commission = self.commission(qty, price)
        tax = self.tax(o.symbol, qty, price) if o.side == "SELL" else 0
        if o.side == "BUY":
            paid = Decimal(qty * price + commission)
            if paid > b.cash:
                b.add({"type": "order_canceled", "order_id": o.id, "at": at,
                       "reason": "insufficient-buying-power"})
                return False
            b.cash -= paid
            b.last_buy = at if b.last_buy is None else max(b.last_buy, at)
        else:
            b.cash += Decimal(qty * price - commission - tax)
        b.add({"type": "order_fill", "fill_id": fid, "order_id": o.id, "quantity": qty,
               "price": price, "commission": commission, "tax": tax, "at": at})
        return True

    # --- helpers on state ---------------------------------------------------------------

    @staticmethod
    def _last_buy_fill(state: State, symbol: str) -> datetime | None:
        last = None
        for oid, _q, _p, _c, _t, at in state.fill_ids.values():
            o = state.orders.get(oid)
            if o is not None and o.side == "BUY" and o.symbol == symbol:
                last = at if last is None else max(last, at)
        return last

    def _close_of(self, day: date) -> datetime | None:
        d = self.session.for_day(day)
        return d.close if d is not None else None

    def _expire_stale(self, b: _Batch, now_day: date, symbol: str | None) -> None:
        """Expire orders (and due WATCHING protections) of days before `now_day`."""
        s = b.state
        for o in list(s.orders.values()):
            if not o.is_open or (symbol and o.symbol != symbol):
                continue
            day = kst_day(o.created_at)
            if day < now_day:
                close = self._close_of(day) or o.created_at
                self._expire_order(b, o, max(close, o.created_at))
        for p in list(s.protections.values()):
            if p.status == "WATCHING" and p.expire_date < now_day and (
                    not symbol or p.symbol == symbol):
                close = self._close_of(p.expire_date)
                at = max(close or p.created_at, p.created_at)
                b.add({"type": "protection_expired", "protection_id": p.id, "at": at,
                       "reason": "expire_date"})
                b.add({"type": "position_status", "symbol": p.symbol, "status": "unprotected",
                       "at": at})

    def _expire_order(self, b: _Batch, o: Order, at: datetime) -> None:
        b.add({"type": "order_canceled", "order_id": o.id, "reason": "expired", "at": at})
        protective = any(p.status == "ORDERED" and p.order_id == o.id
                         for p in b.state.protections.values())
        if protective and b.state.held(o.symbol):
            b.add({"type": "position_status", "symbol": o.symbol, "status": "unprotected",
                   "at": at})

    def _batch(self, state: State) -> _Batch:
        return _Batch(state, [], state.cash, None)

    # --- orders -------------------------------------------------------------------------

    def place(self, request: OrderRequest, *, token: str,
              check: Callable[[State], list[str]] | None = None) -> Order:
        """Accept an order (DAY only). `token` is the idempotency key (same token + same
        request → the same order). `check(state)` (e.g. `limits.check_buy`) runs under the
        ledger lock; its reasons refuse with `account-restricted`. For a BUY the emergency
        stop flag is checked again under the lock, last, immediately before the append."""
        if not isinstance(request, OrderRequest):
            raise TypeError("request must be an OrderRequest")
        now = _aware(self.clock(), "clock")
        sym, product = request.symbol, self.product(request.symbol)
        if request.order_type == "LIMIT":
            if request.price % tick_size(Decimal(request.price), product):
                raise BrokerError("invalid-request", "주문 가격이 호가 단위에 맞지 않습니다.",
                                  field="price")
        if self.session.phase(now) != "continuous":
            raise BrokerError("order-hours-closed")
        if self.restricted is not None:
            reason = self.restricted(sym)
            if reason:
                raise BrokerError("stock-restricted", reason)
        limits = self.price_limits(sym, kst_day(now))
        if request.side == "BUY" and limits is None:
            raise BrokerError("price-out-of-range",
                              "오늘의 가격 제한폭을 확인할 수 없어 매수를 막았습니다.")
        if request.order_type == "LIMIT" and limits is not None and not (
                limits[0] <= request.price <= limits[1]):
            raise BrokerError("price-out-of-range",
                              f"주문 가격이 오늘의 가격 제한폭({limits[0]:,}~{limits[1]:,}원)을 "
                              "벗어났습니다.")
        fill_price = None
        if request.order_type == "MARKET":
            quote = self._current(sym, now, request.side, "시장가 주문을 받을")
            fill_price = self._cap(sym, kst_day(now), request.side,
                                   self._ticks_up(quote, sym) if request.side == "BUY"
                                   else self._ticks_down(quote, sym))
        unit = request.price if request.order_type == "LIMIT" else fill_price

        # a stale order from an earlier day must not hold cash or block the side
        self.ledger.transact(lambda s: self._stale_events(s, kst_day(now), None))

        def checks(state: State) -> list[str]:
            opposite = "SELL" if request.side == "BUY" else "BUY"
            if any(o.symbol == sym for o in state.open_orders(opposite)):
                raise BrokerError("opposite-pending-order-exists")
            if request.side == "SELL":
                free = state.sellable(sym)
                if request.quantity > free:
                    held_back = state.held(sym) - state.open_sell_quantity(sym) - free
                    triggered = {p.order_id for p in state.protections.values()
                                 if p.status == "ORDERED" and p.symbol == sym}
                    msg = f"매도 가능 수량이 부족합니다(가능 {max(free, 0)}주)."
                    if any(o.id in triggered for o in state.open_orders("SELL")):
                        msg += (" 발동된 보호 매도(손절·익절) 주문이 열려 있습니다. 직접 팔려면 "
                                "그 주문을 먼저 취소해야 합니다.")
                    elif held_back > 0:
                        msg += " 보호 매도(손절·익절)에 묶인 수량은 보호를 먼저 취소해야 팝니다."
                    raise BrokerError("invalid-request", msg, field="quantity")
            else:
                need = Decimal(request.quantity * unit + self.commission(request.quantity,
                                                                         unit))
                free_cash = state.cash - self._reserved(state, now)
                if need > free_cash:
                    raise BrokerError(
                        "insufficient-buying-power",
                        f"주문 가능 금액이 부족합니다(필요 {_ceil(need):,}원, "
                        f"가능 {max(_ceil(free_cash), 0):,}원).")
            reasons = list(check(state)) if check is not None else []
            if reasons:
                raise BrokerError("account-restricted", " / ".join(reasons))
            if request.side == "BUY" and control.stop_active():
                raise BrokerError("account-restricted",
                                  "비상 정지가 켜져 있어 새 매수를 할 수 없습니다.")
            return []

        then = None
        if request.order_type == "MARKET":
            def then(oid: str) -> list[dict]:
                qty = request.quantity
                tax = self.tax(sym, qty, fill_price) if request.side == "SELL" else 0
                return [{"type": "order_fill", "fill_id": f"{oid}@mkt", "order_id": oid,
                         "quantity": qty, "price": fill_price,
                         "commission": self.commission(qty, fill_price), "tax": tax,
                         "at": now}]
        try:
            order, _ = self.ledger.create_order(token, request, check=checks, at=now,
                                                then=then)
        except OrderRefused as e:     # not raised by `checks`, kept for safety
            raise BrokerError("account-restricted", " / ".join(e.reasons)) from None
        return order

    def _reserved(self, state: State, now: datetime) -> Decimal:
        total = Decimal(0)
        for o in state.open_orders("BUY"):
            if o.order_type == "LIMIT":
                unit = o.price
            else:
                q = self._quotes.get(o.symbol)
                if q is None:
                    raise BrokerError("invalid-request",
                                      f"미체결 시장가 매수({o.symbol})의 현재가가 없어 "
                                      "주문 가능 금액을 계산할 수 없습니다.")
                unit = self._ticks_up(q[0], o.symbol)
            total += o.remaining * unit + self.commission(o.remaining, unit)
        return total

    def _current(self, symbol: str, now: datetime, side: str | None,
                 purpose: str = "주문을 받을") -> int:
        """The current price (see module doc): fresh continuous quote and last bar close;
        the worse for `side`, the newer when `side` is None."""
        d = self.session.for_day(kst_day(now))

        def usable(at: datetime) -> bool:
            return (d is not None and kst_day(at) == kst_day(now) and at >= d.open
                    and timedelta(0) <= now - at <= QUOTE_MAX_AGE)
        q, c = self._quotes.get(symbol), self._closes.get(symbol)
        cands = []
        if q is not None and usable(q[1]) and not (c is not None and c[1] > q[1]):
            cands.append(q)
        if c is not None and usable(c[1]):
            cands.append(c)
        if not cands:
            raise BrokerError("invalid-request",
                              f"15초 안의 정규장 현재가가 없어 {purpose} 수 없습니다.",
                              field="price")
        if side == "BUY":
            return max(x[0] for x in cands)
        if side == "SELL":
            return min(x[0] for x in cands)
        return max(cands, key=lambda x: x[1])[0]

    def _cap(self, symbol: str, day: date, side: str, price: int) -> int:
        limits = self.price_limits(symbol, day)
        if limits is None:
            return price
        return min(price, limits[1]) if side == "BUY" else max(price, limits[0])

    def cancel(self, order_id: str) -> Order:
        now = _aware(self.clock(), "clock")

        def build(state: State) -> list[dict]:
            o = state.orders.get(order_id)
            if o is None:
                raise BrokerError("order-not-found")
            if not o.is_open:
                raise BrokerError("cancel-restricted",
                                  "이미 체결되었거나 취소된 주문은 취소할 수 없습니다.")
            events = [{"type": "order_canceled", "order_id": o.id, "reason": "canceled",
                       "at": now}]
            if any(p.status == "ORDERED" and p.order_id == o.id
                   for p in state.protections.values()) and state.held(o.symbol):
                events.append({"type": "position_status", "symbol": o.symbol,
                               "status": "unprotected", "at": now})
            return events
        return self.ledger.transact(build).orders[order_id]

    # --- conditional (OCO) ----------------------------------------------------------------

    def place_conditional(self, request: ConditionalRequest, *,
                          current: int | None = None) -> ProtectionRecord:
        """Register an OCO protective exit. Needs `first.trigger > current > second.trigger`
        (refused with field "price_range" otherwise: the caller marks `보호 없음` and asks the
        user; nothing is sold). `current` defaults to the last quote (≤ 60 s old)."""
        if not isinstance(request, ConditionalRequest):
            raise TypeError("request must be a ConditionalRequest")
        now = _aware(self.clock(), "clock")
        sym, product = request.symbol, self.product(request.symbol)
        cur = (_price(current, "current") if current is not None
               else self._current(sym, now, None, "보호 매도를 등록할"))
        for leg in (request.first, request.second):
            for v in (leg.trigger_price, leg.order_price):
                if v % tick_size(Decimal(v), product):
                    raise BrokerError("invalid-request", "주문 가격이 호가 단위에 맞지 않습니다.",
                                      field="price")
        if request.expire_date < kst_day(now):
            raise BrokerError("invalid-request", "만료일이 지났습니다.", field="expire_date")
        found: list[str] = []

        def build(state: State) -> list[dict]:
            for p in state.protections.values():
                if p.client_order_id == request.client_order_id:
                    if (p.symbol, p.quantity, p.first, p.second, p.expire_date) != (
                            sym, request.quantity, request.first, request.second,
                            request.expire_date):
                        raise BrokerError("invalid-request",
                                          "같은 주문 키로 다른 조건주문이 이미 있습니다.")
                    found.append(p.id)
                    return []
            if not request.first.trigger_price > cur > request.second.trigger_price:
                raise BrokerError("invalid-request",
                                  f"현재가 {cur:,}원이 감시 가격 범위(손절 "
                                  f"{request.second.trigger_price:,}원 ~ 익절 "
                                  f"{request.first.trigger_price:,}원) 밖이라 보호 매도를 "
                                  "걸 수 없습니다.", field="price_range")
            if state.active_protection(sym) is not None:
                raise BrokerError("invalid-request", "이 종목에는 이미 보호 매도가 있습니다.")
            free = state.held(sym) - state.open_sell_quantity(sym)
            if request.quantity > free:
                raise BrokerError("invalid-request",
                                  f"보호할 수 있는 수량은 {max(free, 0)}주입니다.",
                                  field="quantity")
            pid = f"oco-{state.seq + 1}"
            found.append(pid)
            return [{"type": "protection_registered", "protection_id": pid, "symbol": sym,
                     "quantity": request.quantity, "client_order_id": request.client_order_id,
                     "expire_date": request.expire_date,
                     "first": _leg(request.first), "second": _leg(request.second),
                     "at": now}]
        state = self.ledger.transact(build)
        return state.protections[found[-1]]

    def cancel_conditional(self, conditional_id: str) -> ProtectionRecord:
        now = _aware(self.clock(), "clock")

        def build(state: State) -> list[dict]:
            p = state.protections.get(conditional_id)
            if p is None:
                raise BrokerError("conditional-order-not-found")
            if p.status != "WATCHING":
                raise BrokerError("cancel-restricted",
                                  "이미 발동했거나 끝난 조건주문은 취소할 수 없습니다"
                                  + ("(발동된 매도 주문을 취소하세요)." if p.status == "ORDERED"
                                     else "."))
            return [{"type": "protection_canceled", "protection_id": p.id, "reason": "canceled",
                     "at": now}]
        return self.ledger.transact(build).protections[conditional_id]

    # --- market data ----------------------------------------------------------------------

    def on_price(self, symbol: str, price: int, at: datetime) -> list[dict]:
        """A live price. Recorded as the quote; during continuous trading it is applied as a
        one-price bar. Returns the events written."""
        check_symbol(symbol)
        price = _price(price)
        at = _aware(at)
        if at > _aware(self.clock(), "clock"):
            raise ValueError("price time is later than the clock")
        if self.session.phase(at) != "continuous":
            return []                         # pre-open / auction / closed: not a quote
        q = self._quotes.get(symbol)
        if q is None or at >= q[1]:
            self._quotes[symbol] = (price, at)
        last = self._last_price.get(symbol)
        if last is not None and at <= last:
            return []
        written = self._evaluate(symbol, at, at, price, price, price, price, "continuous",
                                 f"px{at.isoformat()}")
        self._last_price[symbol] = at       # only once applied: a failed write may be retried
        return written

    def on_bar(self, symbol: str, bar: Bar, kind: BarKind | None = None) -> list[dict]:
        """A completed END-stamped 1-minute bar. Bars that are not usable (session rules)
        or not yet complete (end later than the clock) are ignored. `kind`, when given, must
        match the session's use of the bar. Returns the events written."""
        check_symbol(symbol)
        if not isinstance(bar, Bar):
            raise TypeError("bar must be a Bar")
        use = self.session.usable_bar(bar.end)
        if kind is not None and kind != use:
            raise ValueError(f"bar ending {bar.end.isoformat()} is {use!r}, not {kind!r}")
        if use is None or bar.end > _aware(self.clock(), "clock"):
            return []
        last = self._last_bar.get(symbol)
        if last is not None and bar.end == last:
            return []                         # the same bar again: already applied
        if last is not None and bar.end < last:
            raise StaleBar(f"{symbol} bar ending {bar.end.isoformat()} is older than the last "
                           f"applied bar ({last.isoformat()}); it was not applied")
        written = self._evaluate(symbol, bar.start, bar.end, bar.open, bar.high, bar.low,
                                 bar.close, use, f"bar{bar.end.isoformat()}")
        self._last_bar[symbol] = bar.end    # only once applied: a failed write may be retried
        if use == "continuous":
            c = self._closes.get(symbol)
            if c is None or bar.end >= c[1]:
                self._closes[symbol] = (bar.close, bar.end)
        return written

    def _evaluate(self, symbol: str, start: datetime, end: datetime, open_: int, high: int,
                  low: int, close: int, use: str, tag: str) -> list[dict]:
        """Apply one bar (start, end] (a price is start == end) to `symbol`."""
        is_price = start == end
        day = kst_day(end)
        written: list[dict] = []

        def build(state: State) -> list[dict]:
            b = self._batch(state)
            b.last_buy = self._last_buy_fill(state, symbol)
            self._expire_stale(b, day, symbol)
            expired = {ev["order_id"] for ev in b.events if ev["type"] == "order_canceled"}
            expired_p = {ev["protection_id"] for ev in b.events
                         if ev["type"] == "protection_expired"}

            def after(created: datetime) -> bool:
                return end > created if is_price else start >= created

            limits = self.price_limits(symbol, day)
            protective_stops = {p.order_id for p in state.protections.values()
                                if p.status == "ORDERED" and p.triggered_leg == "second"}

            # 1. open orders created before this bar / price
            for o in sorted(state.orders.values(), key=lambda o: o.created_at):
                if not o.is_open or o.symbol != symbol or o.id in expired:
                    continue
                if not after(o.created_at):
                    continue
                fid = f"{o.id}@{tag}"
                if o.order_type == "MARKET":
                    px = (self._ticks_up(high, symbol) if o.side == "BUY"
                          else self._ticks_down(low, symbol))
                    self._fill(b, o, self._cap(symbol, day, o.side, px), end, fid)
                elif o.id in protective_stops and limits is None:
                    continue                  # day limits unknown: a stop never fills
                elif o.side == "BUY" and low < o.price:
                    self._fill(b, o, o.price, end, fid)
                elif o.side == "SELL" and high > o.price:
                    self._fill(b, o, o.price, end, fid)

            # 2. the WATCHING protection
            p = state.active_protection(symbol)
            if p is None or p.status != "WATCHING" or p.id in expired_p:
                return b.events
            if not end > p.created_at:
                return b.events
            if b.last_buy is not None and not (end > b.last_buy if is_price
                                               else start >= b.last_buy):
                return b.events               # the bar holding the buy fill
            stop_hit = low <= p.second.trigger_price
            take_ok = use == "continuous" and (end > p.created_at if is_price
                                               else start >= p.created_at)
            take_hit = take_ok and high >= p.first.trigger_price
            if stop_hit:
                limit = self._stop_price(p, symbol, day)
                ev = {"type": "protection_triggered", "protection_id": p.id, "leg": "second",
                      "at": end}
                if limit != p.second.order_price:
                    ev["order_price"] = limit
                oid = triggered_order_id(state, b.add(ev))
                order = _virtual(oid, p, limit, end)
                if limits is not None and open_ >= limit and (low >= limit or close >= limit):
                    self._fill(b, order, limit, end, f"{oid}@{tag}")
                elif use == "auction":        # nothing trades after the auction
                    b.add({"type": "order_canceled", "order_id": oid, "reason": "expired",
                           "at": end})
                    b.add({"type": "position_status", "symbol": symbol,
                           "status": "unprotected", "at": end})
                else:
                    b.add({"type": "position_status", "symbol": symbol,
                           "status": "stop_unfilled", "at": end})
            elif take_hit:
                limit = p.first.order_price
                oid = triggered_order_id(state, b.add(
                    {"type": "protection_triggered", "protection_id": p.id, "leg": "first",
                     "at": end}))
                if high > limit:
                    self._fill(b, _virtual(oid, p, limit, end), limit, end, f"{oid}@{tag}")
            return b.events

        def run(state: State) -> list[dict]:
            events = build(state)
            written[:] = events
            return events
        self.ledger.transact(run)
        return written

    def _stop_price(self, p: ProtectionRecord, symbol: str, day: date) -> int:
        limits = self.price_limits(symbol, day)
        if limits is None:
            return p.second.order_price
        product = self.product(symbol)
        trigger = p.second.trigger_price
        lower = round_to_tick(Decimal(limits[0]), product, "up")
        return min(max(ticks_below(trigger, STOP_TICKS, product), lower), trigger)

    def _stale_events(self, state: State, day: date, symbol: str | None) -> list[dict]:
        b = self._batch(state)
        self._expire_stale(b, day, symbol)
        return b.events

    # --- the close ------------------------------------------------------------------------

    def end_of_day(self, day: date) -> list[dict]:
        """At or after `day`'s close: expire every open DAY order created on or before that
        day (a triggered protective order expiring → `보호 없음`) and every WATCHING
        protection whose expire_date is on or before the day. Idempotent."""
        close = self._close_of(day)
        if close is None:
            return []
        if _aware(self.clock(), "clock") < close + timedelta(minutes=1):
            raise ValueError(f"{day} has not closed yet (needs {close.isoformat()} + 1 minute, "
                             "so the auction bar is complete)")
        written: list[dict] = []

        def build(state: State) -> list[dict]:
            b = self._batch(state)
            for o in sorted(state.orders.values(), key=lambda o: o.created_at):
                if o.is_open and kst_day(o.created_at) <= day:
                    self._expire_order(b, o, max(close, o.created_at))
            for p in state.protections.values():
                if p.status == "WATCHING" and p.expire_date <= day:
                    at = max(close, p.created_at)
                    b.add({"type": "protection_expired", "protection_id": p.id,
                           "reason": "expire_date", "at": at})
                    b.add({"type": "position_status", "symbol": p.symbol,
                           "status": "unprotected", "at": at})
            written[:] = b.events
            return b.events
        self.ledger.transact(build)
        return written


def _leg(leg) -> dict:
    return {"order_side": leg.order_side, "trigger_price": leg.trigger_price,
            "order_price": leg.order_price}


def _virtual(oid: str, p: ProtectionRecord, price: int, at: datetime) -> Order:
    """The order a trigger in the same batch creates (for the fill arithmetic)."""
    return Order(id=oid, client_order_id="", symbol=p.symbol, side="SELL", order_type="LIMIT",
                 quantity=p.quantity, price=price, time_in_force="DAY", status="PENDING",
                 created_at=at)


__all__ = ["Bar", "Broker", "BrokerError", "PaperBroker", "StaleBar", "MESSAGES", "QUOTE_MAX_AGE"]
