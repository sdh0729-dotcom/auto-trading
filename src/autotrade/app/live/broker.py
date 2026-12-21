"""The live broker: the paper `Broker` interface, with real Toss orders behind it.

An order is written in this order, and never any other: ledger `order_created` (so a crash
cannot lose track of it) -> link `sending` (fsync) -> the stop flag is read once more -> ONE
request to Toss -> link `accepted` / ledger `order_rejected` + link `refused` / link `unknown`.
An order whose outcome is unknown is never sent again; it blocks that symbol and every new buy
until `LiveEngine` has looked it up."""
from __future__ import annotations

from datetime import date, datetime
from typing import Callable

from autotrade.app.live.link import LinkFile
from autotrade.app.paper import control
from autotrade.app.paper.broker import BrokerError, _leg
from autotrade.app.paper.ledger import Ledger, OrderRefused, ProtectionRecord, State, kst_day
from autotrade.app.paper.types import ConditionalRequest, Leg, Order, OrderRequest
from autotrade.toss.auth import TossApiError
from autotrade.toss.orders import OrderUnconfirmed, TossOrderClient


class TossBroker:
    def __init__(self, ledger: Ledger, orders: TossOrderClient, link: LinkFile, *,
                 clock: Callable[[], datetime] | None = None,
                 stop_active: Callable[[], bool] = control.stop_active,
                 product: Callable[[str], str] | None = None):
        self.ledger, self.orders, self.link = ledger, orders, link
        self.clock = clock or ledger.clock
        self.stop_active = stop_active
        self._limits: dict[tuple[str, date], tuple[int, int]] = {}
        self.product = product or (lambda symbol: "stock")

    def set_price_limits(self, symbol: str, day: date, *, lower: int, upper: int) -> None:
        if not 0 < lower <= upper:
            raise ValueError("price limits must satisfy 0 < lower <= upper")
        self._limits[(symbol, day)] = (lower, upper)

    def price_limits(self, symbol: str, day: date) -> tuple[int, int] | None:
        return self._limits.get((symbol, day))

    # -- helpers
    def _unknown(self) -> list[tuple[str, dict]]:
        return (self.link.find("orders", state="unknown")
                + self.link.find("orders", state="sending"))

    def place(self, request: OrderRequest, *, token: str,
              check: Callable[[State], list[str]] | None = None) -> Order:
        if not isinstance(request, OrderRequest):
            raise TypeError("request must be an OrderRequest")
        now = self.clock()
        sym = request.symbol
        unknown = self._unknown()
        if request.side == "BUY" and unknown:
            raise BrokerError("account-restricted",
                              "접수 여부를 모르는 주문이 있어 새 매수를 막았습니다.")
        if any(self.ledger_symbol(k) == sym for k, _ in unknown):
            raise BrokerError("account-restricted",
                              "이 종목에 접수 여부를 모르는 주문이 있어 주문을 막았습니다.")

        def checks(state: State) -> list[str]:
            opposite = "SELL" if request.side == "BUY" else "BUY"
            if any(o.symbol == sym for o in state.open_orders(opposite)):
                raise BrokerError("opposite-pending-order-exists")
            if request.side == "SELL" and request.quantity > state.sellable(sym):
                raise BrokerError("invalid-request", f"매도 가능 수량이 부족합니다"
                                  f"(가능 {max(state.sellable(sym), 0)}주).", field="quantity")
            reasons = list(check(state)) if check is not None else []
            if reasons:
                raise BrokerError("account-restricted", " / ".join(reasons))
            return []

        try:
            order, fresh = self.ledger.create_order(token, request, check=checks, at=now)
        except OrderRefused as e:
            raise BrokerError("account-restricted", " / ".join(e.reasons)) from None
        if not fresh:
            return order                      # same token again: never a second request
        self.link.put("orders", order.id, state="sending", client_order_id=order.client_order_id,
                      sent_at=now)
        if request.side == "BUY" and self.stop_active():
            self._reject(order, now, "비상 정지가 켜져 있어 매수를 보내지 않았습니다.")
            raise BrokerError("account-restricted", "비상 정지가 켜져 있어 새 매수를 할 수 없습니다.")
        try:
            placed = self.orders.place_order(
                client_order_id=order.client_order_id, symbol=sym, side=request.side,
                order_type=request.order_type, quantity=request.quantity, price=request.price)
        except OrderUnconfirmed as e:
            self.link.put("orders", order.id, state="unknown", reason=str(e)[:200])
            raise BrokerError("order-unconfirmed", str(e)) from None
        except TossApiError as e:
            self._reject(order, now, f"토스가 거절했습니다({e.code})")
            raise BrokerError(e.code if e.code else "invalid-request") from None
        self.link.put("orders", order.id, state="accepted", toss_order_id=placed.order_id)
        return self.ledger.state().orders[order.id]

    def _reject(self, order: Order, now: datetime, reason: str) -> None:
        self.ledger.append({"type": "order_rejected", "order_id": order.id, "reason": reason,
                            "at": now})
        self.link.put("orders", order.id, state="refused")

    def ledger_symbol(self, order_id: str) -> str | None:
        o = self.ledger.state().orders.get(order_id)
        return o.symbol if o else None

    def cancel(self, order_id: str) -> Order:
        state = self.ledger.state()
        o = state.orders.get(order_id)
        if o is None:
            raise BrokerError("order-not-found")
        if not o.is_open:
            raise BrokerError("cancel-restricted", "이미 체결되었거나 취소된 주문은 취소할 수 없습니다.")
        entry = self.link.get("orders", order_id)
        if entry is None or entry["state"] != "accepted":
            raise BrokerError("cancel-restricted", "토스에 접수가 확인된 주문만 취소할 수 있습니다.")
        try:
            self.orders.cancel_order(entry["toss_order_id"])
        except OrderUnconfirmed as e:
            raise BrokerError("order-unconfirmed", str(e)) from None
        except TossApiError as e:
            raise BrokerError("cancel-restricted" if e.status < 500 else e.code) from None
        return o                              # closed in the ledger when the next look sees it

    # -- protection (OCO)
    def place_conditional(self, request: ConditionalRequest, *,
                          current: int | None = None) -> ProtectionRecord:
        """Ledger `protection_registered` first, then ONE OCO request. A refusal or an unknown
        answer closes the ledger protection again (`protection_canceled`) and raises: the
        position then shows `보호 없음` and the user is told; nothing is sold."""
        if not isinstance(request, ConditionalRequest):
            raise TypeError("request must be a ConditionalRequest")
        now = self.clock()
        if current is None:
            raise BrokerError("invalid-request", "현재가를 알 수 없어 보호 매도를 걸 수 없습니다.")
        found: list[str] = []

        def build(state: State) -> list[dict]:
            for p in state.protections.values():
                if p.client_order_id == request.client_order_id:
                    found.append(p.id)
                    return []
            if not request.first.trigger_price > current > request.second.trigger_price:
                raise BrokerError("invalid-request", f"현재가 {current:,}원이 감시 가격 범위 밖이라 "
                                  "보호 매도를 걸 수 없습니다.", field="price_range")
            if state.active_protection(request.symbol) is not None:
                raise BrokerError("invalid-request", "이 종목에는 이미 보호 매도가 있습니다.")
            free = state.held(request.symbol) - state.open_sell_quantity(request.symbol)
            if request.quantity > free:
                raise BrokerError("invalid-request", f"보호할 수 있는 수량은 {max(free, 0)}주입니다.",
                                  field="quantity")
            pid = f"oco-{state.seq + 1}"
            found.append(pid)
            return [{"type": "protection_registered", "protection_id": pid,
                     "symbol": request.symbol, "quantity": request.quantity,
                     "client_order_id": request.client_order_id,
                     "expire_date": request.expire_date, "first": _leg(request.first),
                     "second": _leg(request.second), "at": now}]
        state = self.ledger.transact(build)
        pid = found[-1]
        if self.link.get("protections", pid) is not None:
            return state.protections[pid]           # repeated request: never a second OCO
        self.link.put("protections", pid, state="sending",
                      client_order_id=request.client_order_id, sent_at=now)
        try:
            placed = self.orders.place_protection(
                client_order_id=request.client_order_id, symbol=request.symbol,
                quantity=request.quantity, take_trigger=request.first.trigger_price,
                take_price=request.first.order_price, stop_trigger=request.second.trigger_price,
                stop_price=request.second.order_price, expire_date=request.expire_date,
                today=kst_day(now))
        except OrderUnconfirmed as e:
            self.link.put("protections", pid, state="unknown", reason=str(e)[:200])
            raise BrokerError("order-unconfirmed", str(e)) from None
        except TossApiError as e:
            self.link.put("protections", pid, state="refused")
            self.ledger.append({"type": "protection_canceled", "protection_id": pid,
                                "reason": f"토스가 거절했습니다({e.code})", "at": now})
            raise BrokerError(e.code or "invalid-request") from None
        self.link.put("protections", pid, state="accepted", toss_conditional_id=placed.order_id)
        return self.ledger.state().protections[pid]

    def cancel_conditional(self, conditional_id: str) -> ProtectionRecord:
        now = self.clock()
        p = self.ledger.state().protections.get(conditional_id)
        if p is None:
            raise BrokerError("conditional-order-not-found")
        if p.status != "WATCHING":
            raise BrokerError("cancel-restricted", "이미 발동했거나 끝난 조건주문은 취소할 수 없습니다.")
        entry = self.link.get("protections", conditional_id)
        if entry is None or entry["state"] != "accepted":
            raise BrokerError("cancel-restricted", "토스에 접수가 확인된 조건주문만 취소할 수 있습니다.")
        try:
            self.orders.cancel_protection(entry["toss_conditional_id"])
        except OrderUnconfirmed as e:
            raise BrokerError("order-unconfirmed", str(e)) from None
        except TossApiError as e:
            raise BrokerError("cancel-restricted" if e.status < 500 else e.code) from None
        return self.ledger.transact(lambda s: [
            {"type": "protection_canceled", "protection_id": conditional_id,
             "reason": "canceled", "at": now}]).protections[conditional_id]
