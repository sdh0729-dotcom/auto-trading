"""Turn what Toss says about an order into ledger events (pure: no I/O, no clock).

Toss reports cumulative fills. The ledger takes deltas, so a repeated look at the same state
writes nothing. The ledger needs whole-won fill prices, but a weighted average may carry a
fraction: the delta amount is exact, so it is split into at most two fills (one at the floor
price, one a won higher) that add up to it exactly. Anything that does not add up (a cumulative
amount that shrinks, a fee below what the ledger holds) raises `SyncProblem`: the caller writes
nothing, records an incident and stops new buys."""
from __future__ import annotations

from datetime import datetime

from autotrade.app.paper.types import Order
from autotrade.toss.orders import OrderInfo


class SyncProblem(Exception):
    """Toss and the ledger disagree in a way that must not be written over."""


def _fill_events(cur: Order, info: OrderInfo, at: datetime) -> list[dict]:
    dq = info.filled_quantity - cur.filled_quantity
    if dq < 0:
        raise SyncProblem(f"{cur.id}: 토스 체결 수량이 장부({cur.filled_quantity}주)보다 "
                          f"줄었습니다({info.filled_quantity}주)")
    if dq == 0:
        if info.filled_amount is not None and info.filled_amount != cur.filled_amount:
            raise SyncProblem(f"{cur.id}: 체결 수량은 같은데 체결 금액이 다릅니다")
        return []
    if info.filled_amount is None or info.commission is None or info.tax is None:
        raise SyncProblem(f"{cur.id}: 체결 금액·수수료·세금이 빠져 있어 반영하지 않았습니다")
    amount = info.filled_amount - int(cur.filled_amount)
    commission = info.commission - int(cur.commission)
    tax = info.tax - int(cur.tax)
    if amount < dq or commission < 0 or tax < 0:
        raise SyncProblem(f"{cur.id}: 누적 체결 금액·수수료·세금이 장부보다 줄었거나 맞지 않습니다")
    low, extra = divmod(amount, dq)           # extra shares fill one won higher
    parts = [(dq - extra, low), (extra, low + 1)]
    out = []
    for n, (q, p) in enumerate(x for x in parts if x[0] > 0):
        out.append({"type": "order_fill", "order_id": cur.id,
                    "fill_id": f"{cur.id}@toss{info.filled_quantity}" + ("" if n == 0 else "b"),
                    "quantity": q, "price": p,
                    "commission": commission if n == 0 else 0,
                    "tax": tax if n == 0 else 0, "at": at})
    return out


def order_events(cur: Order, info: OrderInfo, at: datetime) -> list[dict]:
    """Ledger events that bring `cur` up to what Toss reports in `info`."""
    if (info.symbol, info.side) != (cur.symbol, cur.side) or info.quantity != cur.quantity:
        raise SyncProblem(f"{cur.id}: 토스의 주문({info.symbol} {info.side} {info.quantity}주)이 "
                          "장부의 주문과 다릅니다")
    if not cur.is_open:
        return []
    events = _fill_events(cur, info, at)
    if info.status in ("CANCELED", "REPLACED") or (info.status == "REJECTED"
                                                     and info.filled_quantity):
        events.append({"type": "order_canceled", "order_id": cur.id, "reason": "canceled",
                       "at": at})
    elif info.status == "REJECTED":
        events.append({"type": "order_rejected", "order_id": cur.id, "reason": "rejected",
                       "at": at})
    return events


def protection_events(p, info, at: datetime) -> tuple[list[dict], tuple[str, str] | None]:
    """Ledger events for one WATCHING protection given Toss's conditional order `info`.
    Returns (events, trigger) where trigger = (leg, toss order id) when a leg fired: the caller
    links the order Toss placed to the ledger order the `protection_triggered` event creates.
    A protection that is no longer WATCHING in the ledger is left alone."""
    from autotrade.toss.orders import ConditionalInfo
    if p.status != "WATCHING":
        return [], None
    if not isinstance(info, ConditionalInfo):
        raise TypeError("info must be a ConditionalInfo")
    if (info.symbol, info.quantity) != (p.symbol, p.quantity):
        raise SyncProblem(f"{p.id}: 토스의 조건주문({info.symbol} {info.quantity}주)이 "
                          "장부의 보호와 다릅니다")
    fired = [(("first", "second")[i], leg["order_id"]) for i, leg in enumerate(info.legs)
             if leg.get("order_id")]
    if len(fired) > 1:
        raise SyncProblem(f"{p.id}: 두 조건이 모두 발동했다고 합니다")
    if fired:
        leg, toss_id = fired[0]
        return [{"type": "protection_triggered", "protection_id": p.id, "leg": leg,
                 "at": at}], (leg, str(toss_id))
    if info.status == "COMPLETED":          # finished without a leg firing: nothing watches
        return [{"type": "protection_canceled", "protection_id": p.id,
                 "reason": "토스에서 발동 없이 끝났습니다", "at": at}], None
    if info.status == "EXPIRED":
        return [{"type": "protection_expired", "protection_id": p.id, "reason": "expired",
                 "at": at}], None
    return [], None
