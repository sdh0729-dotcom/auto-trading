"""One look at Toss, written into the ledger: `LiveSyncer.sync_once()`.

It reads what Toss says about every order and protection the ledger holds open, turns the
differences into ledger events with the pure rules of `sync.py`, binds orders Toss placed on its
own (a triggered protection) to their ledger orders, and looks up orders whose outcome was
unknown. It never sends an order. Anything that does not add up writes nothing, records an
`engine_error` incident and sets `problem`, which keeps new buys shut until a person looks."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable

from autotrade.app.live.link import LinkFile
from autotrade.app.live.sync import SyncProblem, order_events, protection_events
from autotrade.app.paper.ledger import Ledger

FRESH = timedelta(seconds=60)
UNKNOWN_WAIT = timedelta(minutes=10)


class LiveSyncer:
    def __init__(self, ledger: Ledger, orders, link: LinkFile, clock: Callable[[], datetime]):
        self.ledger, self.orders, self.link, self.clock = ledger, orders, link, clock
        self.last_ok: datetime | None = None
        self.problem: str | None = None

    def fresh(self) -> bool:
        """New orders are accepted only while the last full look succeeded within 60 s."""
        return (self.last_ok is not None and self.problem is None
                and self.clock() - self.last_ok <= FRESH)

    def _incident(self, detail: str) -> None:
        self.problem = detail
        self.ledger.append({"type": "incident", "kind": "engine_error", "detail": detail[:300],
                            "at": self.clock()})

    def sync_once(self) -> None:
        now = self.clock()
        try:
            self._resolve_unknown(now)
            self._orders(now)
            self._protections(now)
        except SyncProblem as e:
            self._incident(str(e))
            return
        self.last_ok = now

    # -- orders
    def _orders(self, now: datetime) -> None:
        for o in list(self.ledger.state().orders.values()):
            entry = self.link.get("orders", o.id)
            if not o.is_open or entry is None or entry["state"] != "accepted":
                continue
            events = order_events(o, self.orders.get_order(entry["toss_order_id"]), now)
            if events:
                self.ledger.append_many(events)

    def _resolve_unknown(self, now: datetime) -> None:
        state = self.ledger.state()
        for oid, entry in self.link.find("orders", state="unknown"):
            o = state.orders[oid]
            sent = datetime.fromisoformat(entry["sent_at"])
            hits = [i for i in self.orders.list_open_orders(o.symbol)
                    if (i.side, i.quantity, i.price) == (o.side, o.quantity, o.price)
                    and i.ordered_at is not None and i.ordered_at >= sent - timedelta(seconds=5)]
            if len(hits) == 1:
                self.link.put("orders", oid, state="accepted", toss_order_id=hits[0].order_id)
            elif len(hits) > 1:
                raise SyncProblem(f"{oid}: 같은 조건의 열린 주문이 {len(hits)}개라 어느 것인지 모릅니다")
            elif now - sent > UNKNOWN_WAIT:
                raise SyncProblem(f"{oid}: 보낸 지 10분이 지나도 토스 주문 목록에서 찾지 못했습니다. "
                                  "토스 앱에서 확인해 주십시오")

    # -- protections
    def _protections(self, now: datetime) -> None:
        for p in list(self.ledger.state().protections.values()):
            entry = self.link.get("protections", p.id)
            if p.status != "WATCHING" or entry is None or entry["state"] != "accepted":
                continue
            events, trigger = protection_events(
                p, self.orders.get_protection(entry["toss_conditional_id"]), now)
            if not events:
                continue
            state = self.ledger.append_many(events)
            if trigger is not None:
                new = state.protections[p.id].order_id
                self.link.put("orders", new, state="accepted", toss_order_id=trigger[1],
                              client_order_id=state.orders[new].client_order_id)
