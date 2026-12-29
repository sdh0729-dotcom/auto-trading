"""Settling by hand an order / protection whose fate at Toss was never learned (`lab app
link-list`, `lab app link-resolve`). Mac only; it never sends an order.

An entry of the link file left `unknown` (or `sending`) blocks its symbol and every new buy.
When the engine cannot find it at Toss a person decides:
- `accepted` : Toss has it under this id; the next sync takes its fills into the ledger
- `refused`  : Toss refused it; allowed only when Toss's lists were read and do not show it
- `void`     : nobody can tell; closed in the ledger, the holdings must be compared by hand

Written in this order: a copy of the link file, the ledger (closing event + `manual_resolved`
in one batch), the link file. Cut short before the link file, the entry is still open and the
same command finishes it. The caller holds `engine_lock()` meanwhile: the emergency stop does
not keep a running engine from writing the link file, and `LinkFile` locks threads only."""
from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Callable

from autotrade.app.live.engine import SENDING_WAIT, _when
from autotrade.app.live.link import KINDS, LinkFile
from autotrade.app.paper import control
from autotrade.app.paper.engine import EngineBusy, lock_path_default
from autotrade.app.paper.ledger import RESOLUTIONS, Ledger, kst_day
from autotrade.atomicio import atomic_write_text
from autotrade.toss.auth import TossApiError
from autotrade.toss.orders import TossOrderClient

OPEN_STATES = ("unknown", "sending")
TOSS_ID = {"orders": "toss_order_id", "protections": "toss_conditional_id"}
SKEW = timedelta(seconds=5)             # Toss's clock against ours, as in the engine's search


class ResolveRefused(Exception):
    """The request was refused; nothing was written. The message is safe to show."""


@contextmanager
def engine_lock():
    """The live engine's own lock, held for the whole command (`EngineBusy` when the app has
    it): no engine runs, so nothing else writes the link file."""
    path = lock_path_default()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise EngineBusy("engine lock held") from None
        yield
    finally:
        os.close(fd)


@dataclass(frozen=True)
class Item:
    kind: str                       # orders | protections
    id: str
    state: str
    record: object | None           # the ledger's Order / ProtectionRecord, None when missing
    sent_at: datetime | None

    @property
    def side(self) -> str:
        if self.record is None:
            return "-"
        if self.kind == "protections":
            return "보호 매도"
        return "매수" if self.record.side == "BUY" else "매도"

    @property
    def open_in_ledger(self) -> bool:
        return (self.record.is_open if self.kind == "orders"
                else self.record.status == "WATCHING")


@dataclass(frozen=True)
class Plan:
    item: Item
    outcome: str
    toss_id: str | None
    warnings: tuple[str, ...]


class Resolver:
    def __init__(self, ledger: Ledger, link: LinkFile, orders, clock: Callable[[], datetime]):
        """`orders`: a `TossOrderClient` (only its reads are used), or None: cannot look."""
        self.ledger, self.link, self.orders, self.clock = ledger, link, orders, clock

    # ------------------------------------------------------------ reading
    def _item(self, kind: str, key: str, entry: dict, state) -> Item:
        record = getattr(state, kind).get(key)
        sent = _when(entry.get("sent_at"))
        if sent is None or sent.tzinfo is None:
            sent = record.created_at if record is not None else None
        return Item(kind, key, entry["state"], record, sent)

    def pending(self) -> list[Item]:
        links, state = self.link.snapshot(), self.ledger.state()
        return [self._item(kind, key, entry, state) for kind in KINDS
                for key, entry in links[kind].items() if entry["state"] in OPEN_STATES]

    def find(self, key: str) -> Item:
        links = self.link.snapshot()
        kind = next((k for k in KINDS if key in links[k]), None)
        if kind is None:
            raise ResolveRefused("대응 파일에 없는 번호입니다. lab app link-list로 확인해 주십시오")
        item = self._item(kind, key, links[kind][key], self.ledger.state())
        if item.state not in OPEN_STATES:
            raise ResolveRefused(f"이미 정리된 항목입니다(상태 {item.state}). 다시 정리하지 않습니다")
        if item.record is None:
            raise ResolveRefused("장부에 없는 항목이라 정리할 수 없습니다")
        return item

    def _bound(self, item: Item) -> set[str]:
        """Toss ids that already belong to other entries."""
        field = TOSS_ID[item.kind]
        return {e[field] for k, e in self.link.snapshot()[item.kind].items()
                if k != item.id and e.get(field)}

    @staticmethod
    def _same(item: Item, info) -> bool:
        """Could `info` (from Toss) be this entry? In doubt (an unreadable time) yes."""
        r = item.record
        if item.kind == "protections":
            return (info.type == "OCO" and info.symbol == r.symbol
                    and Decimal(str(info.quantity)) == Decimal(r.quantity))
        if (info.symbol, info.side, info.quantity) != (r.symbol, r.side, r.quantity):
            return False
        if r.order_type == "LIMIT" and info.price != r.price:
            return False
        at = _when(info.ordered_at)
        return at is None or at.tzinfo is None or at >= item.sent_at - SKEW

    def look(self, item: Item) -> list[str] | None:
        """Toss ids that could be this entry; None when Toss could not be asked."""
        if self.orders is None or item.record is None:
            return None
        symbol = item.record.symbol
        try:
            if item.kind == "protections":
                seen = {c.conditional_id: c for c in self.orders.list_open_protections(symbol)}
            else:
                since = kst_day(item.sent_at - SKEW)
                seen = {o.order_id: o for o in
                        self.orders.list_open_orders(symbol)
                        + self.orders.list_closed_orders(symbol, since=since)}
            bound = self._bound(item)
            return [i for i, info in seen.items() if i not in bound and self._same(item, info)]
        except Exception:               # whatever went wrong, the answer is "could not look"
            return None

    # ------------------------------------------------------------ deciding
    def _check_toss_id(self, item: Item, toss_id: str, hits: list[str] | None) -> list[str]:
        """Refuse an id that is not this entry's; the warnings when Toss could not tell."""
        try:
            TossOrderClient._check_id(toss_id)
        except ValueError:
            raise ResolveRefused("--toss-id의 형식이 올바르지 않습니다") from None
        if toss_id in self._bound(item):
            raise ResolveRefused("그 토스 번호는 이미 다른 주문에 연결되어 있습니다")
        if hits is not None and toss_id in hits:
            return []
        if self.orders is not None:
            get = (self.orders.get_order if item.kind == "orders"
                   else self.orders.get_protection)
            try:
                same = self._same(item, get(toss_id))
            except TossApiError as e:
                if e.status == 404:
                    raise ResolveRefused("토스에 그 번호의 주문이 없습니다") from None
            except Exception:           # unreadable: decided by `hits` below
                pass
            else:
                if not same:
                    raise ResolveRefused("그 토스 주문은 종목·방향·수량·가격 또는 시각이 장부와 "
                                         "다릅니다")
                return []
        if hits is not None:
            raise ResolveRefused("그 토스 번호를 확인하지 못했습니다. 잠시 뒤 다시 시도해 주십시오")
        return ["토스 조회에 실패해 번호가 맞는지 확인하지 못했습니다. 틀린 번호면 동기화가 계속 "
                "멈춥니다"]

    def plan(self, key: str, outcome: str, toss_id: str | None = None) -> Plan:
        """What would be written, after one look at Toss. Writes nothing."""
        if outcome not in RESOLUTIONS:
            raise ResolveRefused(f"--as는 {', '.join(RESOLUTIONS)} 중 하나여야 합니다")
        if (outcome == "accepted") != (toss_id is not None):
            raise ResolveRefused("--toss-id는 --as accepted일 때만, 그때는 반드시 필요합니다")
        if not control.stop_active():
            raise ResolveRefused("실전 비상 정지가 꺼져 있어 실행하지 않았습니다. 먼저 "
                                 "uv run lab app stop --mode live 를 실행해 주십시오")
        item = self.find(key)
        if outcome == "accepted" and not item.open_in_ledger:
            raise ResolveRefused("장부에서 이미 끝난 항목이라 accepted로 정리할 수 없습니다")
        if self.clock() - item.sent_at < SENDING_WAIT:
            raise ResolveRefused("보낸 지 2분이 지나지 않아 토스 목록에 아직 없을 수 있습니다. "
                                 "잠시 뒤 다시 시도해 주십시오")
        hits = self.look(item)
        warnings: list[str] = []
        if outcome == "accepted":
            warnings = self._check_toss_id(item, toss_id, hits)
        elif hits:
            raise ResolveRefused("토스에 이 주문으로 보이는 것이 있어 accepted로만 정리할 수 있습니다"
                                 f"(--toss-id {' 또는 '.join(hits)})")
        elif hits is None and outcome == "refused":
            raise ResolveRefused("토스 조회에 실패해 거절된 주문인지 확인할 수 없습니다. void 또는 "
                                 "accepted만 할 수 있습니다")
        elif hits is None:
            warnings = ["토스 조회에 실패했습니다. 주문이 토스에 살아 있을 수 있으니 토스 앱에서 "
                        "먼저 확인해 주십시오"]
        return Plan(item, outcome, toss_id, tuple(warnings))

    # ------------------------------------------------------------ writing
    def _backup(self, now: datetime) -> Path:
        target = (self.link.path.parent / "toss-link-backup"
                  / f"toss-link-{now:%Y%m%d-%H%M%S-%f}.json")
        atomic_write_text(target, self.link.path.read_text(encoding="utf-8"), dir_mode=0o700)
        return target

    def apply(self, plan: Plan) -> Path:
        """Check everything once more (the stop, the entry, Toss), then write. Returns the
        path of the link file's copy."""
        fresh = self.plan(plan.item.id, plan.outcome, plan.toss_id)
        if fresh != plan:
            raise ResolveRefused("확인하는 사이 상태가 바뀌어 적용하지 않았습니다. 다시 실행해 "
                                 "주십시오")
        item, now = fresh.item, self.clock()
        id_field = "order_id" if item.kind == "orders" else "protection_id"
        events = [{"type": "manual_resolved", id_field: item.id, "outcome": plan.outcome,
                   "at": now}]
        if plan.outcome != "accepted" and item.open_in_ledger:
            closing = ("protection_canceled" if item.kind == "protections" else
                       "order_rejected" if plan.outcome == "refused" else "order_canceled")
            events.insert(0, {"type": closing, id_field: item.id, "at": now,
                              "reason": f"수동 정리({plan.outcome})"})
        backup = self._backup(now)
        self.ledger.append_many(events)
        fields = {TOSS_ID[item.kind]: plan.toss_id} if plan.outcome == "accepted" else {}
        self.link.put(item.kind, item.id, state=plan.outcome, **fields)
        return backup


__all__ = ["Resolver", "ResolveRefused", "Item", "Plan", "engine_lock"]
