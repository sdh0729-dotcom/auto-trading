"""Paper ledger: the single source of truth for paper cash, positions, orders and protections.

Append-only JSON lines at `data/app/paper/ledger.jsonl`. Every line is one event:

    {"type": ..., "at": "<tz-aware ISO time>", "seq": n, "h": "<sha256 prefix>", ...fields}

Crash and concurrency rules:
- A line is committed only once it ends in "\\n". Bytes after the last newline are a torn write
  (the process died mid-append): readers ignore them, the next appender truncates them (under
  the exclusive lock) before writing. Readers never truncate.
- Any committed line that does not parse, has a wrong hash, breaks the seq chain, carries a
  float, or violates a ledger invariant raises `LedgerError`. Nothing more can be appended
  until a human repairs the file; `limits.check_buy` refuses every buy meanwhile. The hash is
  unkeyed: it detects accidents (bit rot, a half-edited line), not deliberate tampering.
- `start.cash` must equal the ledger's starting cash. A first-run marker
  (`ledger.jsonl.started`) is written after the first successful append; a missing or empty
  ledger next to an existing marker is a `LedgerError`, never a silent fresh 100,000 won.
- Appends are serialised across threads (a per-file `threading.Lock`) and processes
  (`fcntl.flock` on `<ledger>.lock`), and each batch is written with one `os.write`, then
  `F_FULLFSYNC` (darwin) + `os.fsync`. Each append replays the file and applies the new
  events to that state first, so a rejected event never reaches the file. A nested ledger call
  from the thread that already holds the lock (e.g. inside a `create_order` check) raises
  `RuntimeError` at once instead of deadlocking.
- Amounts are ints (whole won, quantities) or Decimal strings; floats are refused on write and
  on read. Fill commission and tax must be whole won: Task 4 rounds each cost UP to the won
  (paper is never better than live).

Time rules (monotonicity policy): events are NOT required to be in time order across the
file — replaying missed minutes legitimately writes fills dated in the past. But:
- no event may be dated later than the ledger clock at write time, nor before the ledger's
  `start` event;
- `order_fill` must carry an explicit `at` (no clock default), so a retried fill is the same
  fill, never a "different" one;
- an order's fill / cancel / reject is never dated before the order's creation;
- a protection's trigger / cancel / expiry is never dated before its registration, and its
  `expire_date` is not before the KST day of its registration.

Event vocabulary (all carry `at`; the ledger fills it from its clock when missing):
- `start` cash                                   — first line, written automatically
- `order_created` order_id client_order_id symbol side order_type quantity price time_in_force
                                                 — a SELL needs quantity ≤ held − open sell
                                                   orders − WATCHING protection quantity.
                                                   `order_id` must be `paper-<seq of this
                                                   line>` (what create_order writes) and
                                                   `client_order_id` must not start with `t-`
                                                   (reserved for triggered orders), so no
                                                   order can squat an id or client id a later
                                                   `protection_triggered` needs
- `order_fill` fill_id order_id quantity price commission tax
                                                 — buy: cash −= q·p + commission + tax;
                                                   sell: cash += q·p − commission − tax;
                                                   realized P/L per KST day of `at`.
                                                   `fill_id` is required and unique: the
                                                   identical fill appended again is ignored
                                                   (no write); the same id with any other
                                                   content is refused (LedgerError).
- `order_canceled` order_id [reason]             — also DAY-order expiry (reason "expired")
- `order_rejected` order_id [reason]
- `protection_registered` protection_id symbol quantity client_order_id expire_date first second
                                                 — first = take (order == trigger), second =
                                                   stop (order ≤ trigger), first.trigger >
                                                   second.trigger; quantity ≤ held − open sell
                                                   orders; at most one active per symbol
- `protection_triggered` protection_id leg [order_price]
                                                 — creates a SELL LIMIT order for the
                                                   protection's quantity at the leg's order
                                                   price (leg `second` only: an explicit
                                                   `order_price`, 0 < price ≤ stop trigger,
                                                   for the stop price recomputed with the
                                                   trigger day's lower price limit); the
                                                   LEDGER assigns its id
                                                   (`paper-<seq of this line>`, the same
                                                   namespace as create_order, so ids never
                                                   collide; a caller `order_id` is refused) and
                                                   records it as the protection's `order_id`;
                                                   that order filling completely
                                                   completes the protection; that order being
                                                   canceled ends it (EXPIRED if reason
                                                   "expired", else CANCELED)
- `protection_canceled` / `protection_expired` protection_id [reason]
                                                 — WATCHING only; an ORDERED protection ends
                                                   only through its order (fill, or
                                                   order_canceled)
- `position_adopted` symbol quantity avg_price   — live only: shares bought outside the app (the Toss
                                                   app) taken into the ledger. No cash, no
                                                   `bought` change, no order; the average price
                                                   is Toss's own. The position then gets the
                                                   engine's protection like any other
- `position_reduced` symbol quantity             — live only: shares sold outside the app taken
                                                   out of the ledger. No cash, no realized P/L,
                                                   no order; refused while a protection is
                                                   active (it would cover shares that are gone)
- `position_status` symbol status                — `unprotected`, `out_of_range`,
                                                   `stop_unfilled`, `protection_failed`; the
                                                   flag wins over any protection until the next
                                                   `protection_registered` clears it
                                                   (`Position.lost_at` = when its protection
                                                   situation last changed: a protection ended, a
                                                   flag was set, or the user's own sell order
                                                   closed while shares are still held; the engine
                                                   starts an unprotected clock there)
- `manual_resolved` order_id | protection_id, outcome
                                                 — live only: a person settled an order or
                                                   protection whose fate at Toss was unknown
                                                   (`accepted`, `refused`, `void`). A record:
                                                   it changes nothing (closing is its own event)
- `incident` kind detail                         — engine_error, unprotected,
                                                   reconcile_mismatch, monitoring_gap

Protection ↔ holding invariant: a position is `protected` only while it has no flag and its
WATCHING protection covers exactly the held quantity; a smaller protection is
`partially_protected`, a triggered one `exiting`. A sell fill may never leave the holding below
an active protection's quantity (except the fill of that protection's own triggered order), so
the required order for a manual sell or a re-size is:

    protection_canceled → order_created (SELL) → order_fill … → protection_registered (rest)

and for an add-on buy: order_fill (now `partially_protected`) → protection_canceled →
protection_registered (new quantity). Use `append_many` for such steps: the batch is
validated together (any refusal → nothing is written) and written with one write + fsync. A
crash in the middle of that write can still leave only the complete leading lines of the
batch; each of them was valid on its own, so the replay is consistent and fails safe (e.g.
`protection_canceled` without the new registration → `unprotected`, buys blocked, the engine
re-protects).
"""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import sys
import threading
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable, Iterable, Iterator
from zoneinfo import ZoneInfo

from autotrade.app.paper.types import (Leg, Order, OrderRequest, check_client_order_id,
                                       check_leg_relations, check_positive_int, check_symbol)
from autotrade.data.store import app_dir

KST = ZoneInfo("Asia/Seoul")
STARTING_CASH = 100_000
# How far before the clock a fresh ledger's first event may be and still open it.
START_SKEW = timedelta(seconds=60)

POSITION_FLAGS = ("unprotected", "out_of_range", "stop_unfilled", "protection_failed")
INCIDENT_KINDS = ("engine_error", "unprotected", "reconcile_mismatch", "monitoring_gap")
RESOLUTIONS = ("accepted", "refused", "void")
ACTIVE_PROTECTION = ("WATCHING", "ORDERED")


class LedgerError(Exception):
    """The ledger cannot be trusted (corrupt committed line or broken invariant), or an event
    was refused because it would break an invariant (then nothing was written)."""


class OrderRefused(Exception):
    """`create_order(check=...)` returned reasons: nothing was written."""

    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = list(reasons)


class TokenReused(ValueError):
    """A token already used for an order was presented with a different request."""


def triggered_order_id(state: "State", index: int) -> str:
    """The order id a `protection_triggered` event at position `index` of a batch built on
    `state` will get (`paper-<seq of its line>`). The ledger must already be started."""
    if state.seq < 1:
        raise ValueError("the ledger has no start line yet")
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("index must be >= 0")
    return f"paper-{state.seq + 1 + index}"


def client_order_id_for(token: str) -> str:
    """Toss-format idempotency key: `p-` + first 32 hex of SHA-256(token) (34 chars)."""
    if not isinstance(token, str) or not token:
        raise ValueError("token must be a non-empty string")
    return "p-" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:32]


def _triggered_client_order_id(protection_id: str, leg: str) -> str:
    return "t-" + hashlib.sha256(f"{protection_id}:{leg}".encode()).hexdigest()[:32]


def default_path() -> Path:
    return app_dir() / "paper" / "ledger.jsonl"


def configured_cash() -> int:
    """The paper account's starting cash: `data/app/paper-cash.json` (a bare whole number)
    when present, else STARTING_CASH. Only a ledger with no start line may change it."""
    try:
        value = json.loads((app_dir() / "paper-cash.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return STARTING_CASH
    except (OSError, ValueError) as e:
        raise LedgerError(f"paper-cash.json cannot be read: {e}") from e
    if type(value) is not int or value <= 0:
        raise LedgerError("paper-cash.json must hold one whole number above 0")
    return value


def marker_path(path: str | Path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".started")


def kst_day(at: datetime) -> date:
    return at.astimezone(KST).date()


# --- state ---------------------------------------------------------------------

@dataclass
class Position:
    symbol: str
    qty: int
    avg_price: Decimal          # average fill price (no costs)
    cost: Decimal               # cost basis of the shares held, buy costs included
    protection: str | None = None
    flag: str | None = None     # last `position_status` since the last registration
    lost_at: datetime | None = None  # when it last lost its protection (see module doc)
    status: str = "unprotected"  # derived, see `_finish`


@dataclass
class ProtectionRecord:
    id: str
    symbol: str
    quantity: int
    client_order_id: str
    expire_date: date
    first: Leg
    second: Leg
    status: str                 # WATCHING | ORDERED | COMPLETED | CANCELED | EXPIRED
    created_at: datetime
    triggered_leg: str | None = None
    order_id: str | None = None
    reason: str | None = None

    @property
    def active(self) -> bool:
        return self.status in ACTIVE_PROTECTION


@dataclass(frozen=True)
class Incident:
    kind: str
    detail: str
    at: datetime


@dataclass
class State:
    cash: Decimal = Decimal(STARTING_CASH)
    positions: dict[str, Position] = field(default_factory=dict)
    orders: dict[str, Order] = field(default_factory=dict)
    protections: dict[str, ProtectionRecord] = field(default_factory=dict)
    used_tokens: dict[str, str] = field(default_factory=dict)   # client_order_id -> order id
    incidents: list[Incident] = field(default_factory=list)
    realized: dict[date, Decimal] = field(default_factory=dict)  # net P/L per KST day
    bought: dict[date, Decimal] = field(default_factory=dict)    # filled buy cost per KST day
    fill_ids: dict[str, tuple] = field(default_factory=dict)
    seq: int = 0
    start_cash: Decimal = Decimal(STARTING_CASH)
    start_at: datetime | None = None

    def open_orders(self, side: str | None = None) -> list[Order]:
        return [o for o in self.orders.values()
                if o.is_open and (side is None or o.side == side)]

    def active_protection(self, symbol: str) -> ProtectionRecord | None:
        for p in self.protections.values():
            if p.active and p.symbol == symbol:
                return p
        return None

    def held(self, symbol: str) -> int:
        pos = self.positions.get(symbol)
        return pos.qty if pos else 0

    def open_sell_quantity(self, symbol: str) -> int:
        return sum(o.remaining for o in self.open_orders("SELL") if o.symbol == symbol)

    def sellable(self, symbol: str) -> int:
        """Shares a new SELL order may take: held − open sells − WATCHING protection."""
        watching = sum(p.quantity for p in self.protections.values()
                       if p.status == "WATCHING" and p.symbol == symbol)
        return self.held(symbol) - self.open_sell_quantity(symbol) - watching


# --- field parsing -------------------------------------------------------------

def _bad(msg: str) -> LedgerError:
    return LedgerError(msg)


def _get(ev: dict, key: str):
    if key not in ev:
        raise _bad(f"missing field {key!r}")
    return ev[key]


def _int(ev: dict, key: str) -> int:
    v = _get(ev, key)
    try:
        return check_positive_int(v, key)
    except ValueError as e:
        raise _bad(str(e)) from None


def _str(ev: dict, key: str, optional: bool = False) -> str | None:
    v = ev.get(key)
    if v is None and optional:
        return None
    if not isinstance(v, str) or not v:
        raise _bad(f"field {key!r} must be a non-empty string")
    return v


def _money(ev: dict, key: str) -> Decimal:
    v = _get(ev, key)
    if isinstance(v, bool) or not isinstance(v, (str, int)):
        raise _bad(f"field {key!r} must be a decimal string or int")
    try:
        d = Decimal(v)
    except InvalidOperation:
        raise _bad(f"field {key!r} is not a number") from None
    if not d.is_finite() or d < 0:
        raise _bad(f"field {key!r} must be finite and not negative")
    return d


def _won(ev: dict, key: str) -> Decimal:
    d = _money(ev, key)
    if d != d.to_integral_value():
        raise _bad(f"field {key!r} must be whole won (round costs up), got {d}")
    return d


def _at(ev: dict) -> datetime:
    v = _get(ev, "at")
    try:
        t = datetime.fromisoformat(v) if isinstance(v, str) else None
    except ValueError:
        t = None
    if t is None or t.tzinfo is None or t.utcoffset() is None:
        raise _bad("field 'at' must be a time with a zone")
    return t


def _leg(v) -> Leg:
    if not isinstance(v, dict):
        raise _bad("leg must be an object")
    try:
        return Leg(v.get("order_side"), v.get("trigger_price"), v.get("order_price"))
    except ValueError as e:
        raise _bad(str(e)) from None


def _not_before(at: datetime, start: datetime, what: str) -> None:
    if at < start:
        raise _bad(f"{what} is dated {at.isoformat()}, before {start.isoformat()}")


def _fill_key(ev: dict) -> tuple:
    return (_str(ev, "order_id"), _int(ev, "quantity"), _int(ev, "price"),
            _won(ev, "commission"), _won(ev, "tax"), _at(ev))


# --- replay --------------------------------------------------------------------

def _apply(s: State, ev: dict) -> None:
    """Apply one event to `s` in place; raise LedgerError if it breaks an invariant."""
    kind = ev.get("type")
    at = _at(ev)
    handler = _HANDLERS.get(kind) if isinstance(kind, str) else None
    if handler is None:
        raise _bad(f"unknown event type {kind!r}")
    if kind == "start":
        if s.seq != 0:
            raise _bad("start must be the first event")
    elif s.seq == 0:
        raise _bad("the first event must be start")
    elif at < s.start_at:
        raise _bad(f"event dated {at.isoformat()} is before the ledger start "
                   f"{s.start_at.isoformat()}")
    handler(s, ev, at)
    s.seq = ev["seq"]


def _on_start(s: State, ev: dict, at: datetime) -> None:
    cash = _money(ev, "cash")
    if cash != s.start_cash:
        raise _bad(f"start cash {cash} differs from the expected {s.start_cash}")
    s.cash = cash
    s.start_at = at


def _order(s: State, ev: dict) -> Order:
    oid = _str(ev, "order_id")
    if oid not in s.orders:
        raise _bad(f"unknown order {oid!r}")
    return s.orders[oid]


def _add_order(s: State, oid: str, req: OrderRequest, cid: str, at: datetime) -> Order:
    if oid in s.orders:
        raise _bad(f"duplicate order id {oid!r}")
    if cid in s.used_tokens:
        raise _bad(f"duplicate client order id {cid!r}")
    o = Order(id=oid, client_order_id=cid, symbol=req.symbol, side=req.side,
              order_type=req.order_type, quantity=req.quantity, price=req.price,
              time_in_force=req.time_in_force, status="PENDING", created_at=at)
    s.orders[oid] = o
    s.used_tokens[cid] = oid
    return o


def _on_order_created(s: State, ev: dict, at: datetime) -> None:
    oid = _str(ev, "order_id")
    cid = _str(ev, "client_order_id")
    try:
        check_client_order_id(cid)
        req = OrderRequest(symbol=ev.get("symbol"), side=ev.get("side"),
                           order_type=ev.get("order_type"), quantity=ev.get("quantity"),
                           price=ev.get("price"), time_in_force=ev.get("time_in_force"),
                           client_order_id=cid)
    except ValueError as e:
        raise _bad(str(e)) from None
    if oid != f"paper-{ev.get('seq')}":
        raise _bad(f"order id {oid!r} must be paper-<seq of its line> (paper-{ev.get('seq')})")
    if cid.startswith("t-"):
        raise _bad("client order ids starting with 't-' are reserved for triggered orders")
    if req.side == "SELL" and req.quantity > s.sellable(req.symbol):
        raise _bad(f"sell of {req.quantity} {req.symbol} exceeds the {s.sellable(req.symbol)} "
                   "shares not held back by open sells or a protection")
    _add_order(s, oid, req, cid, at)


def _protective(s: State, order_id: str) -> ProtectionRecord | None:
    for p in s.protections.values():
        if p.status == "ORDERED" and p.order_id == order_id:
            return p
    return None


def _on_order_fill(s: State, ev: dict, at: datetime) -> None:
    fid = _str(ev, "fill_id")
    key = _fill_key(ev)
    if fid in s.fill_ids:
        raise _bad(f"duplicate fill id {fid!r}")
    o = _order(s, ev)
    _, q, p, commission, tax, _ = key
    _not_before(at, o.created_at, f"fill of {o.id}")
    if not o.is_open:
        raise _bad(f"order {o.id} is {o.status}, it cannot fill")
    if q > o.remaining:
        raise _bad(f"order {o.id} fills {q} but only {o.remaining} remain")
    if o.order_type == "LIMIT":
        if o.side == "BUY" and p > o.price:
            raise _bad(f"buy order {o.id} filled above its limit")
        if o.side == "SELL" and p < o.price:
            raise _bad(f"sell order {o.id} filled below its limit")
    gross = Decimal(q * p)
    day = kst_day(at)
    pos = s.positions.get(o.symbol)
    own = _protective(s, o.id)
    if o.side == "BUY":
        paid = gross + commission + tax
        if paid > s.cash:
            raise _bad(f"buy fill of {paid} exceeds cash {s.cash}")
        s.cash -= paid
        if pos is None:
            pos = s.positions[o.symbol] = Position(o.symbol, 0, Decimal(0), Decimal(0))
        pos.avg_price = (pos.avg_price * pos.qty + gross) / (pos.qty + q)
        pos.qty += q
        pos.cost += paid
        s.bought[day] = s.bought.get(day, Decimal(0)) + paid
    else:
        if pos is None or pos.qty < q:
            raise _bad(f"sell of {q} {o.symbol} exceeds the {pos.qty if pos else 0} held")
        active = s.active_protection(o.symbol)
        if active is not None and active is not own and pos.qty - q < active.quantity:
            raise _bad(f"sell of {q} {o.symbol} would leave {pos.qty - q} held under protection "
                       f"{active.id} of {active.quantity}: cancel the protection first")
        proceeds = gross - commission - tax
        remaining_cost = pos.cost * (pos.qty - q) / pos.qty
        removed = pos.cost - remaining_cost
        s.cash += proceeds
        s.realized[day] = s.realized.get(day, Decimal(0)) + proceeds - removed
        pos.qty -= q
        pos.cost = remaining_cost
    filled = o.filled_quantity + q
    s.orders[o.id] = replace(o, filled_quantity=filled, filled_amount=o.filled_amount + gross,
                             commission=o.commission + commission, tax=o.tax + tax,
                             status="FILLED" if filled == o.quantity else "PARTIAL_FILLED")
    s.fill_ids[fid] = key
    if own is not None and filled == o.quantity:
        _end_protection(s, own, "COMPLETED", None, at)
    elif own is None and o.side == "SELL" and filled == o.quantity and pos is not None:
        pos.lost_at = at              # the user's own sell is over: shares exposed again
    if pos is not None and pos.qty == 0:
        del s.positions[o.symbol]


def _close_order(s: State, ev: dict, at: datetime, status: str) -> None:
    o = _order(s, ev)
    _not_before(at, o.created_at, f"{status.lower()} of {o.id}")
    if status == "CANCELED" and not o.is_open:
        raise _bad(f"order {o.id} is {o.status}, it cannot be canceled")
    if status == "REJECTED" and (o.status != "PENDING" or o.filled_quantity):
        raise _bad(f"order {o.id} is {o.status}, it cannot be rejected")
    reason = _str(ev, "reason", optional=True)
    own = _protective(s, o.id)
    s.orders[o.id] = replace(o, status=status, reason=reason)
    if own is not None:
        _end_protection(s, own, "EXPIRED" if reason == "expired" else "CANCELED",
                        f"order {o.id}: {reason or status.lower()}", at)
    elif o.side == "SELL" and o.symbol in s.positions:
        s.positions[o.symbol].lost_at = at   # the user's own sell is over


def _on_order_canceled(s: State, ev: dict, at: datetime) -> None:
    _close_order(s, ev, at, "CANCELED")


def _on_order_rejected(s: State, ev: dict, at: datetime) -> None:
    _close_order(s, ev, at, "REJECTED")


def _protection(s: State, ev: dict, at: datetime) -> ProtectionRecord:
    pid = _str(ev, "protection_id")
    if pid not in s.protections:
        raise _bad(f"unknown protection {pid!r}")
    p = s.protections[pid]
    _not_before(at, p.created_at, f"event on protection {pid}")
    return p


def _on_protection_registered(s: State, ev: dict, at: datetime) -> None:
    pid = _str(ev, "protection_id")
    symbol = _str(ev, "symbol")
    qty = _int(ev, "quantity")
    cid = _str(ev, "client_order_id")
    try:
        check_symbol(symbol)
        check_client_order_id(cid)
        expire = date.fromisoformat(_str(ev, "expire_date"))
    except ValueError as e:
        raise _bad(str(e)) from None
    first, second = _leg(ev.get("first")), _leg(ev.get("second"))
    try:
        check_leg_relations(first, second)
    except ValueError as e:
        raise _bad(str(e)) from None
    if expire < kst_day(at):
        raise _bad(f"protection {pid} expires {expire}, before it is registered")
    if pid in s.protections:
        raise _bad(f"duplicate protection id {pid!r}")
    if s.active_protection(symbol) is not None:
        raise _bad(f"{symbol} already has an active protection")
    free = s.held(symbol) - s.open_sell_quantity(symbol)
    if qty > free:
        raise _bad(f"protection {pid} covers {qty} {symbol} but only {free} are free")
    s.protections[pid] = ProtectionRecord(pid, symbol, qty, cid, expire, first, second,
                                          "WATCHING", at)
    pos = s.positions[symbol]
    pos.protection = pid
    pos.flag = None


def _end_protection(s: State, p: ProtectionRecord, status: str, reason: str | None,
                    at: datetime) -> None:
    s.protections[p.id] = replace(p, status=status, reason=reason)
    pos = s.positions.get(p.symbol)
    if pos is not None and pos.protection == p.id:
        pos.protection = None
        pos.lost_at = at


def _on_protection_triggered(s: State, ev: dict, at: datetime) -> None:
    p = _protection(s, ev, at)
    leg = ev.get("leg")
    if leg not in ("first", "second"):
        raise _bad("leg must be 'first' or 'second'")
    if p.status != "WATCHING":
        raise _bad(f"protection {p.id} is {p.status}, it cannot trigger")
    if "order_id" in ev:
        raise _bad("the ledger assigns the triggered order id; do not pass order_id")
    oid = f"paper-{ev['seq']}"
    free = s.held(p.symbol) - s.open_sell_quantity(p.symbol)
    if p.quantity > free:
        raise _bad(f"protection {p.id} covers {p.quantity} but only {free} are free")
    chosen = p.first if leg == "first" else p.second
    price = chosen.order_price
    if "order_price" in ev:
        if leg != "second":
            raise _bad("only the stop leg's order price may be given at trigger time")
        price = ev["order_price"]
        if isinstance(price, bool) or not isinstance(price, int) or not (
                0 < price <= p.second.trigger_price):
            raise _bad(f"stop order price must be a whole won in (0, "
                       f"{p.second.trigger_price}], got {price!r}")
    cid = _triggered_client_order_id(p.id, leg)
    req = OrderRequest(symbol=p.symbol, side="SELL", order_type="LIMIT", quantity=p.quantity,
                       price=price, client_order_id=cid)
    _add_order(s, oid, req, cid, at)
    s.protections[p.id] = replace(p, status="ORDERED", triggered_leg=leg, order_id=oid)


def _on_protection_canceled(s: State, ev: dict, at: datetime) -> None:
    p = _protection(s, ev, at)
    if p.status != "WATCHING":
        raise _bad(f"protection {p.id} is {p.status}, it cannot be canceled"
                   + (": close its order instead" if p.status == "ORDERED" else ""))
    _end_protection(s, p, "CANCELED", _str(ev, "reason", optional=True), at)


def _on_protection_expired(s: State, ev: dict, at: datetime) -> None:
    p = _protection(s, ev, at)
    if p.status != "WATCHING":
        raise _bad(f"protection {p.id} is {p.status}, it cannot expire"
                   + (": close its order instead" if p.status == "ORDERED" else ""))
    _end_protection(s, p, "EXPIRED", _str(ev, "reason", optional=True), at)


def _on_position_status(s: State, ev: dict, at: datetime) -> None:
    symbol = _str(ev, "symbol")
    status = ev.get("status")
    if status not in POSITION_FLAGS:
        raise _bad(f"unknown position status {status!r}")
    pos = s.positions.get(symbol)
    if pos is None:
        raise _bad(f"no position in {symbol}")
    pos.flag = status
    pos.lost_at = at


def _on_position_adopted(s: State, ev: dict, at: datetime) -> None:
    symbol = _str(ev, "symbol")
    q = _int(ev, "quantity")
    avg = _money(ev, "avg_price")
    if q <= 0 or avg <= 0:
        raise _bad("an adopted position needs a positive quantity and average price")
    pos = s.positions.get(symbol)
    if pos is None:
        pos = s.positions[symbol] = Position(symbol, 0, Decimal(0), Decimal(0))
    pos.avg_price = (pos.avg_price * pos.qty + avg * q) / (pos.qty + q)
    pos.qty += q
    pos.cost += avg * q
    pos.lost_at = at


def _on_position_reduced(s: State, ev: dict, at: datetime) -> None:
    symbol = _str(ev, "symbol")
    q = _int(ev, "quantity")
    pos = s.positions.get(symbol)
    if pos is None or q > pos.qty:
        raise _bad(f"cannot take {q} {symbol} out: {pos.qty if pos else 0} held")
    if s.active_protection(symbol) is not None:
        raise _bad(f"{symbol} has an active protection: end it before taking shares out")
    remaining = pos.cost * (pos.qty - q) / pos.qty
    pos.qty -= q
    pos.cost = remaining
    pos.lost_at = at
    if pos.qty == 0:
        del s.positions[symbol]


def _on_manual_resolved(s: State, ev: dict, at: datetime) -> None:
    if ev.get("outcome") not in RESOLUTIONS:
        raise _bad(f"unknown outcome {ev.get('outcome')!r}")
    if ("order_id" in ev) == ("protection_id" in ev):
        raise _bad("manual_resolved names one order or one protection")
    if "order_id" in ev:
        _order(s, ev)
    else:
        _protection(s, ev, at)


def _on_incident(s: State, ev: dict, at: datetime) -> None:
    kind = ev.get("kind")
    if kind not in INCIDENT_KINDS:
        raise _bad(f"unknown incident kind {kind!r}")
    detail = ev.get("detail", "")
    if not isinstance(detail, str):
        raise _bad("incident detail must be a string")
    s.incidents.append(Incident(kind, detail, at))


_HANDLERS: dict[str, Callable[[State, dict, datetime], None]] = {
    "start": _on_start,
    "order_created": _on_order_created,
    "order_fill": _on_order_fill,
    "order_canceled": _on_order_canceled,
    "order_rejected": _on_order_rejected,
    "protection_registered": _on_protection_registered,
    "protection_triggered": _on_protection_triggered,
    "protection_canceled": _on_protection_canceled,
    "protection_expired": _on_protection_expired,
    "position_status": _on_position_status,
    "position_adopted": _on_position_adopted,
    "position_reduced": _on_position_reduced,
    "manual_resolved": _on_manual_resolved,
    "incident": _on_incident,
}


def _finish(s: State) -> State:
    """Derive each position's status. A flag wins; `protected` needs a WATCHING protection
    covering exactly the held quantity."""
    for pos in s.positions.values():
        p = s.protections.get(pos.protection) if pos.protection else None
        if pos.flag:
            pos.status = pos.flag
        elif p is not None and p.status == "WATCHING":
            pos.status = "protected" if p.quantity == pos.qty else "partially_protected"
        elif p is not None and p.status == "ORDERED":
            pos.status = "exiting"
        else:
            pos.status = "unprotected"
    return s


# --- encoding ------------------------------------------------------------------

def _canonical(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def _digest(record: dict) -> str:
    return hashlib.sha256(_canonical(record).encode("utf-8")).hexdigest()[:16]


def _plain(value, where: str = "event"):
    """Event values as JSON-safe plain data: Decimal -> str, datetime/date -> ISO."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        raise TypeError(f"{where}: floats are not allowed in the ledger, use Decimal or int")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{where}: amount must be finite")
        return str(value)
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{where}: time must carry a zone")
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"{where}: keys must be strings")
            out[k] = _plain(v, f"{where}.{k}")
        return out
    if isinstance(value, (list, tuple)):
        return [_plain(v, where) for v in value]
    raise TypeError(f"{where}: unsupported value {type(value).__name__}")


def _no_float(text: str):
    raise ValueError(f"float {text!r} in ledger")


def _decode(line: bytes, n: int, expect_seq: int) -> dict:
    try:
        rec = json.loads(line.decode("utf-8"), parse_float=_no_float, parse_constant=_no_float)
    except (ValueError, UnicodeDecodeError) as e:
        raise LedgerError(f"ledger line {n}: unreadable ({e})") from None
    if not isinstance(rec, dict):
        raise LedgerError(f"ledger line {n}: not an object")
    h = rec.pop("h", None)
    if h != _digest(rec):
        raise LedgerError(f"ledger line {n}: checksum mismatch")
    if rec.get("seq") != expect_seq or isinstance(rec.get("seq"), bool):
        raise LedgerError(f"ledger line {n}: sequence {rec.get('seq')!r}, expected {expect_seq}")
    return rec


def _replay(committed: bytes, starting_cash: int) -> State:
    s = State(cash=Decimal(starting_cash), start_cash=Decimal(starting_cash))
    if not committed:
        return s
    for n, line in enumerate(committed.split(b"\n")[:-1], start=1):
        rec = _decode(line, n, n)
        try:
            _apply(s, rec)
        except LedgerError as e:
            raise LedgerError(f"ledger line {n}: {e}") from None
    return _finish(s)


# --- locking & I/O -------------------------------------------------------------

_thread_locks: dict[str, threading.Lock] = {}
_thread_locks_guard = threading.Lock()
_held = threading.local()


def _thread_lock(key: str) -> threading.Lock:
    with _thread_locks_guard:
        return _thread_locks.setdefault(key, threading.Lock())


def _held_keys() -> set[str]:
    keys = getattr(_held, "keys", None)
    if keys is None:
        keys = _held.keys = set()
    return keys


def _sync(fd: int) -> None:
    if sys.platform == "darwin":
        try:
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
        except OSError:
            pass  # file systems without full sync still get fsync below
    os.fsync(fd)


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as e:  # some file systems refuse directory fsync
        if e.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EBADF):
            raise
    finally:
        os.close(fd)


def _read_all(fd: int) -> bytes:
    os.lseek(fd, 0, os.SEEK_SET)
    chunks = []
    while True:
        b = os.read(fd, 1 << 20)
        if not b:
            return b"".join(chunks)
        chunks.append(b)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def _exists(path: Path) -> bool:
    try:
        os.stat(path)
    except FileNotFoundError:
        return False
    except OSError as e:
        raise LedgerError(f"cannot check {path.name}: {e}") from None
    return True


class Ledger:
    def __init__(self, path: str | Path | None = None, *,
                 clock: Callable[[], datetime] | None = None,
                 starting_cash: int | None = None):
        self.path = Path(path) if path is not None else default_path()
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.marker_path = marker_path(self.path)
        self._key = os.path.realpath(self.lock_path)
        self.clock = clock or (lambda: datetime.now(KST))
        self.starting_cash = check_positive_int(
            configured_cash() if starting_cash is None else starting_cash, "starting_cash")

    # -- locking
    @contextmanager
    def _locked(self, exclusive: bool) -> Iterator[None]:
        held = _held_keys()
        if self._key in held:
            raise RuntimeError("nested ledger call while this thread holds the ledger lock; "
                               "use the state passed to the callback")
        with _thread_lock(self._key):
            held.add(self._key)
            try:
                if exclusive:
                    self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                elif not self.lock_path.parent.exists():
                    yield  # nothing written yet: nothing to read under a lock
                    return
                fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
                    yield
                finally:
                    os.close(fd)  # releases the flock
            finally:
                held.discard(self._key)

    def _now(self) -> datetime:
        t = self.clock()
        if not isinstance(t, datetime) or t.tzinfo is None or t.utcoffset() is None:
            raise ValueError("ledger clock must return a time with a zone")
        return t

    def _check_marker(self, committed: bytes) -> None:
        if not committed and _exists(self.marker_path):
            raise LedgerError("the ledger is missing or empty but it was started before "
                              f"({self.marker_path.name} exists): restore it, do not reset")

    # -- reading
    def _committed(self) -> bytes:
        try:
            with self._locked(exclusive=False):
                try:
                    data = self.path.read_bytes()
                except FileNotFoundError:
                    data = b""
                committed = data[: data.rfind(b"\n") + 1]
                self._check_marker(committed)
        except OSError as e:
            raise LedgerError(f"ledger cannot be read: {e}") from None
        return committed

    def state(self) -> State:
        return _replay(self._committed(), self.starting_cash)

    def events(self, limit: int) -> list[dict]:
        """The last `limit` events as written, newest first (for the pages). The whole file
        is checked first, as for `state()`."""
        committed = self._committed()
        _replay(committed, self.starting_cash)
        lines = committed.split(b"\n")[:-1][-limit:]
        return [{k: v for k, v in json.loads(line).items() if k != "h"}
                for line in reversed(lines)]

    def try_state(self) -> State | LedgerError:
        try:
            return self.state()
        except LedgerError as e:
            return e

    # -- writing
    def _normalize(self, event: dict, now: datetime) -> dict:
        if not isinstance(event, dict):
            raise TypeError("event must be a dict")
        if "seq" in event or "h" in event:
            raise ValueError("seq and h are set by the ledger")
        ev = dict(event)
        if ev.get("at") is None:
            if ev.get("type") == "order_fill":
                raise LedgerError("order_fill needs an explicit 'at' (retries must repeat it)")
            ev["at"] = now
        rec = json.loads(_canonical(_plain(ev)))  # exactly what replay will see
        if _at(rec) > now:
            raise LedgerError(f"event dated {rec['at']} is later than the ledger clock "
                              f"{now.isoformat()}")
        return rec

    @staticmethod
    def _stamp(state: State, rec: dict) -> dict:
        rec = {**rec, "seq": state.seq + 1}
        _apply(state, rec)
        return rec

    def _transact(self, build: Callable[[State], tuple[list[dict], object]]):
        """Under the exclusive lock: drop a torn tail, replay, let `build` decide the events,
        apply them to the replayed state (refusing on any invariant), then write + fsync."""
        with self._locked(exclusive=True):
            now = self._now()
            existed = self.path.exists()
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                if not existed:
                    os.fchmod(fd, 0o600)
                    _sync_dir(self.path.parent)
                data = _read_all(fd)
                cut = data.rfind(b"\n") + 1
                self._check_marker(data[:cut])
                state = _replay(data[:cut], self.starting_cash)
                events, result = build(state)
                recs = [self._normalize(ev, now) for ev in events]
                fresh, duplicates = [], 0
                for rec in recs:
                    fid = rec.get("fill_id") if rec.get("type") == "order_fill" else None
                    if isinstance(fid, str) and fid in state.fill_ids:
                        if _fill_key(rec) != state.fill_ids[fid]:
                            raise LedgerError(f"fill id {fid!r} was used for a different fill")
                        duplicates += 1
                    else:
                        fresh.append(rec)
                if duplicates and fresh:
                    raise LedgerError("a batch mixes already-recorded fills with new events")
                if not fresh:
                    return state, result
                pending = []
                if state.seq == 0:
                    # A caller may stamp its event a moment before the clock is read here:
                    # the start never lands after the first event. Older events stay refused.
                    first = min(_at(rec) for rec in fresh)
                    begin = first if now - START_SKEW <= first < now else now
                    pending.append(self._stamp(state, {"type": "start", "at": begin.isoformat(),
                                                       "cash": self.starting_cash}))
                pending.extend(self._stamp(state, rec) for rec in fresh)
                if cut < len(data):
                    os.ftruncate(fd, cut)
                    _sync(fd)
                _write_all(fd, b"".join(
                    (_canonical({**r, "h": _digest(r)}) + "\n").encode("utf-8")
                    for r in pending))
                _sync(fd)
            finally:
                os.close(fd)
            if not _exists(self.marker_path):
                mfd = os.open(self.marker_path, os.O_WRONLY | os.O_CREAT, 0o600)
                try:
                    os.fsync(mfd)
                finally:
                    os.close(mfd)
                _sync_dir(self.path.parent)
            return _finish(state), result

    def append(self, event: dict) -> State:
        """Validate, apply and write one event; returns the new state. An identical repeat of
        an already-recorded fill (same fill_id) is ignored."""
        state, _ = self._transact(lambda s: ([event], None))
        return state

    def append_many(self, events: Iterable[dict]) -> State:
        """Several events validated together (any refusal → nothing written) and written with
        one write + fsync. A crash during that write may keep only complete leading lines of
        the batch; each is individually valid, so the replay fails safe (see module doc)."""
        events = list(events)
        if not events:
            raise ValueError("append_many needs at least one event")
        state, _ = self._transact(lambda s: (events, None))
        return state

    def transact(self, build: Callable[[State], list[dict]]) -> State:
        """Decide events from the state under the exclusive lock: `build(state)` gets a copy of
        the replayed state and returns the events to write (validated together like
        `append_many`; an empty list writes nothing). It must not call the ledger. Returns the
        new state. Use `triggered_order_id` for the id a `protection_triggered` in the batch
        will get."""
        def run(state: State):
            events = build(deepcopy(state))
            if not isinstance(events, list):
                raise TypeError("build must return a list of events")
            return events, None
        state, _ = self._transact(run)
        return state

    def create_order(self, token: str, request: OrderRequest, *,
                     check: Callable[[State], list[str]] | None = None,
                     at: datetime | None = None,
                     then: Callable[[str], list[dict]] | None = None) -> tuple[Order, bool]:
        """Atomic check-and-append. A token seen before returns its existing order and False
        when the request is the same, and raises TokenReused when it differs. `check(state)`
        gets a copy of the in-transaction state and runs under the same lock (it must not call
        the ledger: that raises RuntimeError); any reasons raise OrderRefused and nothing is
        written. `then(order_id)` may return follow-up events (e.g. the immediate fill of a
        market order) written in the same batch; it is not called for a repeated token."""
        if not isinstance(request, OrderRequest):
            raise TypeError("request must be an OrderRequest")
        cid = client_order_id_for(token)
        if request.client_order_id not in (None, cid):
            raise ValueError("request.client_order_id does not match the token")

        def build(state: State):
            if cid in state.used_tokens:
                o = state.orders[state.used_tokens[cid]]
                if (o.symbol, o.side, o.order_type, o.quantity, o.price, o.time_in_force) != (
                        request.symbol, request.side, request.order_type, request.quantity,
                        request.price, request.time_in_force):
                    raise TokenReused("this token was already used for a different order")
                return [], (o, False)
            if check is not None:
                reasons = check(deepcopy(state))
                if reasons:
                    raise OrderRefused(reasons)
            oid = f"paper-{state.seq + 1 if state.seq else 2}"
            ev = {"type": "order_created", "order_id": oid, "client_order_id": cid,
                  "symbol": request.symbol, "side": request.side,
                  "order_type": request.order_type, "quantity": request.quantity,
                  "price": request.price, "time_in_force": request.time_in_force}
            if at is not None:
                ev["at"] = at
            extra = list(then(oid)) if then is not None else []
            return [ev, *extra], oid

        state, result = self._transact(build)
        if isinstance(result, tuple):
            return result
        return state.orders[result], True


__all__ = ["Ledger", "LedgerError", "OrderRefused", "TokenReused", "State", "Position",
           "ProtectionRecord", "Incident", "client_order_id_for", "triggered_order_id", "default_path", "marker_path",
           "kst_day", "STARTING_CASH", "POSITION_FLAGS", "INCIDENT_KINDS"]
