"""Paper ledger: the single source of truth for paper cash, positions, orders and protections.

Append-only JSON lines at `data/app/paper/ledger.jsonl`. Every line is one event:

    {"type": ..., "at": "<tz-aware ISO time>", "seq": n, "h": "<sha256 prefix>", ...fields}

Crash and concurrency rules:
- A line is committed only once it ends in "\\n". Bytes after the last newline are a torn write
  (the process died mid-append): readers ignore them, the next appender truncates them (under
  the exclusive lock) before writing. Readers never truncate.
- Any committed line that does not parse, has a wrong hash, breaks the seq chain, carries a
  float, or violates a ledger invariant raises `LedgerError`. Nothing more can be appended
  until a human repairs the file; `limits.check_buy` refuses every buy meanwhile.
- Appends are serialised across threads (a per-file `threading.Lock`) and processes
  (`fcntl.flock` on `<ledger>.lock`), and each is written with one `os.write`, then
  `F_FULLFSYNC` (darwin) + `os.fsync`. Each append replays the file and applies the new
  events to that state first, so a rejected event never reaches the file.
- Amounts are ints (whole won, quantities) or Decimal strings; floats are refused on write
  and on read.

Event vocabulary (all carry `at`):
- `start` cash                                  — first line, written automatically
- `order_created` order_id client_order_id symbol side order_type quantity price time_in_force
- `order_fill` order_id quantity price commission tax
                                                — buy: cash -= q·p + commission + tax;
                                                  sell: cash += q·p − commission − tax;
                                                  realized P/L per KST day of `at`
- `order_canceled` order_id [reason]            — also DAY-order expiry (reason "expired")
- `order_rejected` order_id [reason]
- `protection_registered` protection_id symbol quantity client_order_id expire_date first second
- `protection_triggered` protection_id leg ("first"|"second") [order_id]
- `protection_completed` / `protection_canceled` / `protection_expired` protection_id [reason]
- `position_status` symbol status               — `unprotected`, `out_of_range`,
                                                  `stop_unfilled`, `protection_failed`
- `incident` kind detail                        — engine_error, unprotected,
                                                  reconcile_mismatch, monitoring_gap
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
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable, Iterator
from zoneinfo import ZoneInfo

from autotrade.app.paper.types import (ORDER_TYPES, SIDES, Leg, Order, OrderRequest,
                                       check_client_order_id, check_positive_int, check_symbol)
from autotrade.data.store import data_root

KST = ZoneInfo("Asia/Seoul")
STARTING_CASH = 100_000

POSITION_FLAGS = ("unprotected", "out_of_range", "stop_unfilled", "protection_failed")
INCIDENT_KINDS = ("engine_error", "unprotected", "reconcile_mismatch", "monitoring_gap")
ACTIVE_PROTECTION = ("WATCHING", "ORDERED")


class LedgerError(Exception):
    """The ledger cannot be trusted (corrupt committed line or broken invariant)."""


class OrderRefused(Exception):
    """`create_order(check=...)` returned reasons: nothing was written."""

    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = list(reasons)


def client_order_id_for(token: str) -> str:
    """Toss-format idempotency key: `p-` + first 32 hex of SHA-256(token) (34 chars)."""
    if not isinstance(token, str) or not token:
        raise ValueError("token must be a non-empty string")
    return "p-" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:32]


def default_path() -> Path:
    return data_root() / "app" / "paper" / "ledger.jsonl"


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
    status: str = "unprotected"  # derived: protected | exiting | <flag> | unprotected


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
    seq: int = 0

    def open_orders(self, side: str | None = None) -> list[Order]:
        return [o for o in self.orders.values()
                if o.is_open and (side is None or o.side == side)]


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
    handler(s, ev, at)
    s.seq = ev["seq"]


def _on_start(s: State, ev: dict, at: datetime) -> None:
    s.cash = _money(ev, "cash")


def _order(s: State, ev: dict) -> Order:
    oid = _str(ev, "order_id")
    if oid not in s.orders:
        raise _bad(f"unknown order {oid!r}")
    return s.orders[oid]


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
    if oid in s.orders:
        raise _bad(f"duplicate order id {oid!r}")
    if cid in s.used_tokens:
        raise _bad(f"duplicate client order id {cid!r}")
    s.orders[oid] = Order(id=oid, client_order_id=cid, symbol=req.symbol, side=req.side,
                          order_type=req.order_type, quantity=req.quantity, price=req.price,
                          time_in_force=req.time_in_force, status="PENDING", created_at=at)
    s.used_tokens[cid] = oid


def _on_order_fill(s: State, ev: dict, at: datetime) -> None:
    o = _order(s, ev)
    q, p = _int(ev, "quantity"), _int(ev, "price")
    commission, tax = _money(ev, "commission"), _money(ev, "tax")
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
        proceeds = gross - commission - tax
        remaining_cost = pos.cost * (pos.qty - q) / pos.qty
        removed = pos.cost - remaining_cost
        s.cash += proceeds
        s.realized[day] = s.realized.get(day, Decimal(0)) + proceeds - removed
        pos.qty -= q
        pos.cost = remaining_cost
        if pos.qty == 0:
            del s.positions[o.symbol]
    filled = o.filled_quantity + q
    s.orders[o.id] = replace(o, filled_quantity=filled, filled_amount=o.filled_amount + gross,
                             commission=o.commission + commission, tax=o.tax + tax,
                             status="FILLED" if filled == o.quantity else "PARTIAL_FILLED")


def _on_order_canceled(s: State, ev: dict, at: datetime) -> None:
    o = _order(s, ev)
    if not o.is_open:
        raise _bad(f"order {o.id} is {o.status}, it cannot be canceled")
    s.orders[o.id] = replace(o, status="CANCELED", reason=_str(ev, "reason", optional=True))


def _on_order_rejected(s: State, ev: dict, at: datetime) -> None:
    o = _order(s, ev)
    if o.status != "PENDING" or o.filled_quantity:
        raise _bad(f"order {o.id} is {o.status}, it cannot be rejected")
    s.orders[o.id] = replace(o, status="REJECTED", reason=_str(ev, "reason", optional=True))


def _protection(s: State, ev: dict) -> ProtectionRecord:
    pid = _str(ev, "protection_id")
    if pid not in s.protections:
        raise _bad(f"unknown protection {pid!r}")
    return s.protections[pid]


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
    if pid in s.protections:
        raise _bad(f"duplicate protection id {pid!r}")
    pos = s.positions.get(symbol)
    if pos is None or qty > pos.qty:
        raise _bad(f"protection {pid} covers {qty} {symbol} but {pos.qty if pos else 0} held")
    if any(p.active and p.symbol == symbol for p in s.protections.values()):
        raise _bad(f"{symbol} already has an active protection")
    s.protections[pid] = ProtectionRecord(pid, symbol, qty, cid, expire, first, second,
                                          "WATCHING", at)
    pos.protection = pid
    pos.flag = None


def _end_protection(s: State, p: ProtectionRecord, status: str, reason: str | None) -> None:
    s.protections[p.id] = replace(p, status=status, reason=reason)
    pos = s.positions.get(p.symbol)
    if pos is not None and pos.protection == p.id:
        pos.protection = None


def _on_protection_triggered(s: State, ev: dict, at: datetime) -> None:
    p = _protection(s, ev)
    leg = ev.get("leg")
    if leg not in ("first", "second"):
        raise _bad("leg must be 'first' or 'second'")
    if p.status != "WATCHING":
        raise _bad(f"protection {p.id} is {p.status}, it cannot trigger")
    oid = _str(ev, "order_id", optional=True)
    s.protections[p.id] = replace(p, status="ORDERED", triggered_leg=leg, order_id=oid)


def _on_protection_completed(s: State, ev: dict, at: datetime) -> None:
    p = _protection(s, ev)
    if p.status != "ORDERED":
        raise _bad(f"protection {p.id} is {p.status}, it cannot complete")
    _end_protection(s, p, "COMPLETED", _str(ev, "reason", optional=True))


def _on_protection_canceled(s: State, ev: dict, at: datetime) -> None:
    p = _protection(s, ev)
    if not p.active:
        raise _bad(f"protection {p.id} is {p.status}, it cannot be canceled")
    _end_protection(s, p, "CANCELED", _str(ev, "reason", optional=True))


def _on_protection_expired(s: State, ev: dict, at: datetime) -> None:
    p = _protection(s, ev)
    if not p.active:
        raise _bad(f"protection {p.id} is {p.status}, it cannot expire")
    _end_protection(s, p, "EXPIRED", _str(ev, "reason", optional=True))


def _on_position_status(s: State, ev: dict, at: datetime) -> None:
    symbol = _str(ev, "symbol")
    status = ev.get("status")
    if status not in POSITION_FLAGS:
        raise _bad(f"unknown position status {status!r}")
    pos = s.positions.get(symbol)
    if pos is None:
        raise _bad(f"no position in {symbol}")
    pos.flag = status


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
    "protection_completed": _on_protection_completed,
    "protection_canceled": _on_protection_canceled,
    "protection_expired": _on_protection_expired,
    "position_status": _on_position_status,
    "incident": _on_incident,
}


def _finish(s: State) -> State:
    """Derive each position's status from its protection and flag."""
    for pos in s.positions.values():
        p = s.protections.get(pos.protection) if pos.protection else None
        if p is not None and p.status == "WATCHING":
            pos.status = "protected"
        elif p is not None and p.status == "ORDERED":
            pos.status = pos.flag or "exiting"
        else:
            pos.status = pos.flag or "unprotected"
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
    s = State(cash=Decimal(starting_cash))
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


def _thread_lock(key: str) -> threading.Lock:
    with _thread_locks_guard:
        return _thread_locks.setdefault(key, threading.Lock())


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


class Ledger:
    def __init__(self, path: str | Path | None = None, *,
                 clock: Callable[[], datetime] | None = None,
                 starting_cash: int = STARTING_CASH):
        self.path = Path(path) if path is not None else default_path()
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self.clock = clock or (lambda: datetime.now(KST))
        self.starting_cash = check_positive_int(starting_cash, "starting_cash")

    # -- locking
    @contextmanager
    def _locked(self, exclusive: bool) -> Iterator[None]:
        with _thread_lock(str(self.lock_path.resolve())):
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

    def _now(self) -> datetime:
        t = self.clock()
        if not isinstance(t, datetime) or t.tzinfo is None or t.utcoffset() is None:
            raise ValueError("ledger clock must return a time with a zone")
        return t

    # -- reading
    def state(self) -> State:
        try:
            with self._locked(exclusive=False):
                try:
                    data = self.path.read_bytes()
                except FileNotFoundError:
                    data = b""
        except OSError as e:
            raise LedgerError(f"ledger cannot be read: {e}") from None
        return _replay(data[: data.rfind(b"\n") + 1], self.starting_cash)

    def try_state(self) -> State | LedgerError:
        try:
            return self.state()
        except LedgerError as e:
            return e

    # -- writing
    def _transact(self, build: Callable[[State], tuple[list[dict], object]]):
        """Under the exclusive lock: drop a torn tail, replay, let `build` decide the events,
        apply them to the replayed state (refusing on any invariant), then write + fsync."""
        with self._locked(exclusive=True):
            existed = self.path.exists()
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                if not existed:
                    os.fchmod(fd, 0o600)
                    _sync_dir(self.path.parent)
                data = _read_all(fd)
                cut = data.rfind(b"\n") + 1
                state = _replay(data[:cut], self.starting_cash)
                pending: list[dict] = []
                if state.seq == 0:
                    pending.append(self._record(state, {"type": "start",
                                                        "cash": self.starting_cash}))
                events, result = build(state)
                for ev in events:
                    pending.append(self._record(state, ev))
                if not events:
                    return state, result
                if cut < len(data):
                    os.ftruncate(fd, cut)
                    _sync(fd)
                _write_all(fd, b"".join(
                    (_canonical({**r, "h": _digest(r)}) + "\n").encode("utf-8")
                    for r in pending))
                _sync(fd)
                return _finish(state), result
            finally:
                os.close(fd)

    def _record(self, state: State, event: dict) -> dict:
        """Validate `event`, stamp seq (and `at` if missing), and apply it to `state`."""
        if not isinstance(event, dict):
            raise TypeError("event must be a dict")
        if "seq" in event or "h" in event:
            raise ValueError("seq and h are set by the ledger")
        ev = dict(event)
        if ev.get("at") is None:
            ev["at"] = self._now()
        rec = _plain(ev)
        rec["seq"] = state.seq + 1
        # json round trip: exactly what replay will see
        rec = json.loads(_canonical(rec))
        _apply(state, rec)
        return rec

    def append(self, event: dict) -> State:
        state, _ = self._transact(lambda s: ([event], None))
        return state

    def create_order(self, token: str, request: OrderRequest, *,
                     check: Callable[[State], list[str]] | None = None
                     ) -> tuple[Order, bool]:
        """Atomic check-and-append. A token seen before returns its existing order and False
        (even if `request` differs, like Toss's clientOrderId). `check(state)` runs under the
        same lock; any reasons raise OrderRefused and nothing is written."""
        if not isinstance(request, OrderRequest):
            raise TypeError("request must be an OrderRequest")
        cid = client_order_id_for(token)
        if request.client_order_id not in (None, cid):
            raise ValueError("request.client_order_id does not match the token")

        def build(state: State):
            if cid in state.used_tokens:
                return [], (state.orders[state.used_tokens[cid]], False)
            if check is not None:
                reasons = check(deepcopy(state))
                if reasons:
                    raise OrderRefused(reasons)
            oid = f"paper-{state.seq + 1}"
            return [{"type": "order_created", "order_id": oid, "client_order_id": cid,
                     "symbol": request.symbol, "side": request.side,
                     "order_type": request.order_type, "quantity": request.quantity,
                     "price": request.price, "time_in_force": request.time_in_force}], oid

        state, result = self._transact(build)
        if isinstance(result, tuple):
            return result
        return state.orders[result], True


__all__ = ["Ledger", "LedgerError", "OrderRefused", "State", "Position", "ProtectionRecord",
           "Incident", "client_order_id_for", "default_path", "kst_day", "STARTING_CASH",
           "POSITION_FLAGS", "INCIDENT_KINDS", "SIDES", "ORDER_TYPES"]
