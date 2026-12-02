"""Paper ledger: append-only JSON lines, crash-safe replay, idempotent order creation."""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import re
import threading
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from autotrade.app.paper import ledger as ledger_mod
from autotrade.app.paper.ledger import Ledger, LedgerError, OrderRefused, client_order_id_for
from autotrade.app.paper.types import ConditionalRequest, Leg, Order, OrderRequest

KST = ZoneInfo("Asia/Seoul")
D = Decimal
T0 = datetime(2026, 12, 2, 9, 30, tzinfo=KST)


def clock_at(t: datetime):
    return lambda: t


def buy(symbol="005930", qty=2, price=10000, order_type="LIMIT"):
    return OrderRequest(symbol=symbol, side="BUY", order_type=order_type, quantity=qty,
                        price=price if order_type == "LIMIT" else None)


def fill(order_id, qty, price, commission="0", tax="0", at=T0):
    return {"type": "order_fill", "order_id": order_id, "quantity": qty, "price": price,
            "commission": commission, "tax": tax, "at": at}


def protect(pid, symbol, qty, at=T0):
    return {"type": "protection_registered", "protection_id": pid, "symbol": symbol,
            "quantity": qty, "client_order_id": f"c-{pid}", "expire_date": "2027-03-02",
            "first": {"order_side": "SELL", "trigger_price": 10600, "order_price": 10600},
            "second": {"order_side": "SELL", "trigger_price": 9700, "order_price": 9650},
            "at": at}


@pytest.fixture
def path(tmp_path):
    return tmp_path / "app" / "paper" / "ledger.jsonl"


def lines(path):
    return path.read_bytes().split(b"\n")


# --- types ---------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    dict(quantity=0), dict(quantity=-1), dict(quantity=1.0), dict(quantity=True),
    dict(quantity="1"), dict(symbol="5930"), dict(symbol="005930\n"), dict(symbol="00593a"),
    dict(side="buy"), dict(order_type="STOP"), dict(price=None), dict(price=10000.0),
    dict(price=0), dict(price=True), dict(time_in_force="CLS"),
    dict(client_order_id="x" * 37), dict(client_order_id="a b"), dict(client_order_id=""),
    dict(client_order_id="ok\n"),
])
def test_order_request_rejects_invalid(kwargs):
    base = dict(symbol="005930", side="BUY", order_type="LIMIT", quantity=1, price=10000)
    base.update(kwargs)
    with pytest.raises(ValueError):
        OrderRequest(**base)


def test_order_request_market_forbids_price_and_accepts_valid():
    with pytest.raises(ValueError):
        OrderRequest(symbol="005930", side="BUY", order_type="MARKET", quantity=1, price=10000)
    r = OrderRequest(symbol="0059A0", side="SELL", order_type="MARKET", quantity=3)
    assert r.price is None and r.time_in_force == "DAY" and r.client_order_id is None
    ok = OrderRequest(symbol="005930", side="BUY", order_type="LIMIT", quantity=1, price=10000,
                      client_order_id="A-z_9" * 7 + "x")
    assert len(ok.client_order_id) == 36


def test_conditional_request_validation():
    take, stop = Leg("SELL", 10600, 10600), Leg("SELL", 9700, 9650)
    c = ConditionalRequest(symbol="005930", quantity=2, client_order_id="p-1",
                           expire_date=date(2027, 3, 2), first=take, second=stop)
    assert c.type == "OCO" and c.order_type == "LIMIT"
    with pytest.raises(ValueError):
        Leg("BUY", 10600, 10600)
    with pytest.raises(ValueError):
        Leg("SELL", 10600.0, 10600)
    with pytest.raises(ValueError):
        ConditionalRequest(symbol="005930", quantity=0, client_order_id="p-1",
                           expire_date=date(2027, 3, 2), first=take, second=stop)
    with pytest.raises(ValueError):
        ConditionalRequest(symbol="005930", quantity=1, client_order_id="p-1",
                           expire_date=date(2027, 3, 2), first=take, second=stop, type="OTO")
    with pytest.raises(ValueError):
        ConditionalRequest(symbol="005930", quantity=1, client_order_id="p-1",
                           expire_date="2027-03-02", first=take, second=stop)


# --- client order id -------------------------------------------------------------

def test_client_order_id_is_p_plus_32_hex_of_sha256():
    cid = client_order_id_for("tok-1")
    assert cid == "p-" + hashlib.sha256(b"tok-1").hexdigest()[:32]
    assert len(cid) == 34 and re.fullmatch(r"[A-Za-z0-9_-]{1,36}", cid)


# --- replay -------------------------------------------------------------------

def test_empty_ledger_has_starting_cash(path):
    s = Ledger(path).state()
    assert s.cash == D("100000") and s.positions == {} and s.orders == {}
    assert not path.exists()  # reading never creates the file


def test_replay_reproduces_state(path):
    led = Ledger(path, clock=clock_at(T0))
    order, new = led.create_order("tok-1", buy(qty=3, price=10000))
    assert new and order.status == "PENDING" and order.client_order_id == client_order_id_for("tok-1")
    led.append(fill(order.id, 1, 10000, commission="1.5"))
    led.append(fill(order.id, 2, 9990, commission="2.997"))
    led.append(protect("pr-1", "005930", 3))
    sell, _ = led.create_order("tok-2", OrderRequest(symbol="005930", side="SELL",
                                                     order_type="LIMIT", quantity=1, price=11000))
    led.append(fill(sell.id, 1, 11000, commission="1.65", tax="22"))
    led.append({"type": "incident", "kind": "monitoring_gap", "detail": "09:31-09:33", "at": T0})

    s1 = led.state()
    s2 = Ledger(path).state()
    assert s1 == s2
    # cash: 100000 - (10000 + 1.5) - (2*9990 + 2.997) + (11000 - 1.65 - 22)
    assert s2.cash == D("100000") - D("10001.5") - D("19982.997") + D("10976.35")
    pos = s2.positions["005930"]
    assert pos.qty == 2
    assert pos.avg_price == (D(10000) + D(19980)) / 3
    full_cost = D("10001.5") + D("19982.997")
    assert pos.cost == full_cost * 2 / 3
    assert s2.orders[order.id].status == "FILLED" and s2.orders[order.id].filled_quantity == 3
    assert s2.orders[sell.id].status == "FILLED"
    # the cost basis removed by the sale is exactly what left the position
    assert s2.realized[T0.date()] == D("10976.35") - (full_cost - pos.cost)
    assert s2.bought[T0.date()] == full_cost
    assert s2.used_tokens == {client_order_id_for("tok-1"): order.id,
                              client_order_id_for("tok-2"): sell.id}
    assert [i.kind for i in s2.incidents] == ["monitoring_gap"]
    assert s2.protections["pr-1"].status == "WATCHING"


def test_amounts_are_stored_as_strings_or_ints_never_floats(path):
    led = Ledger(path, clock=clock_at(T0))
    order, _ = led.create_order("tok-1", buy(qty=1))
    with pytest.raises((TypeError, ValueError)):
        led.append(fill(order.id, 1, 10000, commission=1.5))
    with pytest.raises((TypeError, ValueError)):
        led.append({"type": "incident", "kind": "engine_error", "detail": "x", "n": 0.1})
    text = path.read_text()
    assert "1.5" not in text and "order_fill" not in text
    led.append(fill(order.id, 1, 10000, commission=D("1.5")))
    rec = json.loads(lines(path)[-2])
    assert rec["commission"] == "1.5" and rec["price"] == 10000


def test_file_is_private_and_every_append_is_fsynced(path, monkeypatch):
    calls = []
    real = os.fsync
    monkeypatch.setattr(ledger_mod.os, "fsync", lambda fd: (calls.append(fd), real(fd))[1])
    led = Ledger(path, clock=clock_at(T0))
    led.append({"type": "incident", "kind": "engine_error", "detail": "a"})
    n = len(calls)
    assert n >= 1
    led.append({"type": "incident", "kind": "engine_error", "detail": "b"})
    assert len(calls) > n
    assert (path.stat().st_mode & 0o777) == 0o600


# --- crash tolerance ------------------------------------------------------------

def test_torn_tail_is_ignored_then_truncated_before_next_append(path):
    led = Ledger(path, clock=clock_at(T0))
    order, _ = led.create_order("tok-1", buy(qty=1))
    before = led.state()
    good = path.read_bytes()
    with open(path, "ab") as f:
        f.write(b'{"type":"order_fill","order_id":"' + order.id.encode() + b'","quan')
    assert Ledger(path).state() == before
    assert path.read_bytes() != good  # readers never truncate
    led.append(fill(order.id, 1, 10000))
    raw = path.read_bytes()
    assert raw.startswith(good) and raw.endswith(b"\n")
    assert raw.count(b"\n") == good.count(b"\n") + 1   # torn bytes gone, one new line
    recs = [json.loads(x) for x in raw.split(b"\n") if x]
    assert [r["seq"] for r in recs] == list(range(1, len(recs) + 1))
    assert Ledger(path).state().positions["005930"].qty == 1


def test_complete_json_without_newline_is_still_torn(path):
    led = Ledger(path, clock=clock_at(T0))
    led.create_order("tok-1", buy(qty=1))
    good = path.read_bytes()
    last = json.loads(good.split(b"\n")[-2])
    last["seq"] += 1
    with open(path, "ab") as f:
        f.write(json.dumps(last).encode())  # no trailing newline: the write never finished
    assert Ledger(path).state() == Ledger(path).state()
    assert len(Ledger(path).state().orders) == 1


@pytest.mark.parametrize("damage", ["garbage", "hash", "seq_gap", "float", "last_line"])
def test_corrupt_committed_line_raises_and_blocks_appends(path, damage):
    led = Ledger(path, clock=clock_at(T0))
    order, _ = led.create_order("tok-1", buy(qty=1))
    led.append(fill(order.id, 1, 10000, commission="1"))
    led.append({"type": "incident", "kind": "engine_error", "detail": "x"})
    raw = lines(path)  # [..., b""]
    if damage == "garbage":
        raw[1] = b"\x00\x00not json"
    elif damage == "hash":
        raw[2] = raw[2].replace(b'"commission":"1"', b'"commission":"0"')
    elif damage == "seq_gap":
        del raw[2]
    elif damage == "float":
        raw[2] = raw[2].replace(b'"commission":"1"', b'"commission":1.0')
    elif damage == "last_line":
        raw[-2] = raw[-2][:-5] + b"}}}}}"
    path.write_bytes(b"\n".join(raw))
    with pytest.raises(LedgerError):
        Ledger(path).state()
    with pytest.raises(LedgerError):
        Ledger(path).append({"type": "incident", "kind": "engine_error", "detail": "y"})
    with pytest.raises(LedgerError):
        Ledger(path).create_order("tok-9", buy())
    assert isinstance(Ledger(path).try_state(), LedgerError)


def test_unknown_event_type_is_refused(path):
    led = Ledger(path, clock=clock_at(T0))
    with pytest.raises(LedgerError):
        led.append({"type": "mystery"})
    assert not path.exists() or b"mystery" not in path.read_bytes()


@pytest.mark.parametrize("bad", [
    lambda oid: fill("nope", 1, 10000),
    lambda oid: fill(oid, 3, 10000),            # more than ordered
    lambda oid: fill(oid, 1, 10010),            # buy filled above its limit
    lambda oid: fill(oid, 1, 10000, at=datetime(2026, 12, 2, 9, 30)),  # naive time
    lambda oid: protect("pr-x", "000660", 1),   # no such position
    lambda oid: {"type": "order_canceled", "order_id": "nope"},
])
def test_invariant_violations_are_refused_and_not_written(path, bad):
    led = Ledger(path, clock=clock_at(T0))
    order, _ = led.create_order("tok-1", buy(qty=2))
    size = path.stat().st_size
    with pytest.raises((LedgerError, ValueError)):
        led.append(bad(order.id))
    assert path.stat().st_size == size


def test_selling_more_than_held_is_refused(path):
    led = Ledger(path, clock=clock_at(T0))
    order, _ = led.create_order("tok-1", buy(qty=1))
    led.append(fill(order.id, 1, 10000))
    sell, _ = led.create_order("tok-2", OrderRequest(symbol="005930", side="SELL",
                                                     order_type="LIMIT", quantity=2, price=10000))
    with pytest.raises(LedgerError):
        led.append(fill(sell.id, 2, 10000))
    assert led.state().positions["005930"].qty == 1


def test_cash_can_never_go_negative(path):
    led = Ledger(path, clock=clock_at(T0), starting_cash=15000)
    order, _ = led.create_order("tok-1", buy(qty=2, price=10000))
    led.append(fill(order.id, 1, 10000))
    with pytest.raises(LedgerError):
        led.append(fill(order.id, 1, 10000))


# --- idempotent orders ------------------------------------------------------------

def test_same_token_returns_existing_order(path):
    led = Ledger(path, clock=clock_at(T0))
    a, new_a = led.create_order("tok-1", buy(qty=1))
    b, new_b = led.create_order("tok-1", buy(qty=5))
    assert new_a and not new_b and a == b and b.quantity == 1
    assert len(led.state().orders) == 1


def test_mismatched_client_order_id_is_refused(path):
    led = Ledger(path, clock=clock_at(T0))
    with pytest.raises(ValueError):
        led.create_order("tok-1", OrderRequest(symbol="005930", side="BUY", order_type="LIMIT",
                                               quantity=1, price=10000, client_order_id="other"))
    o, _ = led.create_order("tok-1", OrderRequest(
        symbol="005930", side="BUY", order_type="LIMIT", quantity=1, price=10000,
        client_order_id=client_order_id_for("tok-1")))
    assert o.client_order_id == client_order_id_for("tok-1")
    assert b"tok-1" not in path.read_bytes()  # the raw token never reaches the file


def test_check_runs_under_the_lock_and_can_refuse(path):
    led = Ledger(path, clock=clock_at(T0))
    with pytest.raises(OrderRefused) as e:
        led.create_order("tok-1", buy(), check=lambda state: ["한도 초과"])
    assert e.value.reasons == ["한도 초과"]
    assert led.state().orders == {}
    seen = []
    led.create_order("tok-2", buy(), check=lambda state: seen.append(state.cash) or [])
    assert seen == [D("100000")]


def test_same_token_from_two_threads_creates_one_order(path):
    barrier = threading.Barrier(8)
    results, errors = [], []

    def worker():
        try:
            led = Ledger(path, clock=clock_at(T0))
            barrier.wait()
            results.append(led.create_order("same-token", buy(qty=1)))
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert sum(1 for _, new in results if new) == 1
    assert len({o.id for o, _ in results}) == 1
    assert path.read_bytes().count(b'"order_created"') == 1


def _append_many(path_str: str, tag: str, n: int) -> None:
    led = Ledger(path_str, clock=lambda: datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc))
    for i in range(n):
        led.append({"type": "incident", "kind": "engine_error", "detail": f"{tag}-{i}"})


def test_appends_from_two_processes_are_serialised(path):
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_append_many, args=(str(path), tag, 25)) for tag in "ab"]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
    assert [p.exitcode for p in procs] == [0, 0]
    recs = [json.loads(x) for x in path.read_bytes().split(b"\n") if x]
    assert [r["seq"] for r in recs] == list(range(1, len(recs) + 1))
    s = Ledger(path).state()
    assert len(s.incidents) == 50


def test_order_view_type(path):
    led = Ledger(path, clock=clock_at(T0))
    o, _ = led.create_order("tok-1", buy(qty=2, price=10000))
    assert isinstance(o, Order)
    assert (o.symbol, o.side, o.order_type, o.quantity, o.price, o.time_in_force) == \
        ("005930", "BUY", "LIMIT", 2, 10000, "DAY")
    assert o.filled_quantity == 0 and o.created_at == T0
    led.append({"type": "order_canceled", "order_id": o.id, "reason": "expired",
                "at": T0 + timedelta(hours=6)})
    assert led.state().orders[o.id].status == "CANCELED"
    with pytest.raises(LedgerError):
        led.append(fill(o.id, 1, 10000))
