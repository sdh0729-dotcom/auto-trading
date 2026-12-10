"""Paper ledger: append-only JSON lines, crash-safe replay, idempotent order creation."""
from __future__ import annotations

import hashlib
import itertools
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


_fill_ids = itertools.count(1)


def fill(order_id, qty, price, commission="0", tax="0", at=T0, fill_id=None):
    return {"type": "order_fill", "order_id": order_id, "quantity": qty, "price": price,
            "commission": commission, "tax": tax, "at": at,
            "fill_id": fill_id or f"f{next(_fill_ids)}"}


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


def test_starting_cash_comes_from_the_paper_cash_file(path, tmp_path):
    from autotrade.data.store import data_root
    cash_file = data_root() / "app" / "paper-cash.json"
    cash_file.parent.mkdir(parents=True, exist_ok=True)
    cash_file.write_text("10000000")
    assert Ledger(path).state().cash == D("10000000")
    assert Ledger(path, starting_cash=15000).state().cash == D("15000")  # explicit wins
    for bad in ("0", "1.5", '"x"', "{"):
        cash_file.write_text(bad)
        with pytest.raises(LedgerError):
            Ledger(path)


def test_replay_reproduces_state(path):
    led = Ledger(path, clock=clock_at(T0))
    order, new = led.create_order("tok-1", buy(qty=3, price=10000))
    assert new and order.status == "PENDING" and order.client_order_id == client_order_id_for("tok-1")
    led.append(fill(order.id, 1, 10000, commission="2"))
    led.append(fill(order.id, 2, 9990, commission="3"))
    led.append(protect("pr-1", "005930", 3))
    led.append({"type": "protection_canceled", "protection_id": "pr-1", "reason": "manual sell"})
    sell, _ = led.create_order("tok-2", OrderRequest(symbol="005930", side="SELL",
                                                     order_type="LIMIT", quantity=1, price=11000))
    led.append(fill(sell.id, 1, 11000, commission="2", tax="22"))
    led.append(protect("pr-2", "005930", 2))
    led.append({"type": "incident", "kind": "monitoring_gap", "detail": "09:31-09:33", "at": T0})

    s1 = led.state()
    s2 = Ledger(path).state()
    assert s1 == s2
    # cash: 100000 - (10000 + 2) - (2*9990 + 3) + (11000 - 2 - 22)
    assert s2.cash == D("100000") - D("10002") - D("19983") + D("10976")
    pos = s2.positions["005930"]
    assert pos.qty == 2
    assert pos.avg_price == (D(10000) + D(19980)) / 3
    full_cost = D("10002") + D("19983")
    assert pos.cost == full_cost * 2 / 3
    assert s2.orders[order.id].status == "FILLED" and s2.orders[order.id].filled_quantity == 3
    assert s2.orders[sell.id].status == "FILLED"
    # the cost basis removed by the sale is exactly what left the position
    assert s2.realized[T0.date()] == D("10976") - (full_cost - pos.cost)
    assert s2.bought[T0.date()] == full_cost
    assert s2.used_tokens == {client_order_id_for("tok-1"): order.id,
                              client_order_id_for("tok-2"): sell.id}
    assert [i.kind for i in s2.incidents] == ["monitoring_gap"]
    assert s2.protections["pr-1"].status == "CANCELED"
    assert s2.protections["pr-2"].status == "WATCHING" and pos.status == "protected"


def test_amounts_are_stored_as_strings_or_ints_never_floats(path):
    led = Ledger(path, clock=clock_at(T0))
    order, _ = led.create_order("tok-1", buy(qty=1))
    with pytest.raises((TypeError, ValueError)):
        led.append(fill(order.id, 1, 10000, commission=1.5))
    with pytest.raises((TypeError, ValueError)):
        led.append({"type": "incident", "kind": "engine_error", "detail": "x", "n": 0.1})
    text = path.read_text()
    assert "1.5" not in text and "order_fill" not in text
    led.append(fill(order.id, 1, 10000, commission=D("2")))
    rec = json.loads(lines(path)[-2])
    assert rec["commission"] == "2" and rec["price"] == 10000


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
    with pytest.raises(LedgerError):
        led.create_order("tok-2", OrderRequest(symbol="005930", side="SELL",
                                               order_type="LIMIT", quantity=2, price=10000))
    assert led.state().positions["005930"].qty == 1 and len(led.state().orders) == 1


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
    b, new_b = led.create_order("tok-1", buy(qty=1))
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
    led.clock = clock_at(T0 + timedelta(hours=6))
    assert isinstance(o, Order)
    assert (o.symbol, o.side, o.order_type, o.quantity, o.price, o.time_in_force) == \
        ("005930", "BUY", "LIMIT", 2, 10000, "DAY")
    assert o.filled_quantity == 0 and o.created_at == T0
    led.append({"type": "order_canceled", "order_id": o.id, "reason": "expired",
                "at": T0 + timedelta(hours=6)})
    assert led.state().orders[o.id].status == "CANCELED"
    with pytest.raises(LedgerError):
        led.append(fill(o.id, 1, 10000))


# --- review fix round 1 ---------------------------------------------------------------

from autotrade.app.paper.ledger import TokenReused, marker_path  # noqa: E402


def held(led, symbol="005930", qty=4, price=10000, token=None):
    o, _ = led.create_order(token or f"buy-{symbol}-{qty}-{price}",
                            buy(symbol=symbol, qty=qty, price=price))
    led.append(fill(o.id, qty, price))
    return o


def sell_order(led, token, qty, price=10000, symbol="005930"):
    o, _ = led.create_order(token, OrderRequest(symbol=symbol, side="SELL", order_type="LIMIT",
                                                quantity=qty, price=price))
    return o


# 1. protection quantity == held quantity

def test_partial_protection_is_not_protected(path):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=4)
    led.append(protect("pr1", "005930", 1))
    assert led.state().positions["005930"].status == "partially_protected"


def test_add_on_buy_makes_protection_partial(path):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=1)
    led.append(protect("pr1", "005930", 1))
    assert led.state().positions["005930"].status == "protected"
    held(led, qty=1, price=10000, token="more")
    s = led.state()
    assert s.positions["005930"].qty == 2 and s.protections["pr1"].quantity == 1
    assert s.positions["005930"].status == "partially_protected"


def test_sell_while_protection_covers_holding_is_refused(path):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=4)
    led.append(protect("pr2", "005930", 4))
    size = path.stat().st_size
    with pytest.raises(LedgerError):
        sell_order(led, "s1", 3)          # protection still reserves all 4 shares
    assert path.stat().st_size == size


def test_protection_and_pending_sells_share_the_holding(path):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=4)
    so = sell_order(led, "s1", 3)
    led.append(protect("pr2", "005930", 1))      # 4 held - 3 pending sells >= 1
    led.append(fill(so.id, 3, 10000))            # 1 left, protection 1: consistent
    assert led.state().positions["005930"].status == "protected"
    so2 = None
    with pytest.raises(LedgerError):
        so2 = sell_order(led, "s2", 1)           # the protection reserves the last share
    assert so2 is None


def test_full_exit_requires_cancel_first_and_re_protect_works(path):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=4)
    led.append(protect("pr2", "005930", 4))
    led.append({"type": "protection_canceled", "protection_id": "pr2", "reason": "manual"})
    so = sell_order(led, "s1", 3)
    led.append(fill(so.id, 3, 10000))
    led.append(protect("pr3", "005930", 1))
    assert led.state().positions["005930"].status == "protected"
    led.append({"type": "protection_canceled", "protection_id": "pr3"})
    so2 = sell_order(led, "s2", 1)
    led.append(fill(so2.id, 1, 10000))
    s = led.state()
    assert "005930" not in s.positions
    assert not any(p.active for p in s.protections.values())
    held(led, qty=1, token="again")
    led.append(protect("pr4", "005930", 1))
    assert led.state().positions["005930"].status == "protected"


def test_triggered_protection_creates_its_order_and_completes_on_fill(path):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=2)
    led.append(protect("pr1", "005930", 2))
    s = led.append({"type": "protection_triggered", "protection_id": "pr1", "leg": "second"})
    stop_id = s.protections["pr1"].order_id
    assert stop_id == f"paper-{s.seq}"
    o = s.orders[stop_id]
    assert (o.side, o.order_type, o.quantity, o.price, o.status) == ("SELL", "LIMIT", 2, 9650,
                                                                      "PENDING")
    assert s.positions["005930"].status == "exiting"
    led.append(fill(stop_id, 1, 9650))
    assert led.state().positions["005930"].status == "exiting"
    led.append(fill(stop_id, 1, 9650))
    s = led.state()
    assert "005930" not in s.positions and s.protections["pr1"].status == "COMPLETED"
    held(led, qty=1, token="again")
    led.append(protect("pr2", "005930", 1))      # no orphan blocks a new registration


def test_triggered_order_expiring_ends_the_protection(path):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=2)
    led.append(protect("pr1", "005930", 2))
    s = led.append({"type": "protection_triggered", "protection_id": "pr1", "leg": "second"})
    led.append({"type": "order_canceled", "order_id": s.protections["pr1"].order_id,
                "reason": "expired"})
    s = led.state()
    assert s.protections["pr1"].status == "EXPIRED"
    assert s.positions["005930"].status == "unprotected"


# 2. flags win over a WATCHING protection

@pytest.mark.parametrize("flag", ["protection_failed", "stop_unfilled", "unprotected",
                                  "out_of_range"])
def test_flag_wins_over_watching_protection_until_re_registered(path, flag):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=1)
    led.append(protect("pr1", "005930", 1))
    led.append({"type": "position_status", "symbol": "005930", "status": flag})
    assert led.state().positions["005930"].status == flag
    led.append({"type": "protection_canceled", "protection_id": "pr1"})
    led.append(protect("pr2", "005930", 1))
    assert led.state().positions["005930"].status == "protected"


# 3. fill idempotency

def test_fill_requires_fill_id(path):
    led = Ledger(path, clock=clock_at(T0))
    o, _ = led.create_order("t", buy(qty=2))
    ev = fill(o.id, 1, 10000)
    del ev["fill_id"]
    with pytest.raises(LedgerError):
        led.append(ev)


def test_identical_duplicate_fill_is_ignored(path):
    led = Ledger(path, clock=clock_at(T0))
    o, _ = led.create_order("t", buy(qty=4))
    led.append(fill(o.id, 1, 10000, fill_id="bar-0931"))
    size = path.stat().st_size
    s = led.append(fill(o.id, 1, 10000, fill_id="bar-0931"))
    assert path.stat().st_size == size
    assert s.orders[o.id].filled_quantity == 1 == led.state().orders[o.id].filled_quantity


def test_conflicting_duplicate_fill_is_refused(path):
    led = Ledger(path, clock=clock_at(T0))
    o, _ = led.create_order("t", buy(qty=4))
    led.append(fill(o.id, 1, 10000, fill_id="bar-0931"))
    with pytest.raises(LedgerError):
        led.append(fill(o.id, 2, 10000, fill_id="bar-0931"))
    assert led.state().orders[o.id].filled_quantity == 1


def test_duplicate_fill_id_in_the_file_is_corruption(path):
    led = Ledger(path, clock=clock_at(T0))
    o, _ = led.create_order("t", buy(qty=4))
    led.append(fill(o.id, 1, 10000, fill_id="dup"))
    last = json.loads(lines(path)[-2])
    last.pop("h")
    last["seq"] += 1
    last["h"] = ledger_mod._digest(last)
    with open(path, "ab") as f:
        f.write(ledger_mod._canonical(last).encode() + b"\n")
    with pytest.raises(LedgerError):
        Ledger(path).state()


# 4. time rules

def test_fill_before_order_creation_is_refused(path):
    led = Ledger(path, clock=clock_at(T0))
    o, _ = led.create_order("t", buy(qty=1))
    with pytest.raises(LedgerError):
        led.append(fill(o.id, 1, 10000, at=T0 - timedelta(days=3)))
    assert led.state().orders[o.id].filled_quantity == 0


def test_event_later_than_the_clock_is_refused(path):
    led = Ledger(path, clock=clock_at(T0))
    o, _ = led.create_order("t", buy(qty=1))
    size = path.stat().st_size
    with pytest.raises(LedgerError):
        led.append(fill(o.id, 1, 10000, at=T0 + timedelta(seconds=1)))
    with pytest.raises(LedgerError):
        led.create_order("u", buy(qty=1), at=T0 + timedelta(seconds=1))
    assert path.stat().st_size == size


# 5. starting cash and first-run marker

def test_start_cash_must_match_starting_cash(path):
    led = Ledger(path, clock=clock_at(T0))
    led.create_order("t", buy(qty=1))
    raw = lines(path)
    rec = json.loads(raw[0])
    rec.pop("h")
    rec["cash"] = 10_000_000
    rec["h"] = ledger_mod._digest(rec)
    raw[0] = ledger_mod._canonical(rec).encode()
    path.write_bytes(b"\n".join(raw))
    with pytest.raises(LedgerError):
        Ledger(path).state()
    assert Ledger(path, starting_cash=10_000_000).state().cash == D(10_000_000)


def test_missing_ledger_after_first_run_is_an_error(path):
    led = Ledger(path, clock=clock_at(T0))
    led.create_order("t", buy(qty=1))
    assert marker_path(path).exists()
    path.unlink()
    with pytest.raises(LedgerError):
        Ledger(path).state()
    with pytest.raises(LedgerError):
        Ledger(path, clock=clock_at(T0)).append({"type": "incident", "kind": "engine_error",
                                                  "detail": "x"})
    path.write_bytes(b"")
    with pytest.raises(LedgerError):
        Ledger(path).state()


def test_first_run_without_marker_starts_fresh_and_writes_marker(path):
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")   # O_CREAT happened, the first write never did
    assert Ledger(path).state().cash == D(100000)
    Ledger(path, clock=clock_at(T0)).create_order("t", buy(qty=1))
    assert marker_path(path).exists()


# 6. re-entrancy

def test_check_gets_the_transaction_state_and_nested_calls_raise(path):
    led = Ledger(path, clock=clock_at(T0))
    outcome = {}

    def nested_read(state):
        outcome["cash"] = state.cash
        led.state()
        return []

    def nested_write(state):
        led.append({"type": "incident", "kind": "engine_error", "detail": "x"})
        return []

    def run():
        for name, chk in (("read", nested_read), ("write", nested_write)):
            try:
                led.create_order(f"t-{name}", buy(qty=1), check=chk)
                outcome[name] = "no error"
            except RuntimeError as e:
                outcome[name] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(10)
    assert not t.is_alive(), "nested ledger call deadlocked"
    assert outcome["cash"] == D(100000)
    assert isinstance(outcome["read"], RuntimeError) and isinstance(outcome["write"],
                                                                     RuntimeError)
    assert led.state().orders == {}
    led.create_order("after", buy(qty=1))   # the lock was released


# 7. same token, different request

def test_same_token_different_request_raises(path):
    led = Ledger(path, clock=clock_at(T0))
    a, _ = led.create_order("tok", buy(qty=1))
    for other in (buy(symbol="000660", qty=1), buy(qty=2), buy(qty=1, price=10010),
                  buy(qty=1, order_type="MARKET"),
                  OrderRequest(symbol="005930", side="SELL", order_type="LIMIT", quantity=1,
                               price=10000)):
        with pytest.raises(TokenReused):
            led.create_order("tok", other)
    b, new = led.create_order("tok", buy(qty=1))
    assert b == a and not new


# 8. minor rules

def test_sell_order_cannot_exceed_holdings_minus_pending_sells(path):
    led = Ledger(path, clock=clock_at(T0))
    with pytest.raises(LedgerError):
        sell_order(led, "s0", 5)           # nothing held
    held(led, qty=3)
    sell_order(led, "s1", 2)
    with pytest.raises(LedgerError):
        sell_order(led, "s2", 2)
    sell_order(led, "s3", 1)


@pytest.mark.parametrize("change", [
    {"expire_date": "2000-01-01"},
    {"first": {"order_side": "SELL", "trigger_price": 1, "order_price": 1}},       # take < stop
    {"second": {"order_side": "SELL", "trigger_price": 9700, "order_price": 9750}},  # above trigger
    {"first": {"order_side": "SELL", "trigger_price": 10600, "order_price": 10550}},  # take != trig
])
def test_nonsense_protection_legs_are_refused(path, change):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=1)
    with pytest.raises(LedgerError):
        led.append({**protect("x", "005930", 1), **change})


def test_conditional_request_leg_relations():
    ok = dict(symbol="005930", quantity=1, client_order_id="p-1", expire_date=date(2027, 3, 2))
    ConditionalRequest(**ok, first=Leg("SELL", 10600, 10600), second=Leg("SELL", 9700, 9650))
    for first, second in ((Leg("SELL", 9000, 9000), Leg("SELL", 9700, 9650)),
                          (Leg("SELL", 10600, 10500), Leg("SELL", 9700, 9650)),
                          (Leg("SELL", 10600, 10600), Leg("SELL", 9700, 9710))):
        with pytest.raises(ValueError):
            ConditionalRequest(**ok, first=first, second=second)


@pytest.mark.parametrize("amount", ["1.4999999", "0.5", D("2.1")])
def test_fractional_costs_are_refused(path, amount):
    led = Ledger(path, clock=clock_at(T0))
    o, _ = led.create_order("t", buy(qty=1))
    with pytest.raises(LedgerError):
        led.append(fill(o.id, 1, 10000, commission=amount))
    with pytest.raises(LedgerError):
        led.append(fill(o.id, 1, 10000, tax=amount))


def test_append_many_is_atomic(path, monkeypatch):
    led = Ledger(path, clock=clock_at(T0))
    o, _ = led.create_order("t", buy(qty=2))
    size = path.stat().st_size
    with pytest.raises(LedgerError):
        led.append_many([fill(o.id, 1, 10000), fill(o.id, 5, 10000)])
    assert path.stat().st_size == size
    writes = []
    real = os.write
    monkeypatch.setattr(ledger_mod.os, "write", lambda fd, b: (writes.append(fd), real(fd, b))[1])
    s = led.append_many([fill(o.id, 1, 10000), fill(o.id, 1, 10000), protect("pr", "005930", 2)])
    assert len(writes) == 1
    assert s.positions["005930"].status == "protected"


def test_tick_size_is_public():
    from autotrade.app.paper.market import tick_size
    assert tick_size(D(10000), "stock") == 10 and tick_size(D(10000), "etf") == 5


def test_torn_tail_at_every_byte_of_the_last_append(path, tmp_path):
    led = Ledger(path, clock=clock_at(T0))
    o, _ = led.create_order("x", buy(qty=3))
    led.append(fill(o.id, 2, 10000, commission="15"))
    good = path.read_bytes()
    led.append(fill(o.id, 1, 9990, commission="7"))
    full = path.read_bytes()
    base = good.count(b"\n")
    for cut in range(len(good), len(full) + 1):
        p2 = tmp_path / f"cut{cut}" / "ledger.jsonl"
        p2.parent.mkdir()
        p2.write_bytes(full[:cut])
        l2 = Ledger(p2, clock=clock_at(T0))
        complete = cut == len(full)
        assert l2.state().orders[o.id].filled_quantity == (3 if complete else 2), cut
        l2.append({"type": "incident", "kind": "engine_error", "detail": "x"})
        assert l2.state().seq == base + (2 if complete else 1), cut


def _racing_buys(path_str: str, i: int) -> int:
    from autotrade.app.paper.limits import CostRates, Limits, check_buy
    zero = CostRates(commission=D(0), sell_tax={"stock": D(0), "etf": D(0)}, slippage_ticks=0)
    led = Ledger(path_str, clock=lambda: T0)
    ok = 0
    for k in range(10):
        try:
            led.create_order(f"p{i}-{k}", buy(qty=1), check=lambda s: check_buy(
                s, "005930", 1, D(10000), {}, Limits(), T0, costs=zero))
            ok += 1
        except OrderRefused:
            pass
    return ok


def test_limits_checked_inside_create_order_hold_across_processes(path):
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(4) as pool:
        accepted = pool.starmap(_racing_buys, [(str(path), i) for i in range(4)])
    assert sum(accepted) == 10                        # 10 x 10,000 = the 100,000 limits
    assert len(Ledger(path).state().orders) == 10


# --- review fix round 2 ---------------------------------------------------------------

def triggered(led, qty=2, leg="second"):
    held(led, qty=qty)
    led.append(protect("pr1", "005930", qty))
    s = led.append({"type": "protection_triggered", "protection_id": "pr1", "leg": leg})
    return s.protections["pr1"].order_id


@pytest.mark.parametrize("ending", ["protection_canceled", "protection_expired"])
def test_ordered_protection_cannot_be_ended_directly(path, ending):
    led = Ledger(path, clock=clock_at(T0))
    oid = triggered(led)
    size = path.stat().st_size
    with pytest.raises(LedgerError):
        led.append({"type": ending, "protection_id": "pr1"})
    assert path.stat().st_size == size
    s = led.state()
    assert s.protections["pr1"].status == "ORDERED" and s.orders[oid].is_open
    assert s.positions["005930"].status == "exiting"
    # the documented way out: close the protection's own order
    s = led.append({"type": "order_canceled", "order_id": oid, "reason": "expired"})
    assert s.protections["pr1"].status == "EXPIRED" and not s.orders[oid].is_open
    assert s.positions["005930"].status == "unprotected"


def test_ordered_protection_ends_by_cancel_of_its_order(path):
    led = Ledger(path, clock=clock_at(T0))
    oid = triggered(led, leg="first")
    s = led.append({"type": "order_canceled", "order_id": oid, "reason": "user"})
    assert s.protections["pr1"].status == "CANCELED"
    led.append(protect("pr2", "005930", 2))   # nothing detached holds the shares


def test_trigger_order_id_is_assigned_by_the_ledger(path):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=2)
    led.append(protect("pr1", "005930", 2))
    seq = led.state().seq
    with pytest.raises(LedgerError):    # a caller-chosen id could collide with paper-<seq>
        led.append({"type": "protection_triggered", "protection_id": "pr1", "leg": "first",
                    "order_id": f"paper-{seq + 2}"})
    s = led.append({"type": "protection_triggered", "protection_id": "pr1", "leg": "first"})
    oid = s.protections["pr1"].order_id
    assert oid == f"paper-{seq + 1}"
    for k in range(3):                  # later create_order ids never collide
        o, new = led.create_order(f"later-{k}", buy(symbol="000660", qty=1, price=1000))
        assert new and o.id != oid


def test_fill_without_explicit_time_is_refused(path):
    led = Ledger(path, clock=clock_at(T0))
    o, _ = led.create_order("t", buy(qty=2))
    ev = fill(o.id, 1, 10000, fill_id="X")
    del ev["at"]
    with pytest.raises(LedgerError):
        led.append(ev)
    led.append(fill(o.id, 1, 10000, fill_id="X"))
    led.clock = clock_at(T0 + timedelta(seconds=1))
    led.append(fill(o.id, 1, 10000, fill_id="X", at=T0.astimezone(timezone.utc)))  # same instant
    assert led.state().orders[o.id].filled_quantity == 1


def test_events_before_the_start_are_refused(path):
    led = Ledger(path, clock=clock_at(T0))
    led.append({"type": "incident", "kind": "engine_error", "detail": "x"})
    size = path.stat().st_size
    with pytest.raises(LedgerError):
        led.create_order("old", buy(qty=1), at=T0 - timedelta(days=365))
    with pytest.raises(LedgerError):
        led.append({"type": "incident", "kind": "engine_error", "detail": "y",
                    "at": T0 - timedelta(seconds=1)})
    assert path.stat().st_size == size


def test_crash_inside_append_many_leaves_a_valid_prefix_that_blocks_buys(path):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=10)
    led.append(protect("pe", "005930", 10))
    before = path.read_bytes()
    led.append_many([{"type": "protection_canceled", "protection_id": "pe"},
                     protect("pe2", "005930", 10)])
    new = path.read_bytes()[len(before):]
    first_end = new.index(b"\n") + 1
    path.write_bytes(before + new[:first_end] + new[first_end:first_end + 20])
    s = Ledger(path, clock=clock_at(T0)).state()
    assert s.positions["005930"].status == "unprotected"     # fail-safe: buys refused
    assert {k: v.status for k, v in s.protections.items()} == {"pe": "CANCELED"}


def test_old_protection_completed_event_is_unknown(path):
    led = Ledger(path, clock=clock_at(T0))
    with pytest.raises(LedgerError):
        led.append({"type": "protection_completed", "protection_id": "p"})


# --- Task 4: namespaces, follow-up events, in-lock transactions, per-day stop price ----------

def raw_order(oid, cid, qty=1, price=10000, side="BUY"):
    return {"type": "order_created", "order_id": oid, "client_order_id": cid,
            "symbol": "005930", "side": side, "order_type": "LIMIT", "quantity": qty,
            "price": price, "time_in_force": "DAY"}


def test_raw_order_created_must_use_its_own_seq_id(path):
    led = Ledger(path, clock=clock_at(T0))
    led.append({"type": "incident", "kind": "engine_error", "detail": "x"})   # seq 1, 2
    size = path.stat().st_size
    with pytest.raises(LedgerError):
        led.append(raw_order("paper-9", "c-1"))      # would squat a future id
    with pytest.raises(LedgerError):
        led.append(raw_order("my-order", "c-1"))
    assert path.stat().st_size == size
    s = led.append(raw_order("paper-3", "c-1"))
    assert "paper-3" in s.orders


def test_raw_order_created_cannot_take_the_triggered_prefix(path):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=2)
    led.append(protect("pr1", "005930", 2))
    trig_cid = ledger_mod._triggered_client_order_id("pr1", "second")
    s = led.state()
    with pytest.raises(LedgerError):
        led.append(raw_order(f"paper-{s.seq + 1}", trig_cid))
    with pytest.raises(LedgerError):
        led.append(raw_order(f"paper-{s.seq + 1}", "t-anything"))
    s = led.append({"type": "protection_triggered", "protection_id": "pr1", "leg": "second"})
    assert s.protections["pr1"].status == "ORDERED"     # the trigger is never blocked


def test_create_order_follow_up_events_are_written_atomically(path):
    led = Ledger(path, clock=clock_at(T0))
    seen = []

    def then(oid):
        seen.append(oid)
        return [fill(oid, 2, 10000, fill_id=f"{oid}:m")]
    o, created = led.create_order("tok", buy(), then=then)
    s = led.state()
    assert created and seen == [o.id] and s.orders[o.id].status == "FILLED"
    o2, created2 = led.create_order("tok", buy(), then=then)     # repeat: nothing new
    assert not created2 and o2.id == o.id and seen == [o.id]
    assert led.state().seq == s.seq


def test_create_order_follow_up_refusal_writes_nothing(path):
    led = Ledger(path, clock=clock_at(T0))
    led.append({"type": "incident", "kind": "engine_error", "detail": "x"})
    size = path.stat().st_size
    with pytest.raises(LedgerError):
        led.create_order("tok", buy(qty=2, price=10000),
                         then=lambda oid: [fill(oid, 2, 99999)])   # above the limit
    assert path.stat().st_size == size


def test_transact_builds_from_the_locked_state(path):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=2)
    led.append(protect("pr1", "005930", 2))

    def build(state):
        assert isinstance(state, ledger_mod.State)
        oid = ledger_mod.triggered_order_id(state, 0)
        return [{"type": "protection_triggered", "protection_id": "pr1", "leg": "second"},
                fill(oid, 2, 9650, fill_id=f"{oid}:x")]
    s = led.transact(build)
    oid = s.protections["pr1"].order_id
    assert s.orders[oid].status == "FILLED" and s.protections["pr1"].status == "COMPLETED"
    assert led.transact(lambda state: []).seq == s.seq     # nothing to write


def test_stop_trigger_may_carry_the_days_order_price(path):
    led = Ledger(path, clock=clock_at(T0))
    held(led, qty=2)
    led.append(protect("pr1", "005930", 2))            # stop trigger 9700, order 9650
    size = path.stat().st_size
    for bad in (9710, 0, "9690", True):
        with pytest.raises(LedgerError):
            led.append({"type": "protection_triggered", "protection_id": "pr1", "leg": "second",
                        "order_price": bad})
    with pytest.raises(LedgerError):
        led.append({"type": "protection_triggered", "protection_id": "pr1", "leg": "first",
                    "order_price": 10500})
    assert path.stat().st_size == size
    s = led.append({"type": "protection_triggered", "protection_id": "pr1", "leg": "second",
                    "order_price": 9690})
    assert s.orders[s.protections["pr1"].order_id].price == 9690


def test_a_position_records_when_it_lost_its_protection(tmp_path):
    from datetime import datetime as _dt
    from autotrade.app.paper.ledger import KST as _KST, Ledger as _Ledger
    at = lambda m: _dt(2026, 12, 2, 9, m, tzinfo=_KST)       # noqa: E731
    clock = {"now": at(1)}
    led = _Ledger(tmp_path / "l.jsonl", clock=lambda: clock["now"])
    led.append({"type": "order_created", "order_id": "paper-2", "client_order_id": "c1",
                "symbol": "005930", "side": "BUY", "order_type": "LIMIT", "quantity": 1,
                "price": 10000, "time_in_force": "DAY"})
    clock["now"] = at(2)
    led.append({"type": "order_fill", "fill_id": "f1", "order_id": "paper-2", "quantity": 1,
                "price": 10000, "commission": 2, "tax": 0, "at": at(2)})
    assert led.state().positions["005930"].lost_at is None
    clock["now"] = at(3)
    led.append({"type": "protection_registered", "protection_id": "oco-1", "symbol": "005930",
                "quantity": 1, "client_order_id": "c2", "expire_date": "2027-03-02",
                "first": {"order_side": "SELL", "trigger_price": 10600, "order_price": 10600},
                "second": {"order_side": "SELL", "trigger_price": 9700, "order_price": 9650}})
    clock["now"] = at(9)
    led.append({"type": "protection_canceled", "protection_id": "oco-1"})
    assert led.state().positions["005930"].lost_at == at(9)
    clock["now"] = at(10)
    led.append({"type": "position_status", "symbol": "005930", "status": "out_of_range"})
    assert led.state().positions["005930"].lost_at == at(10)  # any flag restarts it


def test_a_users_own_sell_closing_restarts_the_lost_at_time(tmp_path):
    from datetime import datetime as _dt
    from autotrade.app.paper.ledger import KST as _KST, Ledger as _Ledger
    at = lambda m: _dt(2026, 12, 2, 9, m, tzinfo=_KST)       # noqa: E731
    clock = {"now": at(1)}
    led = _Ledger(tmp_path / "l.jsonl", clock=lambda: clock["now"])
    led.append({"type": "order_created", "order_id": "paper-2", "client_order_id": "c1",
                "symbol": "005930", "side": "BUY", "order_type": "LIMIT", "quantity": 2,
                "price": 10000, "time_in_force": "DAY"})
    clock["now"] = at(2)
    led.append({"type": "order_fill", "fill_id": "f1", "order_id": "paper-2", "quantity": 2,
                "price": 10000, "commission": 3, "tax": 0, "at": at(2)})
    clock["now"] = at(3)
    led.append({"type": "order_created", "order_id": "paper-4", "client_order_id": "c2",
                "symbol": "005930", "side": "SELL", "order_type": "LIMIT", "quantity": 1,
                "price": 10500, "time_in_force": "DAY"})
    clock["now"] = at(20)
    led.append({"type": "order_canceled", "order_id": "paper-4", "reason": "expired"})
    assert led.state().positions["005930"].lost_at == at(20)


def test_events_returns_the_latest_events_newest_first(tmp_path):
    led = Ledger(tmp_path / "ledger.jsonl")
    assert led.events(5) == []
    for i in range(4):
        led.append({"type": "incident", "kind": "engine_error", "detail": f"n{i}"})
    got = led.events(3)
    assert [e["detail"] for e in got] == ["n3", "n2", "n1"]
    assert all(e["type"] == "incident" and e["at"] and "h" not in e for e in got)
    (tmp_path / "ledger.jsonl").write_text("garbage\n")
    with pytest.raises(LedgerError):
        led.events(3)


def test_a_fresh_ledger_starts_no_later_than_its_first_event(path):
    """A caller stamps an event, then the ledger's clock has moved on a little when it writes
    the automatic start line: the start must not land after the event (2026-12-08, AI accounts)."""
    ticks = itertools.count()
    led = Ledger(path, clock=lambda: T0 + timedelta(milliseconds=next(ticks)))
    led.create_order("first", buy(qty=1), at=T0 - timedelta(microseconds=700))
    assert [o.status for o in led.state().orders.values()] == ["PENDING"]
    start, created = [json.loads(x) for x in lines(path)[:2]]
    assert start["type"] == "start" and start["at"] <= created["at"]


def test_a_fresh_ledger_still_refuses_an_old_first_event(path):
    led = Ledger(path, clock=clock_at(T0))
    with pytest.raises(LedgerError):
        led.create_order("old", buy(qty=1), at=T0 - timedelta(days=1))
