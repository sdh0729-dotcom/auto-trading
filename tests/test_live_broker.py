from datetime import datetime, timedelta, timezone

import httpx
import pytest

from autotrade.app.live.broker import TossBroker
from autotrade.app.live.link import LinkFile
from autotrade.app.paper.broker import BrokerError
from autotrade.app.paper.ledger import Ledger
from autotrade.app.paper.types import OrderRequest
from autotrade.toss.auth import TossApiError
from autotrade.toss.orders import OrderUnconfirmed, Placed

KST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 22, 9, 5, tzinfo=KST)


class FakeOrders:
    def __init__(self, result=None):
        self.result, self.calls, self.cancels = result or Placed("o1", None), [], []

    def place_order(self, **kw):
        self.calls.append(kw)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    def cancel_order(self, order_id):
        self.cancels.append(order_id)
        return "n1"


def make(tmp_path, orders=None, stop=False):
    ledger = Ledger(tmp_path / "ledger.jsonl", clock=lambda: NOW, starting_cash=1_000_000_000)
    link = LinkFile(tmp_path / "link.json")
    orders = orders or FakeOrders()
    return TossBroker(ledger, orders, link, clock=lambda: NOW, stop_active=lambda: stop), \
        ledger, link, orders


def buy(q=1):
    return OrderRequest("005930", "BUY", "LIMIT", q, 70000)


def test_an_accepted_order_is_in_the_ledger_and_linked_and_sent_once(tmp_path):
    b, ledger, link, orders = make(tmp_path)
    o = b.place(buy(), token="tok1")
    assert o.status == "PENDING" and len(orders.calls) == 1
    assert orders.calls[0]["client_order_id"] == o.client_order_id
    assert link.get("orders", o.id)["state"] == "accepted"
    assert link.get("orders", o.id)["toss_order_id"] == "o1"
    again = b.place(buy(), token="tok1")
    assert again.id == o.id and len(orders.calls) == 1


def test_an_unconfirmed_order_is_never_resent_and_blocks_new_buys(tmp_path):
    b, ledger, link, orders = make(tmp_path, FakeOrders(OrderUnconfirmed("c", "timeout")))
    with pytest.raises(BrokerError) as e:
        b.place(buy(), token="tok1")
    assert e.value.code == "order-unconfirmed"
    [(oid, entry)] = link.find("orders", state="unknown")
    assert ledger.state().orders[oid].status == "PENDING"
    with pytest.raises(BrokerError):
        b.place(buy(), token="tok2")
    assert len(orders.calls) == 1


def test_a_refusal_rejects_the_ledger_order(tmp_path):
    b, ledger, link, orders = make(tmp_path, FakeOrders(TossApiError(400, "price-out-of-range", "r")))
    with pytest.raises(BrokerError) as e:
        b.place(buy(), token="tok1")
    assert e.value.code == "price-out-of-range"
    [(oid, _)] = link.find("orders", state="refused")
    assert ledger.state().orders[oid].status == "REJECTED"


def test_the_stop_flag_is_read_after_the_ledger_write_and_before_sending(tmp_path):
    b, ledger, link, orders = make(tmp_path, stop=True)
    with pytest.raises(BrokerError):
        b.place(buy(), token="tok1")
    assert orders.calls == []
    assert [o.status for o in ledger.state().orders.values()] == ["REJECTED"]


def test_the_limit_check_refuses_before_anything_is_written_or_sent(tmp_path):
    b, ledger, link, orders = make(tmp_path)
    with pytest.raises(BrokerError) as e:
        b.place(buy(), token="tok1", check=lambda s: ["1회 한도 0원"])
    assert e.value.code == "account-restricted"
    assert orders.calls == [] and ledger.state().orders == {}


def test_cancel_needs_an_accepted_link_and_calls_toss_once(tmp_path):
    b, ledger, link, orders = make(tmp_path)
    o = b.place(buy(), token="tok1")
    b.cancel(o.id)
    assert orders.cancels == ["o1"]
    with pytest.raises(BrokerError):
        b.cancel("paper-999")


# --- protection ----------------------------------------------------------------------

from datetime import date  # noqa: E402

from autotrade.app.paper.types import ConditionalRequest, Leg  # noqa: E402


class ProtOrders(FakeOrders):
    def __init__(self, result=None):
        super().__init__(result)
        self.prot, self.prot_cancels = [], []

    def place_protection(self, **kw):
        self.prot.append(kw)
        if isinstance(self.result, Exception):
            raise self.result
        return Placed("c1", None)

    def cancel_protection(self, cid):
        self.prot_cancels.append(cid)


def holding(ledger, qty=10):
    o, _ = ledger.create_order("tk", buy(qty), at=NOW)
    ledger.append({"type": "order_fill", "fill_id": "f1", "order_id": o.id, "quantity": qty,
                   "price": 70000, "commission": 0, "tax": 0, "at": NOW})


def oco(qty=10, cid="p-1"):
    return ConditionalRequest("005930", qty, cid, date(2027, 6, 22),
                              Leg("SELL", 74200, 74200), Leg("SELL", 67900, 67900))


def test_a_protection_is_in_the_ledger_first_then_sent_once(tmp_path):
    b, ledger, link, orders = make(tmp_path, ProtOrders())
    holding(ledger)
    p = b.place_conditional(oco(), current=70000)
    assert p.status == "WATCHING" and len(orders.prot) == 1
    assert link.get("protections", p.id)["toss_conditional_id"] == "c1"
    b.place_conditional(oco(), current=70000)
    assert len(orders.prot) == 1


def test_a_refused_protection_is_closed_in_the_ledger(tmp_path):
    b, ledger, link, orders = make(tmp_path, ProtOrders(TossApiError(400, "invalid-request", "r")))
    holding(ledger)
    with pytest.raises(BrokerError):
        b.place_conditional(oco(), current=70000)
    assert [p.status for p in ledger.state().protections.values()] == ["CANCELED"]


def test_an_unconfirmed_protection_stays_unknown_and_is_not_resent(tmp_path):
    b, ledger, link, orders = make(tmp_path, ProtOrders(OrderUnconfirmed("c", "timeout")))
    holding(ledger)
    with pytest.raises(BrokerError):
        b.place_conditional(oco(), current=70000)
    assert len(link.find("protections", state="unknown")) == 1
    b.place_conditional(oco(), current=70000)
    assert len(orders.prot) == 1


def test_a_price_outside_the_watch_range_places_nothing(tmp_path):
    b, ledger, link, orders = make(tmp_path, ProtOrders())
    holding(ledger)
    with pytest.raises(BrokerError) as e:
        b.place_conditional(oco(), current=80000)
    assert e.value.field == "price_range" and orders.prot == []


def test_cancel_conditional_calls_toss_then_closes_the_ledger(tmp_path):
    b, ledger, link, orders = make(tmp_path, ProtOrders())
    holding(ledger)
    p = b.place_conditional(oco(), current=70000)
    assert b.cancel_conditional(p.id).status == "CANCELED"
    assert orders.prot_cancels == ["c1"]
