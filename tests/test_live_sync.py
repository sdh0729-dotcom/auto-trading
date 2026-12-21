from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from autotrade.app.live.sync import SyncProblem, order_events
from autotrade.app.paper.types import Order
from autotrade.toss.orders import OrderInfo

KST = timezone(timedelta(hours=9))
T0 = datetime(2026, 12, 22, 9, 5, tzinfo=KST)
T1 = datetime(2026, 12, 22, 9, 6, tzinfo=KST)


def led(**kw):
    base = dict(id="paper-2", client_order_id="c-1", symbol="005930", side="BUY",
                order_type="LIMIT", quantity=10, price=70000, time_in_force="DAY",
                status="PENDING", created_at=T0)
    return Order(**{**base, **kw})


def toss(**kw):
    base = dict(order_id="o1", symbol="005930", side="BUY", order_type="LIMIT",
                status="PENDING", price=70000, quantity=10, filled_quantity=0,
                average_price=None, filled_amount=None, commission=None, tax=None,
                ordered_at=T0)
    return OrderInfo(**{**base, **kw})


def fills(evs):
    return [e for e in evs if e["type"] == "order_fill"]


def test_nothing_new_writes_nothing():
    assert order_events(led(), toss(), T1) == []


def test_a_partial_fill_becomes_one_delta_fill():
    evs = order_events(led(), toss(status="PARTIAL_FILLED", filled_quantity=4,
                                   average_price=Decimal("70000"), filled_amount=280000,
                                   commission=42, tax=0), T1)
    [f] = fills(evs)
    assert (f["quantity"], f["price"], f["commission"], f["tax"]) == (4, 70000, 42, 0)
    assert f["fill_id"] == "paper-2@toss4" and f["order_id"] == "paper-2" and f["at"] == T1


def test_only_the_new_part_is_written_on_the_next_look():
    cur = led(status="PARTIAL_FILLED", filled_quantity=4, filled_amount=Decimal(280000),
              commission=Decimal(42))
    evs = order_events(cur, toss(status="FILLED", filled_quantity=10,
                                 average_price=Decimal("69900"), filled_amount=699000,
                                 commission=105, tax=0), T1)
    qs = sum(e["quantity"] for e in fills(evs))
    amount = sum(e["quantity"] * e["price"] for e in fills(evs))
    assert qs == 6 and amount == 699000 - 280000
    assert sum(e["commission"] for e in fills(evs)) == 63
    assert all(isinstance(e["price"], int) for e in fills(evs))


def test_a_fractional_amount_is_split_into_whole_prices_keeping_the_total():
    evs = order_events(led(), toss(status="FILLED", filled_quantity=3,
                                   average_price=Decimal("69999.67"), filled_amount=209999,
                                   commission=31, tax=0), T1)
    assert sum(e["quantity"] * e["price"] for e in fills(evs)) == 209999
    assert sum(e["quantity"] for e in fills(evs)) == 3
    assert len({e["fill_id"] for e in fills(evs)}) == len(fills(evs))


def test_a_decrease_in_the_cumulative_fill_is_a_problem_and_writes_nothing():
    cur = led(status="PARTIAL_FILLED", filled_quantity=4, filled_amount=Decimal(280000))
    with pytest.raises(SyncProblem, match="줄"):
        order_events(cur, toss(filled_quantity=3, filled_amount=210000, commission=1, tax=0), T1)


def test_a_lower_commission_than_the_ledger_has_is_a_problem():
    cur = led(status="PARTIAL_FILLED", filled_quantity=4, filled_amount=Decimal(280000),
              commission=Decimal(42))
    with pytest.raises(SyncProblem):
        order_events(cur, toss(status="PARTIAL_FILLED", filled_quantity=5,
                               filled_amount=350000, commission=10, tax=0), T1)


def test_a_canceled_order_closes_the_remainder_after_its_fills():
    evs = order_events(led(), toss(status="CANCELED", filled_quantity=4,
                                   average_price=Decimal("70000"), filled_amount=280000,
                                   commission=42, tax=0), T1)
    assert [e["type"] for e in evs] == ["order_fill", "order_canceled"]


def test_a_canceled_order_with_no_fill_is_canceled_and_a_rejected_one_rejected():
    assert order_events(led(), toss(status="CANCELED"), T1)[-1]["type"] == "order_canceled"
    assert order_events(led(), toss(status="REJECTED"), T1)[-1]["type"] == "order_rejected"


def test_a_rejected_order_that_had_fills_is_canceled_not_rejected():
    cur = led(status="PARTIAL_FILLED", filled_quantity=4, filled_amount=Decimal(280000),
              commission=Decimal(42))
    assert order_events(cur, toss(status="REJECTED", filled_quantity=4, filled_amount=280000,
                                  commission=42, tax=0), T1)[-1]["type"] == "order_canceled"


def test_a_closed_ledger_order_is_left_alone():
    assert order_events(led(status="CANCELED"), toss(status="CANCELED"), T1) == []


def test_a_different_order_in_toss_is_a_problem():
    with pytest.raises(SyncProblem):
        order_events(led(), toss(symbol="000660"), T1)
    with pytest.raises(SyncProblem):
        order_events(led(), toss(side="SELL"), T1)
