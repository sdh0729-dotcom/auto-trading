"""US holdings bought in the Toss app: an OCO take-profit / stop is put on them only when the
user says so (PIN, in the web layer); Toss is the source of truth, nothing here touches the
won ledger."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from autotrade.app.live.us import UsProtector, us_prices
from autotrade.toss.auth import TossApiError
from autotrade.toss.orders import ConditionalInfo, OrderUnconfirmed, Placed

KST = timezone(timedelta(hours=9))
NOW = datetime(2026, 12, 22, 22, 0, tzinfo=KST)
STOP, TAKE = Decimal("0.03"), Decimal("0.06")


def test_prices_round_the_way_that_never_widens_the_trigger():
    p = us_prices(Decimal("153.58"), STOP, TAKE)
    assert (p.take_trigger, p.take_price) == (Decimal("162.79"), Decimal("162.79"))
    assert (p.stop_trigger, p.stop_price) == (Decimal("148.98"), Decimal("147.49"))
    p = us_prices(Decimal("136.89"), STOP, TAKE)
    assert (p.take_trigger, p.stop_trigger, p.stop_price) == (
        Decimal("145.10"), Decimal("132.79"), Decimal("131.46"))


def test_a_stock_under_a_dollar_or_with_a_collapsing_range_is_refused():
    for avg in (Decimal("0.80"), Decimal("1.00"), Decimal("0")):
        with pytest.raises(ValueError):
            us_prices(avg, STOP, TAKE)


class FakeOrders:
    def __init__(self):
        self.open, self.placed, self.canceled, self.fail = [], [], [], None

    def place_us_protection(self, **kw):
        if self.fail is not None:
            raise self.fail
        self.placed.append(kw)
        return Placed("cond-1", kw["client_order_id"])

    def list_open_protections(self, symbol=None):
        return [o for o in self.open if symbol in (None, o.symbol)]

    def cancel_protection(self, cid):
        self.canceled.append(cid)


def holding(symbol="NVDA", qty="1", avg="136.89"):
    return {"marketCountry": "US", "symbol": symbol, "name": "엔비디아", "quantity": qty,
            "averagePurchasePrice": avg, "currency": "USD"}


def make(tmp_path, items=None, price="134.59", stopped=False):
    orders = FakeOrders()
    items = [holding()] if items is None else items
    state = {"price": price, "stopped": stopped}
    p = UsProtector(orders=orders, holdings=lambda: {"items": items},
                    prices=lambda syms: [{"symbol": s, "lastPrice": state["price"]} for s in syms],
                    path=tmp_path / "us.json", clock=lambda: NOW, stop_active=lambda: state["stopped"])
    return p, orders, state


def open_cond(symbol="NVDA", qty=1, first="145.10", second="132.79", cid="cond-1"):
    return ConditionalInfo(cid, "OCO", "WATCHING", symbol, qty,
                           ({"status": "WATCHING", "side": "SELL", "trigger": Decimal(first),
                             "price": Decimal(first), "order_id": None},
                            {"status": "WATCHING", "side": "SELL", "trigger": Decimal(second),
                             "price": Decimal("131.46"), "order_id": None}), "2027-03-22")


def test_only_us_whole_share_holdings_are_listed_with_their_plan(tmp_path):
    items = [holding(), holding("SPCX", "1", "153.58"),
             {"marketCountry": "KR", "symbol": "005930", "quantity": "3",
              "averagePurchasePrice": "177700"},
             holding("FRAC", "1.5", "10")]
    p, orders, _ = make(tmp_path, items, price="150")
    rows = {r["symbol"]: r for r in p.view(STOP, TAKE)}
    assert set(rows) == {"NVDA", "SPCX", "FRAC"}
    assert rows["NVDA"]["plan"]["take_trigger"] == "145.10"
    assert rows["FRAC"]["plan"] is None and "소수" in rows["FRAC"]["problem"]
    assert rows["NVDA"]["protection"] is None


def test_protect_sends_one_oco_for_the_whole_holding_and_remembers_it(tmp_path):
    p, orders, _ = make(tmp_path)
    p.protect("NVDA", STOP, TAKE)
    [sent] = orders.placed
    assert sent["symbol"] == "NVDA" and sent["quantity"] == 1
    assert sent["take_trigger"] == Decimal("145.10") and sent["stop_price"] == Decimal("131.46")
    assert sent["expire_date"] == date(2027, 3, 22) and sent["today"] == date(2026, 12, 22)
    orders.open = [open_cond()]
    assert p.view(STOP, TAKE)[0]["protection"]["source"] == "app"
    with pytest.raises(ValueError, match="이미"):
        p.protect("NVDA", STOP, TAKE)
    assert len(orders.placed) == 1


def test_protect_is_refused_when_the_price_is_outside_the_range(tmp_path):
    p, orders, _ = make(tmp_path, price="120")          # already below the stop line
    with pytest.raises(ValueError, match="현재가"):
        p.protect("NVDA", STOP, TAKE)
    assert orders.placed == []


def test_protect_is_refused_in_emergency_stop_or_for_unknown_or_fractional_holdings(tmp_path):
    p, orders, state = make(tmp_path, [holding(), holding("FRAC", "1.5", "10")])
    state["stopped"] = True
    with pytest.raises(ValueError, match="비상"):
        p.protect("NVDA", STOP, TAKE)
    state["stopped"] = False
    for sym in ("MSFT", "FRAC"):
        with pytest.raises(ValueError):
            p.protect(sym, STOP, TAKE)
    assert orders.placed == []


def test_a_conditional_order_made_in_the_toss_app_blocks_a_second_one(tmp_path):
    p, orders, _ = make(tmp_path)
    orders.open = [open_cond(cid="theirs")]
    assert p.view(STOP, TAKE)[0]["protection"]["source"] == "other"
    with pytest.raises(ValueError, match="이미"):
        p.protect("NVDA", STOP, TAKE)
    assert orders.placed == []


def test_an_unconfirmed_request_is_never_sent_again(tmp_path):
    p, orders, _ = make(tmp_path)
    orders.fail = OrderUnconfirmed("us-x", "timeout")
    with pytest.raises(ValueError, match="확인"):
        p.protect("NVDA", STOP, TAKE)
    orders.fail = None
    with pytest.raises(ValueError, match="확인"):
        p.protect("NVDA", STOP, TAKE)
    assert orders.placed == []


def test_a_refusal_by_toss_is_reported_and_can_be_retried(tmp_path):
    p, orders, _ = make(tmp_path)
    orders.fail = TossApiError(422, "price-out-of-range", "r1")
    with pytest.raises(ValueError, match="price-out-of-range"):
        p.protect("NVDA", STOP, TAKE)
    orders.fail = None
    p.protect("NVDA", STOP, TAKE)
    assert len(orders.placed) == 1


def test_cancel_only_cancels_the_one_the_app_made(tmp_path):
    p, orders, _ = make(tmp_path)
    orders.open = [open_cond(cid="theirs")]
    with pytest.raises(ValueError, match="앱"):
        p.cancel("NVDA")
    orders.open = []
    p.protect("NVDA", STOP, TAKE)
    orders.open = [open_cond(cid="cond-1")]
    p.cancel("NVDA")
    assert orders.canceled == ["cond-1"]
