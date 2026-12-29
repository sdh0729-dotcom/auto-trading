"""Order writes: sent once, never retried on a doubt, validated before anything is sent.
No network: respx only."""
from __future__ import annotations

import json
import re
import time
from decimal import Decimal
from datetime import date
from pathlib import Path

import httpx
import pytest

from autotrade.toss import client as client_module
from autotrade.toss import orders as orders_module
from autotrade.toss.auth import BASE, TossApiError, TossAuth
from autotrade.toss.client import RATES, TossClient
from autotrade.toss.orders import OrderUnconfirmed, Placed, TossOrderClient

TODAY = date(2026, 12, 21)


class RecordingLimiter:
    def __init__(self):
        self.groups: list[str] = []

    def acquire(self, group: str) -> None:
        assert group in RATES, group
        self.groups.append(group)


def make(tmp_path, account_seq=7):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"access_token": "tok", "expires_at": time.time() + 3600}))
    http = httpx.Client()
    limiter = RecordingLimiter()
    client = TossClient(TossAuth("id", "sec", path, http, limiter), http, limiter, account_seq,
                        max_attempts=3)
    return TossOrderClient(client), limiter


def body_of(route) -> dict:
    return json.loads(route.calls.last.request.content)


def ok(**result):
    return httpx.Response(200, json={"result": result})


# --- placing an order -----------------------------------------------------------------

def test_a_market_buy_sends_exactly_the_documented_body(tmp_path, respx_mock):
    route = respx_mock.post(f"{BASE}/api/v1/orders").mock(
        return_value=ok(orderId="o-1", clientOrderId="c-1"))
    oc, limiter = make(tmp_path)
    got = oc.place_order(client_order_id="c-1", symbol="005930", side="BUY",
                         order_type="MARKET", quantity=3)
    assert got == Placed("o-1", "c-1")
    assert body_of(route) == {"clientOrderId": "c-1", "symbol": "005930", "side": "BUY",
                              "orderType": "MARKET", "timeInForce": "DAY", "quantity": "3"}
    req = route.calls.last.request
    assert req.headers["Authorization"] == "Bearer tok"
    assert req.headers["X-Tossinvest-Account"] == "7"
    assert limiter.groups == ["ORDER"]


def test_a_limit_sell_carries_its_price_and_never_the_high_value_flag(tmp_path, respx_mock):
    route = respx_mock.post(f"{BASE}/api/v1/orders").mock(return_value=ok(orderId="o-2"))
    oc, _ = make(tmp_path)
    oc.place_order(client_order_id="c-2", symbol="005930", side="SELL", order_type="LIMIT",
                   quantity=1, price=71000)
    sent = body_of(route)
    assert sent["price"] == "71000" and sent["orderType"] == "LIMIT"
    assert "confirmHighValueOrder" not in sent


@pytest.mark.parametrize("kwargs", [
    dict(order_type="LIMIT"),                                   # no price
    dict(order_type="MARKET", price=100),                       # a market order has no price
    dict(order_type="LIMIT", price=0),
    dict(order_type="LIMIT", price=1.5),
    dict(order_type="MARKET", quantity=0),
    dict(order_type="MARKET", quantity=2.5),
    dict(order_type="MARKET", quantity=True),
    dict(order_type="STOP"),
    dict(order_type="MARKET", side="HOLD"),
    dict(order_type="MARKET", symbol="AAPL"),                   # not a 6-character KRX code
    dict(order_type="MARKET", client_order_id=""),
    dict(order_type="MARKET", client_order_id="x" * 37),
    dict(order_type="MARKET", client_order_id="bad id!"),
    dict(order_type="MARKET", client_order_id=None),            # always required here
])
def test_a_bad_order_is_refused_before_anything_is_sent(tmp_path, respx_mock, kwargs):
    route = respx_mock.post(f"{BASE}/api/v1/orders").mock(return_value=ok(orderId="o"))
    oc, limiter = make(tmp_path)
    args = dict(client_order_id="c-1", symbol="005930", side="BUY", order_type="MARKET",
                quantity=1) | kwargs
    with pytest.raises(ValueError):
        oc.place_order(**args)
    assert route.call_count == 0 and limiter.groups == []


# --- doubt, refusal, retry ------------------------------------------------------------

@pytest.mark.parametrize("status", [400, 403, 409, 422, 429])
def test_a_refusal_is_raised_once_and_never_retried(tmp_path, respx_mock, status):
    route = respx_mock.post(f"{BASE}/api/v1/orders").mock(
        return_value=httpx.Response(status, json={"error": {"code": "invalid-request",
                                                            "requestId": "r1"}}))
    oc, _ = make(tmp_path)
    with pytest.raises(TossApiError) as e:
        oc.place_order(client_order_id="c-1", symbol="005930", side="BUY",
                       order_type="MARKET", quantity=1)
    assert e.value.status == status and route.call_count == 1


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_a_server_error_leaves_the_order_unconfirmed_and_is_not_resent(tmp_path, respx_mock,
                                                                      status):
    route = respx_mock.post(f"{BASE}/api/v1/orders").mock(return_value=httpx.Response(status))
    oc, _ = make(tmp_path)
    with pytest.raises(OrderUnconfirmed) as e:
        oc.place_order(client_order_id="c-9", symbol="005930", side="BUY",
                       order_type="MARKET", quantity=1)
    assert e.value.client_order_id == "c-9" and route.call_count == 1
    assert "다시 보내지 말고" in str(e.value)


@pytest.mark.parametrize("error", [httpx.ReadTimeout("slow"), httpx.ConnectError("down"),
                                   httpx.RemoteProtocolError("cut")])
def test_no_answer_leaves_the_order_unconfirmed_and_is_not_resent(tmp_path, respx_mock, error):
    route = respx_mock.post(f"{BASE}/api/v1/orders").mock(side_effect=error)
    oc, _ = make(tmp_path)
    with pytest.raises(OrderUnconfirmed):
        oc.place_order(client_order_id="c-9", symbol="005930", side="BUY",
                       order_type="MARKET", quantity=1)
    assert route.call_count == 1


def test_an_unreadable_success_answer_is_unconfirmed(tmp_path, respx_mock):
    respx_mock.post(f"{BASE}/api/v1/orders").mock(
        return_value=httpx.Response(200, content=b"not json"))
    oc, _ = make(tmp_path)
    with pytest.raises(OrderUnconfirmed):
        oc.place_order(client_order_id="c-9", symbol="005930", side="BUY",
                       order_type="MARKET", quantity=1)


def test_a_401_is_sent_again_once_with_a_new_token(tmp_path, respx_mock):
    respx_mock.post(f"{BASE}/oauth2/token").respond(
        json={"access_token": "tok2", "expires_in": 3600})
    route = respx_mock.post(f"{BASE}/api/v1/orders").mock(side_effect=[
        httpx.Response(401, json={"error": {"code": "unauthorized"}}), ok(orderId="o-1")])
    oc, _ = make(tmp_path)
    got = oc.place_order(client_order_id="c-1", symbol="005930", side="BUY",
                         order_type="MARKET", quantity=1)
    assert got.order_id == "o-1" and route.call_count == 2
    assert route.calls[1].request.headers["Authorization"] == "Bearer tok2"
    assert body_of(route) == json.loads(route.calls[0].request.content)    # the same request


def test_two_401s_stop_there(tmp_path, respx_mock):
    respx_mock.post(f"{BASE}/oauth2/token").respond(
        json={"access_token": "tok2", "expires_in": 3600})
    route = respx_mock.post(f"{BASE}/api/v1/orders").mock(
        return_value=httpx.Response(401, json={"error": {"code": "unauthorized"}}))
    oc, _ = make(tmp_path)
    with pytest.raises(TossApiError):
        oc.place_order(client_order_id="c-1", symbol="005930", side="BUY",
                       order_type="MARKET", quantity=1)
    assert route.call_count == 2


def test_an_order_client_needs_an_account(tmp_path):
    with pytest.raises(ValueError, match="TOSS_ACCOUNT_SEQ"):
        make(tmp_path, account_seq=None)


# --- cancel ---------------------------------------------------------------------------

def test_cancel_posts_to_the_order_and_returns_the_new_id(tmp_path, respx_mock):
    route = respx_mock.post(f"{BASE}/api/v1/orders/o-1/cancel").mock(
        return_value=ok(orderId="o-1b"))
    oc, limiter = make(tmp_path)
    assert oc.cancel_order("o-1") == "o-1b"
    assert limiter.groups == ["ORDER"] and route.call_count == 1


def test_an_odd_order_id_never_reaches_the_url(tmp_path, respx_mock):
    oc, _ = make(tmp_path)
    for bad in ("", "../x", "a b", "a/b", "x" * 201):
        with pytest.raises(ValueError):
            oc.cancel_order(bad)


def test_a_long_toss_order_id_of_a_triggered_order_is_accepted(tmp_path, respx_mock):
    """Toss gives a triggered protection order an id of 86 characters (seen 2026-12-22): it
    must be readable, or the live sync stops on it for good."""
    oc, _ = make(tmp_path)
    long_id = "CHmZJd-HzVVID26WtEmGA-B9G2puUzrG1liiDxc1eAXbZXglm_E70Mma7w_4u1PZhYlqADI-59Fuz3v0J5gOww"
    assert len(long_id) == 86
    respx_mock.get(re.compile(rf".*/api/v1/orders/{long_id}$")).mock(
        return_value=httpx.Response(200, json={"result": {**ORDER, "orderId": long_id}}))
    assert oc.get_order(long_id).order_id == long_id


# --- reading orders -------------------------------------------------------------------

ORDER = {"orderId": "o-1", "symbol": "005930", "side": "BUY", "orderType": "LIMIT",
         "timeInForce": "DAY", "status": "PARTIAL_FILLED", "price": "70000", "quantity": "5",
         "currency": "KRW", "orderedAt": "2026-12-21T09:01:00+09:00",
         "execution": {"filledQuantity": "2", "averageFilledPrice": "69950.0",
                       "filledAmount": "139900", "commission": "21", "tax": "0",
                       "filledAt": "2026-12-21T09:01:02+09:00", "settlementDate": None}}


def test_get_order_reads_the_fill(tmp_path, respx_mock):
    route = respx_mock.get(f"{BASE}/api/v1/orders/o-1").mock(return_value=ok(**ORDER))
    oc, limiter = make(tmp_path)
    info = oc.get_order("o-1")
    assert (info.status, info.quantity, info.filled_quantity) == ("PARTIAL_FILLED", 5, 2)
    assert (info.price, info.commission, info.tax) == (70000, 21, 0)
    assert info.average_price == Decimal("69950.0") and info.filled_amount == 139900
    assert info.is_open and not info.is_filled
    assert limiter.groups == ["ORDER_HISTORY"]
    assert route.calls.last.request.headers["X-Tossinvest-Account"] == "7"


def test_a_fractional_average_price_is_normal_but_a_fractional_amount_is_not(tmp_path,
                                                                           respx_mock):
    ex = {**ORDER["execution"], "averageFilledPrice": "69950.5", "filledAmount": "139901"}
    respx_mock.get(f"{BASE}/api/v1/orders/o-1").mock(
        return_value=ok(**{**ORDER, "execution": ex}))
    oc, _ = make(tmp_path)
    info = oc.get_order("o-1")
    assert info.average_price == Decimal("69950.5") and info.filled_amount == 139901
    bad = {**ex, "filledAmount": "139900.5"}
    respx_mock.get(f"{BASE}/api/v1/orders/o-1").mock(
        return_value=ok(**{**ORDER, "execution": bad}))
    with pytest.raises(ValueError, match="whole"):
        oc.get_order("o-1")


def test_a_fill_without_an_amount_is_an_error(tmp_path, respx_mock):
    ex = {**ORDER["execution"], "filledAmount": None}
    respx_mock.get(f"{BASE}/api/v1/orders/o-1").mock(
        return_value=ok(**{**ORDER, "execution": ex}))
    oc, _ = make(tmp_path)
    with pytest.raises(ValueError, match="filledAmount"):
        oc.get_order("o-1")


def test_a_fractional_quantity_is_an_error_not_a_rounding(tmp_path, respx_mock):
    respx_mock.get(f"{BASE}/api/v1/orders/o-1").mock(
        return_value=ok(**{**ORDER, "quantity": "2.5"}))
    oc, _ = make(tmp_path)
    with pytest.raises(ValueError, match="whole"):
        oc.get_order("o-1")


def test_a_market_order_in_flight_has_no_price_yet(tmp_path, respx_mock):
    raw = {**ORDER, "orderType": "MARKET", "price": None, "status": "PENDING",
           "execution": {"filledQuantity": "0", "averageFilledPrice": None,
                         "filledAmount": None, "commission": None, "tax": None}}
    respx_mock.get(f"{BASE}/api/v1/orders/o-1").mock(return_value=ok(**raw))
    oc, _ = make(tmp_path)
    info = oc.get_order("o-1")
    assert info.price is None and info.average_price is None and info.filled_quantity == 0


def test_list_open_orders_filters_by_symbol(tmp_path, respx_mock):
    route = respx_mock.get(f"{BASE}/api/v1/orders").mock(
        return_value=ok(orders=[ORDER], nextCursor=None, hasNext=False))
    oc, _ = make(tmp_path)
    assert [o.order_id for o in oc.list_open_orders("005930")] == ["o-1"]
    query = dict(route.calls.last.request.url.params)
    assert query == {"status": "OPEN", "symbol": "005930"}


# --- protection (OCO) -----------------------------------------------------------------

def protect(oc, **over):
    args = dict(client_order_id="p-1", symbol="005930", quantity=4, take_trigger=74200,
                take_price=74200, stop_trigger=67900, stop_price=67600,
                expire_date=date(2027, 3, 21), today=TODAY)
    return oc.place_protection(**args | over)


def test_a_protection_is_one_oco_sell_with_take_profit_first(tmp_path, respx_mock):
    route = respx_mock.post(f"{BASE}/api/v1/conditional-orders").mock(
        return_value=ok(conditionalOrderId="k-1", clientOrderId="p-1"))
    oc, limiter = make(tmp_path)
    assert protect(oc) == Placed("k-1", "p-1")
    assert body_of(route) == {
        "clientOrderId": "p-1", "symbol": "005930", "type": "OCO", "quantity": "4",
        "orderType": "LIMIT", "expireDate": "2027-03-21",
        "first": {"orderSide": "SELL", "triggerPrice": "74200", "orderPrice": "74200"},
        "second": {"orderSide": "SELL", "triggerPrice": "67900", "orderPrice": "67600"}}
    assert limiter.groups == ["CONDITIONAL_ORDER"]


@pytest.mark.parametrize("over", [
    dict(take_trigger=67900),                                   # take not above stop
    dict(take_trigger=60000, take_price=60000),
    dict(stop_price=68000),                                     # stop sells above its trigger
    dict(take_price=70000 * 3),
    dict(quantity=0),
    dict(stop_trigger=0),
    dict(expire_date=date(2026, 12, 20)),                       # in the past
    dict(expire_date=date(2027, 12, 22)),                       # more than a year
    dict(client_order_id=None),
    dict(symbol="NVDA"),
])
def test_a_bad_protection_is_refused_before_anything_is_sent(tmp_path, respx_mock, over):
    route = respx_mock.post(f"{BASE}/api/v1/conditional-orders").mock(
        return_value=ok(conditionalOrderId="k-1"))
    oc, _ = make(tmp_path)
    with pytest.raises(ValueError):
        protect(oc, **over)
    assert route.call_count == 0


def test_a_protection_that_may_not_have_arrived_is_unconfirmed(tmp_path, respx_mock):
    route = respx_mock.post(f"{BASE}/api/v1/conditional-orders").mock(
        return_value=httpx.Response(503))
    oc, _ = make(tmp_path)
    with pytest.raises(OrderUnconfirmed) as e:
        protect(oc)
    assert e.value.client_order_id == "p-1" and route.call_count == 1


def test_cancel_protection_is_a_delete(tmp_path, respx_mock):
    route = respx_mock.delete(f"{BASE}/api/v1/conditional-orders/k-1").mock(
        return_value=ok())
    oc, limiter = make(tmp_path)
    oc.cancel_protection("k-1")
    assert route.call_count == 1 and limiter.groups == ["CONDITIONAL_ORDER"]


COND = {"conditionalOrderId": "k-1", "type": "OCO", "status": "WATCHING", "symbol": "005930",
        "market": "KR", "quantity": "4", "orderType": "LIMIT", "expireDate": "2027-03-21",
        "first": {"type": "PROFIT_RATE", "status": "WATCHING", "orderSide": "SELL",
                  "triggerPrice": "74200", "orderPrice": "74200", "triggeredOrderId": None},
        "second": {"type": "STOP", "status": "WATCHING", "orderSide": "SELL",
                   "triggerPrice": "67900", "orderPrice": "67600", "triggeredOrderId": None},
        "createdAt": "2026-12-21T09:02:00+09:00"}


def test_get_protection_reads_both_legs(tmp_path, respx_mock):
    respx_mock.get(f"{BASE}/api/v1/conditional-orders/k-1").mock(return_value=ok(**COND))
    oc, limiter = make(tmp_path)
    info = oc.get_protection("k-1")
    assert (info.type, info.status, info.quantity) == ("OCO", "WATCHING", 4)
    assert [(l["side"], l["trigger"], l["price"]) for l in info.legs] == [
        ("SELL", 74200, 74200), ("SELL", 67900, 67600)]
    assert limiter.groups == ["CONDITIONAL_ORDER_HISTORY"]


def test_open_protections_are_listed_across_pages(tmp_path, respx_mock):
    pages = [ok(conditionalOrders=[COND], nextCursor="c2", hasNext=True),
             ok(conditionalOrders=[{**COND, "conditionalOrderId": "k-2"}], nextCursor=None,
                hasNext=False)]
    route = respx_mock.get(f"{BASE}/api/v1/conditional-orders").mock(side_effect=pages)
    oc, _ = make(tmp_path)
    assert [p.conditional_id for p in oc.list_open_protections("005930")] == ["k-1", "k-2"]
    assert dict(route.calls[1].request.url.params)["cursor"] == "c2"
    assert dict(route.calls[0].request.url.params) == {"status": "OPEN", "limit": "100",
                                                       "symbol": "005930"}


# --- the read-only client stays read-only ---------------------------------------------

def test_the_read_client_still_sends_only_gets():
    source = Path(client_module.__file__).read_text(encoding="utf-8")
    assert not re.search(r"\.(post|put|patch|delete|request)\(", source)


def test_only_the_orders_module_writes():
    root = Path(orders_module.__file__).parent
    for path in root.glob("*.py"):
        if path.name in ("orders.py", "auth.py"):         # auth: the token request
            continue
        assert not re.search(r"\.(post|put|patch|delete)\(", path.read_text(encoding="utf-8")), \
            path.name


# --- US protection: dollar prices with cents, a US ticker ------------------------------

def us_protect(oc, **over):
    args = dict(client_order_id="us-1", symbol="NVDA", quantity=1,
                take_trigger=Decimal("145.10"), take_price=Decimal("145.10"),
                stop_trigger=Decimal("132.79"), stop_price=Decimal("131.46"),
                expire_date=date(2027, 3, 21), today=TODAY)
    return oc.place_us_protection(**args | over)


def test_a_us_protection_is_an_oco_sell_with_cent_prices(tmp_path, respx_mock):
    route = respx_mock.post(f"{BASE}/api/v1/conditional-orders").mock(
        return_value=ok(conditionalOrderId="u-1", clientOrderId="us-1"))
    oc, limiter = make(tmp_path)
    assert us_protect(oc) == Placed("u-1", "us-1")
    assert body_of(route) == {
        "clientOrderId": "us-1", "symbol": "NVDA", "type": "OCO", "quantity": "1",
        "orderType": "LIMIT", "expireDate": "2027-03-21",
        "first": {"orderSide": "SELL", "triggerPrice": "145.10", "orderPrice": "145.10"},
        "second": {"orderSide": "SELL", "triggerPrice": "132.79", "orderPrice": "131.46"}}
    assert limiter.groups == ["CONDITIONAL_ORDER"]


@pytest.mark.parametrize("over", [
    dict(symbol="005930"), dict(symbol="nv da"), dict(quantity=0), dict(quantity=1.5),
    dict(take_trigger=Decimal("145.123")), dict(stop_trigger=Decimal("0")),
    dict(take_trigger=Decimal("130")),                        # take below stop
    dict(stop_price=Decimal("133")),                          # stop sells above its trigger
    dict(take_price=Decimal("1000")),                         # absurd take price
    dict(expire_date=date(2028, 3, 21))])
def test_a_bad_us_protection_is_refused_before_anything_is_sent(tmp_path, respx_mock, over):
    route = respx_mock.post(f"{BASE}/api/v1/conditional-orders")
    oc, _ = make(tmp_path)
    with pytest.raises(ValueError):
        us_protect(oc, **over)
    assert not route.called


def test_open_protections_with_dollar_prices_are_listed(tmp_path, respx_mock):
    raw = {"conditionalOrderId": "u-1", "type": "OCO", "status": "WATCHING", "symbol": "NVDA",
           "quantity": "1", "expireDate": "2027-03-21",
           "first": {"status": "WATCHING", "orderSide": "SELL", "triggerPrice": "145.10",
                     "orderPrice": "145.10", "triggeredOrderId": None},
           "second": {"status": "WATCHING", "orderSide": "SELL", "triggerPrice": "132.79",
                      "orderPrice": "131.46", "triggeredOrderId": None}}
    respx_mock.get(f"{BASE}/api/v1/conditional-orders").mock(
        return_value=ok(conditionalOrders=[raw], nextCursor=None, hasNext=False))
    oc, _ = make(tmp_path)
    [info] = oc.list_open_protections()
    assert info.symbol == "NVDA" and info.legs[0]["trigger"] == Decimal("145.10")
    assert info.quantity == 1


def test_cancel_protection_accepts_the_documented_204_without_a_body(tmp_path, respx_mock):
    route = respx_mock.delete(f"{BASE}/api/v1/conditional-orders/k-1").mock(
        return_value=httpx.Response(204))
    oc, _ = make(tmp_path)
    oc.cancel_protection("k-1")
    assert route.call_count == 1


def test_listing_orders_skips_dollar_orders_and_a_null_filled_quantity(tmp_path, respx_mock):
    us = {**ORDER, "orderId": "u-1", "symbol": "AAPL", "currency": "USD", "quantity": "0.5"}
    nulled = {**ORDER, "orderId": "k-9", "execution": {**ORDER["execution"],
                                                       "filledQuantity": None,
                                                       "filledAmount": None}}
    respx_mock.get(f"{BASE}/api/v1/orders").mock(
        return_value=ok(orders=[us, nulled, ORDER]))
    oc, _ = make(tmp_path)
    got = oc.list_open_orders()
    assert [o.order_id for o in got] == ["k-9", "o-1"]
    assert got[0].filled_quantity == 0


# --- the whole list of finished orders ---------------------------------------------------

def test_closed_orders_since_a_day_follow_every_page(tmp_path, respx_mock):
    route = respx_mock.get(f"{BASE}/api/v1/orders").mock(side_effect=[
        ok(orders=[{**ORDER, "orderId": "a"}], hasNext=True, nextCursor="n1"),
        ok(orders=[{**ORDER, "orderId": "b"}], hasNext=False, nextCursor=None)])
    oc, _ = make(tmp_path)
    got = oc.list_closed_orders("005930", since=date(2026, 12, 21))
    assert [o.order_id for o in got] == ["a", "b"]
    first, second = (dict(c.request.url.params) for c in route.calls)
    assert first == {"status": "CLOSED", "symbol": "005930", "from": "2026-12-21",
                     "limit": "100"}
    assert second == {**first, "cursor": "n1"}


def test_an_incomplete_list_of_closed_orders_is_an_error(tmp_path, respx_mock):
    respx_mock.get(f"{BASE}/api/v1/orders").mock(
        return_value=ok(orders=[], hasNext=True, nextCursor=None))
    oc, _ = make(tmp_path)
    with pytest.raises(RuntimeError):
        oc.list_closed_orders("005930", since=date(2026, 12, 21))
