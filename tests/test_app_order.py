"""The order screen as JSON (/api/orders): what a securities app shows before one decides,
and an amount in won turned into a quantity by the server. The review and confirm steps
themselves are in test_app_orders_api / test_app_paper_pages."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal
from urllib.parse import urlencode

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from autotrade.app import basket, quote, security, stocks
from autotrade.app.account import AccountCache, Snapshot
from autotrade.app.paper.ledger import KST
from autotrade.app.web import create_app
from autotrade.data.store import data_root, save_meta
from autotrade.toss.client import CandlePage

from tests.test_paper_engine import DAY, ETF, STOCK, Env, t

# ---------------------------------------------------------------- shared helpers
# (copied here on purpose: the old page tests they came from are being rewritten;
#  test_app_auto and test_app_auto_buy import them from this file)
PASSWORD = "correct horse 비밀번호"
LOCAL = "http://localhost"
FORM = {"content-type": "application/x-www-form-urlencoded", "origin": LOCAL}
DELISTED = "000010"
EVIL_SYMBOL = "000020"
EVIL = "<script>alert(1)</script>"
REAL_TOTAL = 1214538


@pytest.fixture(autouse=True)
def fresh_cache():
    stocks.clear_cache()
    yield
    stocks.clear_cache()


@pytest.fixture(autouse=True)
def meta():
    rows = {STOCK: ("삼성전자", False, "stock"), ETF: ("KODEX 200", False, "etf"),
            DELISTED: ("삼성옛날", True, "stock"), EVIL_SYMBOL: (EVIL, False, "stock")}
    save_meta("kr", pd.DataFrame(
        {"name": [r[0] for r in rows.values()], "delisted": [r[1] for r in rows.values()],
         "product": [r[2] for r in rows.values()]},
        index=pd.Index(list(rows), name="symbol")))


@pytest.fixture
def env(tmp_path):
    e = Env(data_root() / "app" / "paper")
    e.tmp.mkdir(parents=True, exist_ok=True)
    e.at(9, 5)
    yield e
    e.engine.release()


class Real:
    """The real account's cache: counts reads."""

    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return Snapshot(total_krw=Decimal(REAL_TOTAL), day_pnl_krw=Decimal("-3500"),
                        cash_krw=Decimal("200000"), holdings=(), fills=(), usd_krw=None,
                        taken_at=t(9, 0), problems=())


class Web:
    """A logged-in React app on the JSON API."""

    def __init__(self, engine, client=None, note=None):
        self.now = 1_800_000_000.0
        self.real = Real()
        self.cache = AccountCache(self.real)
        security.set_password(PASSWORD)
        self.app = create_app(self.cache, client, clock=lambda: self.now, engine=engine,
                              engine_note=note)
        self.http = TestClient(self.app, base_url=LOCAL, follow_redirects=False)
        done = self.http.post("/login", content=urlencode({"password": PASSWORD}),
                              headers=FORM)
        assert done.status_code == 303
        self.csrf = security.csrf_token(self.http.cookies["session"])

    def get(self, path, status=200, **params):
        r = self.http.get(path, params=params)
        assert r.status_code == status, (path, r.status_code, r.text)
        return r.json()

    def post(self, path, fields=None, csrf=True):
        assert path.startswith("/api/"), path
        fields = dict(fields or {})
        if csrf:
            fields["csrf"] = self.csrf
        return self.http.post(path, content=urlencode(fields), headers=FORM)

    def review(self, **fields):
        base = {"kind": "order", "symbol": STOCK, "side": "BUY", "quantity": "2",
                "order_type": "MARKET", "price": ""}
        return self.post("/api/orders/review", {**base, **fields})

    def token(self, **fields):
        r = self.review(**fields)
        assert r.status_code == 200, r.text
        return r.json()["token"]

    def confirm(self, token):
        r = self.post("/api/orders/confirm", {"token": token})
        assert r.status_code == 200, r.text
        where = r.json()["redirect"]
        assert where.startswith("/orders/result/")
        return where.replace("/orders/", "/api/orders/", 1)

    def order(self, **fields):
        """Review, confirm and the result as data."""
        return self.get(self.confirm(self.token(**fields)))


def orders(env, side=None):
    return [o for o in env.state.orders.values() if side in (None, o.side)]


# ---------------------------------------------------------------- candles
COLS = ["timestamp", "open", "high", "low", "close", "volume"]


def daily(rows):
    return pd.DataFrame([{"timestamp": pd.Timestamp(day, tz=KST), "open": o, "high": h,
                          "low": low, "close": c, "volume": v}
                         for day, o, h, low, c, v in rows], columns=COLS)


def minutes(day, closes, start=(9, 1)):
    first = datetime(day.year, day.month, day.day, *start, tzinfo=KST)
    return pd.DataFrame([{"timestamp": pd.Timestamp(first + timedelta(minutes=i)),
                          "open": c, "high": c, "low": c, "close": c, "volume": 10}
                         for i, c in enumerate(closes)], columns=COLS)


ROWS = [(date(2026, 11, 30), 9900, 10300, 9800, 10100, 500),
        (date(2026, 12, 1), 10100, 10200, 9900, 10000, 800),
        (DAY, 10050, 10400, 9950, 10300, 300)]


# ---------------------------------------------------------------- the numbers
def test_the_quote_has_the_change_from_the_previous_close_and_today_so_far():
    got = quote.summarize(CandlePage(daily(ROWS), None),
                          CandlePage(minutes(DAY, [10050, 10200, 10300]), None),
                          {"timestamp": f"{DAY}T09:05:00+09:00", "upperLimitPrice": "13000",
                           "lowerLimitPrice": "7000"}, 10300, DAY)
    assert got["prev_close"] == 10000 and got["change"] == 300 and got["rate"] == pytest.approx(0.03)
    assert (got["open"], got["high"], got["low"], got["volume"]) == (10050, 10400, 9950, 300)
    assert (got["upper"], got["lower"]) == (13000, 7000)
    assert [v for _, v in got["daily"]] == [10100, 10000, 10300]
    assert [label for label, _ in got["minute"]] == ["09:01", "09:02", "09:03"]


def test_before_the_open_the_last_close_is_the_previous_one_and_nothing_is_made_up():
    got = quote.summarize(CandlePage(daily(ROWS[:2]), None), None, None, 10000, DAY)
    assert got["prev_close"] == 10000 and got["change"] == 0
    assert got["open"] is None and got["high"] is None and got["minute"] == []
    assert got["upper"] is None


def test_unknown_stays_unknown():
    got = quote.summarize(None, None, None, None, DAY)
    assert got["change"] is None and got["rate"] is None and got["prev_close"] is None
    assert got["daily"] == [] and got["minute"] == []


def test_the_largest_quantity_whose_total_fits_the_amount():
    def total(qty):
        return qty * 10_010 + round(qty * 10_010 * 0.00015)
    assert quote.quantity_for(total, 500_000) == 49
    assert total(49) <= 500_000 < total(50)
    assert quote.quantity_for(total, 10_000) == 0
    assert quote.quantity_for(total, 0) == 0


def test_the_quantity_has_a_ceiling():
    assert quote.quantity_for(lambda n: n, 10 ** 9, cap=999_999) == 999_999
    assert quote.quantity_for(lambda n: n, 10 ** 9) == 999_999


# ---------------------------------------------------------------- the screen's data
@pytest.fixture
def web(env):
    real = env.client.get_candles

    def candles(symbol, interval, before=None, count=200, adjusted=True):
        env.client.calls.append(("candles", symbol, interval))
        if "candles" in env.client.broken:
            raise RuntimeError("candles is down")
        if interval == "1d":
            return CandlePage(daily(ROWS), None)
        return CandlePage(minutes(DAY, [10050, 10200, 10300, 10250]), None)

    env.client.get_candles = candles
    env.client.real_candles = real
    env.at(9, 6)
    return Web(env.engine, env.client)


def page(web, **params):
    return web.get("/api/orders", **params)


def test_without_a_stock_it_helps_to_find_one_by_name(env, web):
    basket.add(ETF)
    web.order(quantity="3")                         # something held
    body = page(web)
    assert body["picker"] is True and body["view"] == "order.html"
    assert body["held"] == [{"symbol": STOCK, "name": "삼성전자", "qty": 3}]
    assert body["wanted"] == [{"symbol": ETF, "name": "KODEX 200"}]


def test_a_search_lists_stocks_that_can_be_ordered(web):
    found = page(web, q="삼성")["found"]
    assert [(s["symbol"], s["name"]) for s in found] == [(STOCK, "삼성전자")]
    assert DELISTED not in [s["symbol"] for s in found]     # delisted: no order
    assert page(web, q="zzzz")["found"] == []


def test_the_order_page_has_what_one_decides_on(env, web):
    body = page(web, symbol=STOCK)
    assert body["picker"] is False and body["stock"]["name"] == "삼성전자"
    m = body["market"]
    assert m["price"] == 10000 and m["prev_close"] == 10000
    assert (m["open"], m["high"], m["low"]) == (10050, 10400, 9950)
    assert (m["upper"], m["lower"]) == (13000, 7000) and m["volume"] == 300
    assert m["change"] == 0 and m["rate"] == 0
    assert len(m["daily"]) == 3 and m["minute"][0][0] == "09:01"
    assert body["cash"] == 100000


def test_the_order_screen_is_paper_only_and_never_reads_the_real_account(env, web):
    before = web.real.calls
    r = web.http.get("/api/orders", params={"symbol": STOCK})
    assert r.status_code == 200 and r.json()["live"] is True
    assert str(REAL_TOTAL) not in r.text and r.json()["cash"] == 100000   # the paper cash
    assert web.real.calls == before
    assert "csrf" not in r.json()                     # the form token stays out of the data


def test_the_change_is_given_with_the_direction(env, web):
    env.client.price[STOCK] = 10_300
    m = page(web, symbol=STOCK)["market"]
    assert m["change"] == 300 and m["rate"] == pytest.approx(0.03)


def test_a_holding_is_given_with_its_average_price(env, web):
    web.order(quantity="3")
    holding = page(web, symbol=STOCK)["holding"]
    assert holding["qty"] == 3 and holding["avg"] == 10010


def test_amounts_become_quantities_on_the_server(env, web):
    # only what the cash covers: 500,000 and 1,000,000 are more than the 100,000 cash
    assert page(web, symbol=STOCK)["hints"] == [{"amount": 100000, "qty": 9}]


def test_the_form_gets_the_numbers_it_estimates_with(env, web):
    body = page(web, symbol=STOCK)
    assert body["tick"] == 10 and body["market"]["price"] == 10000
    assert body["fee"] > 0 and body["cash"] == 100000 and body["sellable"] == 0
    assert "2000:1" in body["ticks"] and "50000:50" in body["ticks"]
    assert body["ticks"].endswith(":1000")


def test_an_amount_alone_is_enough_to_review_a_buy(env, web):
    r = web.review(quantity="", amount="50,010", order_type="LIMIT", price="10,000")
    assert r.status_code == 200
    got = r.json()
    assert got["order"]["qty"] == 5 and got["estimate"]["gross"] == 50000
    assert got["estimate"]["total"] == 50008
    assert not orders(env)


def test_the_amount_is_the_most_it_may_cost_commission_included(env, web):
    r = web.review(quantity="", amount="50,010", order_type="LIMIT", price="10,000")
    assert r.json()["order"]["qty"] == 5               # 5 x 10,000 + 8 fee fits, not 6
    r = web.review(quantity="", amount="50,000", order_type="LIMIT", price="10,000")
    assert r.json()["order"]["qty"] == 4               # 5 would cost 50,008
    r = web.review(quantity="", amount="10,000", order_type="LIMIT", price="10,000")
    assert r.status_code == 400 and "1주 값보다 작습니다" in r.json()["error"]
    assert not orders(env)


def test_an_amount_for_a_market_buy_counts_the_slippage(env, web):
    r = web.review(quantity="", amount="50,000", order_type="MARKET", price="")
    assert r.json()["order"]["qty"] == 4               # 10,010 each: 5 would cost 50,050


def test_a_quantity_wins_over_an_amount(env, web):
    r = web.review(quantity="2", amount="900,000", order_type="LIMIT", price="10,000")
    got = r.json()
    assert got["order"]["qty"] == 2 and got["estimate"]["gross"] == 20000


@pytest.mark.parametrize("amount", ["abc", "-5", "1e9", "0"])
def test_a_bad_amount_is_refused(env, web, amount):
    r = web.review(quantity="", amount=amount)
    assert r.status_code == 400 and r.json()["ok"] is False and r.json()["error"]
    assert "token" not in r.json() and not orders(env)


def test_an_amount_is_for_buying_only(env, web):
    web.order(quantity="3")
    r = web.review(side="SELL", quantity="", amount="50,000")
    assert r.status_code == 400 and "매수만" in r.json()["error"]
    assert not orders(env, "SELL")


def test_selling_offers_the_whole_holding(env, web):
    web.order(quantity="3")
    body = page(web, symbol=STOCK, side="SELL")
    assert body["side"] == "SELL" and body["sellable"] == 3


def test_when_candles_fail_the_price_is_still_there(env, web):
    env.client.broken.add("candles")
    body = page(web, symbol=STOCK)
    assert body["picker"] is False and body["market"]["price"] == 10000
    assert body["market"]["daily"] == [] and body["market"]["minute"] == []
    assert body["market"]["prev_close"] is None             # unknown, not made up


def test_a_delisted_stock_cannot_be_ordered(env, web):
    body = page(web, symbol=DELISTED)
    assert body["picker"] is True and body["stock"]["delisted"] is True
    assert body["market"] is None
    r = web.review(symbol=DELISTED)
    assert r.status_code == 400 and "상장폐지된 종목은 주문할 수 없습니다" in r.json()["error"]
    assert not orders(env)


def test_with_little_cash_there_are_no_hints(env, web):
    web.order(quantity="4")
    body = page(web, symbol=STOCK)
    assert body["cash"] < 100_000 and body["hints"] == []


def test_when_nothing_can_be_bought_with_the_hint_amounts_there_are_no_hints(env, web):
    env.client.price[STOCK] = 500_000
    env.client.limits[STOCK] = (400_000, 700_000)
    body = page(web, symbol=STOCK)
    assert body["cash"] == 100_000 and body["hints"] == []


# ---------------------------------------------------------------- after the review
def test_an_amount_next_to_a_quantity_that_costs_more_is_refused(env, web):
    """What a script that filled the quantity from an old price would send."""
    r = web.review(quantity="5", amount="50,050", order_type="MARKET", price="")
    assert r.status_code == 400 and "금액을 넘" in r.json()["error"] and not orders(env)
    r = web.review(quantity="4", amount="50,050", order_type="MARKET", price="")
    assert r.status_code == 200                          # 40,040 + fee: within the amount


def test_the_price_is_read_once_for_an_amount(env, web):
    """A price that moves while the order is worked out cannot make it dearer than asked."""
    real = env.client.get_prices
    seen = []

    def climbing(symbols):
        seen.append(1)
        env.client.price[STOCK] = 10_000 + 500 * (len(seen) - 1)
        return real(symbols)

    env.client.get_prices = climbing
    r = web.review(quantity="", amount="50,010", order_type="LIMIT", price="")
    assert r.status_code == 200 and len(seen) == 1
    got = r.json()
    assert got["order"]["qty"] == 5 and got["estimate"]["total"] == 50008


def test_a_refused_review_keeps_what_was_typed(env, web):
    r = web.review(quantity="", amount="10,000", order_type="LIMIT", price="10,000")
    assert r.status_code == 400
    entered = r.json()["entered"]
    assert entered["amount"] == "10,000" and entered["price"] == "10,000"
    assert entered["order_type"] == "LIMIT" and "csrf" not in entered


def test_a_refused_review_does_not_ask_toss_again_for_the_whole_page(env, web):
    page(web, symbol=STOCK)
    before = len([c for c in env.client.calls if c[0] == "candles"])
    web.review(quantity="", amount="abc")
    page(web, symbol=STOCK)
    assert len([c for c in env.client.calls if c[0] == "candles"]) == before
