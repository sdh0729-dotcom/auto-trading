"""The paper trading API (the React app's /api/paper, /api/orders, /api/auto): one order per
confirm, nothing on GET, real and paper money never mixed. The real engine, broker and ledger
on a tmp data root with a fake read-only client and injected clocks: no server, no network.

The old server-rendered pages are gone; their handlers and rules are the same functions behind
/api, so every rule the old page tests checked is checked here on the JSON answer. A 303 of
the old pages is {"ok": true, "redirect": "<old-style location>"} (HTTP 200) under /api."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from autotrade.app import security, stocks
from autotrade.app.account import AccountCache, Snapshot
from autotrade.app.paper import control
from autotrade.app.paper.engine import NOT_RUNNING, STOP_ALERT_PREFIX
from autotrade.app.paper.types import OrderRequest
from autotrade.app.web import create_app
from autotrade.data.store import data_root, save_meta

from tests.test_paper_engine import DAY, ETF, STOCK, Env, t

PASSWORD = "correct horse 비밀번호"
LOCAL = "http://localhost"
FORM = {"content-type": "application/x-www-form-urlencoded", "origin": LOCAL}
EVIL = "<script>alert(1)</script>"
EVIL_SYMBOL = "000020"
DELISTED = "000010"
REAL_TOTAL = 1214538
PAPER_CASH = 100000
# the paper screens' JSON (GET); the result of a handle that does not exist is a paper answer too
PAPER_APIS = ("/api/paper", "/api/orders", f"/api/orders?symbol={STOCK}", "/api/auto",
              "/api/orders/result/nothing")
STATUS_UNREADABLE = "엔진 상태를 읽을 수 없습니다"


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
        return Snapshot(total_krw=Decimal("1214538"), day_pnl_krw=Decimal("-3500"),
                        cash_krw=Decimal("200000"), holdings=(), fills=(), usd_krw=None,
                        taken_at=t(9, 0), problems=())


class Web:
    """A logged-in React app on the server: form posts with the csrf field, JSON answers."""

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

    def get(self, path, status=200):
        """The JSON of a GET."""
        r = self.http.get(path)
        assert r.status_code == status, (path, r.status_code)
        return r.json()

    def post(self, path, fields=None, csrf=True):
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

    def confirm(self, token, **extra):
        """Where the confirm leads: `/orders/result/<handle>` (read with `result`)."""
        r = self.post("/api/orders/confirm", {"token": token, **extra})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ok"] is True and set(body) == {"ok", "redirect"}, body
        return body["redirect"]

    def result(self, where):
        """The result screen's JSON of a redirect `/orders/result/<handle>`."""
        assert where.startswith("/orders/result/"), where
        return self.get("/api" + where)

    def order(self, **fields):
        """Review, confirm and the result's JSON."""
        return self.result(self.confirm(self.token(**fields)))


@pytest.fixture
def web(env):
    return Web(env.engine, env.client)


def section(text, name):
    """The old pages' card parser; kept only for the test files that still import it."""
    found = re.search(rf'<section class="card" id="{name}">(.*?)</section>', text, re.S)
    assert found, name
    return found.group(1)


def orders(env, side=None):
    return [o for o in env.state.orders.values() if side in (None, o.side)]


def files():
    """Every file under the data root with its content hash (the login's file and the real
    account's value history, which the home answer records, aside)."""
    root = data_root()
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and p.name not in ("auth.json", "value-history.json")}


def open_stop_unfilled(env):
    env.hold_limit(3)
    env.client.bar(STOCK, t(9, 10), 9000, 9000, 9000, 9000)
    env.client.price[STOCK] = 9000
    env.step(9, 10, 30)
    assert env.state.positions[STOCK].status == "stop_unfilled"


def open_out_of_range(env):
    b = env.engine.broker
    env.at(9, 5)
    b.set_price_limits(STOCK, DAY, lower=7000, upper=13000)
    b.on_price(STOCK, 10000, env.clock())
    b.place(OrderRequest(symbol=STOCK, side="BUY", order_type="MARKET", quantity=2), token="x")
    env.client.price[STOCK] = 9000
    env.step(9, 5, 30)
    assert env.state.positions[STOCK].status == "out_of_range"


def holding(web, symbol=STOCK):
    [h] = [h for h in web.get("/api/paper")["holdings"] if h["symbol"] == symbol]
    return h


# --- the buy flow -----------------------------------------------------------------------

def test_order_form_has_the_stock_and_its_current_price(web):
    body = web.get(f"/api/orders?symbol={STOCK}")
    assert body["view"] == "order.html" and body["live"] is True and body["ok"] is True
    assert body["stock"]["name"] == "삼성전자" and body["picker"] is False
    assert body["market"]["price"] == 10000 and body["side"] == "BUY"
    assert body["cash"] == PAPER_CASH and body["tick"] == 10
    assert "token" not in body and "csrf" not in body


def test_review_shows_the_estimate_and_places_nothing(env, web):
    r = web.review()
    assert r.status_code == 200
    body = r.json()
    assert body["view"] == "order_confirm.html" and body["kind"] == "order" and body["token"]
    assert body["order"] == {"kind": "order", "symbol": STOCK, "side": "BUY", "qty": 2,
                             "order_type": "MARKET", "price": None}
    # market buy of 2 at 10,000 + 1 tick: 20,020 + commission 4
    estimate = body["estimate"]
    assert (estimate["unit"], estimate["gross"], estimate["commission"], estimate["total"]) == \
        (10010, 20020, 4, 20024)
    assert estimate["protection"]["take_trigger"] == 10610                 # take-profit
    assert estimate["protection"]["stop_trigger"] == 9710                  # stop trigger
    assert estimate["protection"]["stop_price"] == 9660                    # its order price
    assert (body["stop_percent"], body["take_percent"]) == ("3", "6")
    assert not orders(env)


def test_limit_review_with_a_blank_price_uses_the_current_price(web):
    body = web.review(order_type="LIMIT", price="").json()
    assert body["order"]["price"] == 10000 and body["estimate"]["gross"] == 20000
    body = web.review(order_type="LIMIT", price="9,900").json()
    assert body["order"]["price"] == 9900 and body["estimate"]["gross"] == 19800


def test_confirm_twice_places_one_order_and_shows_the_same_result(env, web):
    token = web.token()
    first = web.confirm(token)
    assert first.startswith("/orders/result/")
    assert token not in first
    second = web.confirm(token)
    assert second == first
    assert len(orders(env, "BUY")) == 1
    body = web.result(first)
    assert body["kind"] == "result" and body["ok"] is True and body["refresh"] is False
    assert "모의 매수가 체결되었습니다" in body["text"] and body["live"] is True
    assert body["stock_name"] == "삼성전자" and body["done"]["quantity"] == 2
    before = files()
    assert web.result(first) == body                  # a reload sends nothing again
    assert files() == before
    assert env.state.positions[STOCK].qty == 2
    assert env.state.positions[STOCK].status == "protected"


def test_a_confirm_while_the_first_is_still_running_goes_to_the_same_result(env, web):
    entered, release = threading.Event(), threading.Event()
    real = env.engine.request_buy
    calls = []

    def slow(*args, **kwargs):
        calls.append(args)
        entered.set()
        assert release.wait(5)
        return real(*args, **kwargs)

    env.engine.request_buy = slow
    token = web.token()
    answers = []
    first = threading.Thread(target=lambda: answers.append(web.confirm(token)))
    first.start()
    try:
        assert entered.wait(5)
        second = web.confirm(token)
        waiting = web.result(second)
        assert "처리 중" in waiting["text"] and waiting["refresh"] is True
    finally:
        release.set()
        first.join(5)
    assert answers == [second] and len(calls) == 1
    done = web.result(second)
    assert "모의 매수가 체결되었습니다" in done["text"] and done["refresh"] is False
    assert len(orders(env, "BUY")) == 1


def test_the_confirm_sends_what_was_reviewed_not_what_the_body_says(env, web):
    web.confirm(web.token(), quantity="9", symbol=ETF, side="SELL", price="1")
    [o] = orders(env)
    assert (o.symbol, o.side, o.quantity) == (STOCK, "BUY", 2)


def test_an_unknown_or_expired_token_places_nothing(env, web):
    body = web.result(web.confirm("never-reviewed"))
    assert body["ok"] is False and "주문 결과를 찾을 수 없습니다" in body["text"]
    body = web.result(web.confirm(""))                # no token at all
    assert body["ok"] is False and "주문 결과를 찾을 수 없습니다" in body["text"]
    token = web.token()
    web.now += 301
    body = web.result(web.confirm(token))
    assert body["ok"] is False and "확인 화면이 오래되어" in body["text"]
    assert not orders(env)


def test_a_restart_cannot_replay_a_confirm_and_still_shows_an_accepted_order(env, web):
    token = web.token()
    where = web.confirm(token)
    again = Web(env.engine, env.client)               # a fresh app: its memory is empty
    assert again.confirm(token) == where
    assert len(orders(env)) == 1
    assert "접수된 주문" in again.result(where)["text"]


def test_an_unexpected_failure_never_claims_the_order_was_refused(env, web):
    def broken(*args, **kwargs):
        raise RuntimeError("secret 123-45-678901")

    env.engine.request_buy = broken
    where = web.confirm(web.token())
    body = web.result(where)
    assert "접수 여부를 확인" in body["text"]
    assert "123-45" not in web.http.get("/api" + where).text


@pytest.mark.parametrize("fields,reason", [
    ({"quantity": "6"}, "1회 매수 한도"),
    ({"quantity": "11", "order_type": "LIMIT", "price": "10000"}, "주문 가능 금액이 부족"),
    ({"order_type": "LIMIT", "price": "20000"}, "가격 제한폭"),
])
def test_a_refused_order_shows_why(env, web, fields, reason):
    body = web.order(**fields)
    assert body["ok"] is False and reason in body["text"]
    assert not orders(env)


def test_a_warned_stock_is_refused_with_the_warning(env, web):
    env.client.warnings[STOCK] = ["OVERHEATED"]
    body = web.order()
    assert body["ok"] is False and "단기과열" in body["text"]
    assert not orders(env)


@pytest.mark.parametrize("fields,reason", [
    ({"quantity": "0"}, "수량"), ({"quantity": "-1"}, "수량"), ({"quantity": "+3"}, "수량"),
    ({"quantity": "3_000"}, "수량"), ({"quantity": " 3"}, "수량"), ({"quantity": "1.5"}, "수량"),
    ({"quantity": ""}, "수량"), ({"quantity": "９"}, "수량"),
    ({"order_type": "LIMIT", "price": "1e4"}, "가격"),
    ({"order_type": "LIMIT", "price": "0"}, "가격"),
    ({"order_type": "LIMIT", "price": "10001"}, "호가 단위"),
    ({"side": "SHORT"}, "매수"), ({"order_type": "STOP"}, "지정가"),
    ({"symbol": "999999"}, "종목"), ({"symbol": "../../x"}, "종목"),
    ({"symbol": DELISTED}, "상장폐지"), ({"kind": "nonsense"}, "요청"),
])
def test_bad_input_is_refused_at_review(env, web, fields, reason):
    r = web.review(**fields)
    assert r.status_code == 400
    body = r.json()
    assert body["ok"] is False and reason in body["error"] and "token" not in body
    assert body["view"] == "order.html" and body["live"] is True
    assert not orders(env)


def test_a_market_order_without_a_price_cannot_be_confirmed(env, web):
    env.client.broken.add("prices")
    r = web.review()
    body = r.json()
    assert r.status_code == 400 and "token" not in body and "현재가" in body["error"]


def test_unreadable_stock_list_refuses_orders(env, web):
    (data_root() / "kr" / "meta.parquet").write_bytes(b"not parquet")
    stocks.clear_cache()
    r = web.review()
    assert r.status_code == 400 and "token" not in r.json()
    assert not orders(env)


def test_selling_protected_shares_through_the_form(env, web):
    assert "체결" in web.order()["text"]
    env.at(9, 6)
    r = web.review(side="SELL", quantity="2")
    body = r.json()
    assert body["order"]["side"] == "SELL" and body["estimate"]["tax"] > 0
    assert body["estimate"]["total"] == (body["estimate"]["gross"] - body["estimate"]["commission"]
                                         - body["estimate"]["tax"])     # 받을 금액
    assert body["protective_open"] is False            # the protection is watched, not an open sell
    done = web.result(web.confirm(body["token"]))
    assert "모의 매도가 체결되었습니다" in done["text"]
    assert STOCK not in env.state.positions


def test_sell_side_is_preselected(web):
    assert web.get(f"/api/orders?symbol={STOCK}&side=SELL")["side"] == "SELL"
    assert web.get(f"/api/orders?symbol={STOCK}&side=x")["side"] == "BUY"


def test_a_refused_sell_review_keeps_the_sell_side_and_what_was_entered(web):
    r = web.review(side="SELL", quantity="x")
    assert r.status_code == 400
    body = r.json()
    assert body["side"] == "SELL" and body["entered"]["quantity"] == "x"


def test_a_delisted_stock_has_no_order_form(web):
    body = web.get(f"/api/orders?symbol={DELISTED}")
    assert body["picker"] is True and body["market"] is None and body["stock"]["delisted"]
    assert web.get(f"/api/orders?symbol={STOCK}")["picker"] is False


# --- request safety ---------------------------------------------------------------------

POSTS = {"/api/ai/switch", "/api/watchlist", "/api/basket", "/api/paper/stop",
         "/api/orders/review", "/api/orders/confirm", "/api/orders/cancel", "/api/paper/answer",
         "/api/auto", "/api/auto/sell", "/api/auto/buy", "/api/stocks/{symbol}/summary"}
OLD_POSTS = ("/orders/review", "/orders/confirm", "/orders/cancel", "/paper/stop",
             "/paper/answer", "/auto", "/auto/sell", "/auto/buy", "/basket", "/ai/switch",
             f"/stocks/{STOCK}/summary", "/watchlist")


def test_the_state_changing_routes_are_these_and_none_releases_the_stop(web):
    posts = {r.path for r in web.app.routes
             if set(getattr(r, "methods", None) or ()) - {"GET", "HEAD"}}
    assert posts == POSTS | {"/login", "/logout"}
    paths = {r.path for r in web.app.routes}
    assert not any(word in p for p in paths for word in ("resume", "release"))
    app_dir = Path(__file__).parents[1] / "src" / "autotrade" / "app"
    for name in ("web.py", "paper_web.py", "ai_web.py"):
        assert "release_stop" not in (app_dir / name).read_text(encoding="utf-8")


def test_the_old_form_addresses_take_no_posts(env, web):
    token = web.token()
    before = files()
    for path in OLD_POSTS:
        r = web.post(path, {"token": token, "stop": "5", "take": "10", "symbol": STOCK,
                            "kind": "order", "order_id": "paper-2"})
        assert r.status_code in (404, 405), (path, r.status_code)
    assert files() == before and not orders(env) and not control.stop_active()


@pytest.mark.parametrize("path", sorted(POSTS))
def test_every_post_needs_the_csrf_token(env, web, path):
    token = web.token()
    before = files()
    path = path.replace("{symbol}", STOCK)
    r = web.post(path, {"token": token, "stop": "5", "take": "10", "symbol": STOCK,
                        "kind": "order", "order_id": "paper-2"}, csrf=False)
    assert r.status_code == 403
    assert files() == before and not control.stop_active() and not orders(env)


def test_get_never_changes_state(env, web):
    env.hold_limit(1)
    assert env.buy(1, "LIMIT", 9900).ok               # a pending order
    before = files()
    for path in (*PAPER_APIS, "/api/home", f"/api/stocks/{STOCK}", "/api/session"):
        assert web.http.get(path).status_code == 200, path
    # the state-changing addresses do nothing on a GET
    for path in ("/api/orders/cancel?order_id=paper-2", f"/api/paper/answer?symbol={STOCK}",
                 f"/api/orders/review?symbol={STOCK}", "/api/orders/confirm?token=x",
                 "/api/paper/stop", "/api/auto/sell", "/api/auto/buy?action=cancel"):
        assert web.http.get(path).status_code == 405, path
    # the old pages' addresses only lead to the app
    for path in ("/", "/paper", "/paper/stop", "/orders", "/auto", f"/stocks/{STOCK}",
                 "/orders/cancel?order_id=paper-2", f"/paper/answer?symbol={STOCK}",
                 "/orders/confirm?token=x"):
        r = web.http.get(path)
        assert r.status_code == 303 and r.headers["location"].startswith("/app"), path
    assert files() == before
    assert not control.stop_active()
    assert env.state.open_orders("BUY")


# --- real and paper money ------------------------------------------------------------------

def test_paper_answers_never_read_or_carry_the_real_account(env, web):
    for path in PAPER_APIS:
        r = web.http.get(path)
        assert r.status_code == 200, path
        assert str(REAL_TOTAL) not in r.text and "1,214,538" not in r.text, path
    assert web.real.calls == 0                        # paper answers never read the account
    paper = web.get("/api/paper")
    assert paper["summary"]["cash"] == PAPER_CASH and paper["live"] is True


def test_the_real_account_answer_carries_no_paper_money(env, web):
    real = web.get("/api/home")
    assert real["cards"]["value"] == REAL_TOTAL
    assert str(PAPER_CASH) not in json.dumps(real)
    assert "live" not in real and "summary" not in real


# --- the paper answer ------------------------------------------------------------------------

def test_paper_with_nothing_yet(env, web):
    body = web.get("/api/paper")
    assert body["stop"] is None and body["holdings"] == [] and body["pending"] == []
    assert body["summary"]["cash"] == PAPER_CASH and body["summary"]["value"] == PAPER_CASH
    assert body["portfolio"]["rows"] == [] and body["portfolio"]["cash_weight"] == 100


def test_paper_shows_value_protection_fills_and_limits(env, web):
    assert "체결" in web.order()["text"]
    env.client.price[STOCK] = 10200
    body = web.get("/api/paper")
    # cash 100,000 − 20,024 + 2 × 10,200
    assert body["summary"]["value"] == 100376
    [h] = body["holdings"]
    assert (h["name"], h["quantity"], h["sellable"]) == ("삼성전자", 2, 2)
    assert (h["status"], h["take"], h["stop"]) == ("protected", 10610, 9710)
    assert h["can_sell"] is False                     # the protection is cancelled first
    [fill] = body["fills"]
    assert (fill["side"], fill["price"], fill["quantity"]) == ("BUY", 10010, 2)
    usage = body["usage"]
    assert usage["error"] is None and usage["invested"] == 20024
    assert usage["limits"]["total_invested"] == 100000 and usage["limits"]["daily_loss"] == 3000
    assert (usage["positions"], usage["limits"]["max_positions"]) == (1, 2)


def test_paper_cards_show_value_cost_profit_cash(env, web):
    web.order()
    env.client.price[STOCK] = 10200
    summary = web.get("/api/paper")["summary"]
    assert summary["value"] == 100376
    assert summary["bought"] == int(env.state.positions[STOCK].cost)
    assert summary["open_pnl"] is not None and summary["open_rate"] is not None
    assert summary["cash"] == int(env.state.cash)


def test_unknown_price_is_never_zero(env, web):
    web.order()
    env.client.broken.add("prices")
    body = web.get("/api/paper")
    summary = body["summary"]
    assert summary["value"] is None and summary["open_pnl"] is None and summary["pnl"] is None
    assert summary["bought"] > 0 and summary["cash"] > 0
    [h] = body["holdings"]
    assert h["price"] is None and h["value"] is None and h["pnl"] is None
    assert body["portfolio"] is None


def test_pending_orders_can_be_cancelled(env, web):
    web.order(order_type="LIMIT", price="9900")
    [o] = orders(env)
    [p] = web.get("/api/paper")["pending"]
    assert (p["id"], p["price"], p["protective"]) == (o.id, 9900, False)
    r = web.post("/api/orders/cancel", {"order_id": o.id})
    assert r.status_code == 200 and r.json()["redirect"].startswith("/orders/result/")
    assert "주문을 취소했습니다" in web.result(r.json()["redirect"])["text"]
    assert env.state.orders[o.id].status == "CANCELED"
    again = web.post("/api/orders/cancel", {"order_id": o.id}).json()
    assert "취소할 수 없습니다" in web.result(again["redirect"])["text"]
    bad = web.post("/api/orders/cancel", {"order_id": "x"})
    assert bad.status_code == 400 and bad.json()["ok"] is False


def test_unfilled_stop_is_an_alert_and_selling_needs_the_stop_order_cancelled_first(env, web):
    open_stop_unfilled(env)
    body = web.get("/api/paper")
    [h] = body["holdings"]
    assert h["status"] == "stop_unfilled" and h["can_sell"] is False
    assert any("자동으로 시장가 매도하지 않습니다" in a for a in body["alerts"])
    token = web.token(kind="sell_now", symbol=STOCK)
    refused = web.result(web.confirm(token))
    assert refused["ok"] is False and "먼저 취소해야" in refused["text"]
    assert env.state.held(STOCK) == 3
    [o] = env.state.open_orders("SELL")
    assert [(p["id"], p["protective"]) for p in body["pending"]] == [(o.id, True)]
    web.result(web.confirm(cancel_token(web, o.id)))
    done = web.result(web.confirm(web.token(kind="sell_now", symbol=STOCK)))
    assert "모의 매도가 체결되었습니다" in done["text"] and STOCK not in env.state.positions


def test_out_of_range_asks_and_sells_only_after_a_confirm(env, web):
    open_out_of_range(env)
    body = web.get("/api/paper")
    [q] = body["questions"]
    assert q["symbol"] == STOCK and q["name"] == "삼성전자" and "지금 팔까요?" in q["text"]
    assert body["holdings"][0]["status"] == "out_of_range"
    r = web.review(kind="answer", symbol=STOCK)
    assert r.json()["token"] and not orders(env, "SELL")
    assert r.json()["order"]["qty"] == 2
    web.result(web.confirm(r.json()["token"]))
    assert [o.quantity for o in orders(env, "SELL")] == [2]
    assert STOCK not in env.state.positions


def test_out_of_range_can_be_kept(env, web):
    open_out_of_range(env)
    r = web.post("/api/paper/answer", {"symbol": STOCK})
    assert r.status_code == 200
    assert "팔지 않고 둡니다" in web.result(r.json()["redirect"])["text"]
    body = web.get("/api/paper")
    assert body["questions"] == [] and body["holdings"][0]["status"] == "out_of_range"
    assert not orders(env, "SELL")


def test_engine_alerts_are_in_every_paper_answer(env, web):
    env.engine._alerts["error"] = "매매 엔진 오류(test): 점검"
    for path in ("/api/paper", "/api/orders", "/api/auto"):
        assert "매매 엔진 오류(test): 점검" in web.get(path)["alerts"], path


def test_unreadable_ledger_is_said_so(env, web):
    web.order()
    env.led.path.write_text("garbage\n")
    body = web.get("/api/paper")
    assert "모의 장부를 읽을 수 없" in body["ledger_error"]
    assert body["summary"] is None and body["holdings"] is None and body["usage"] is None
    for path in ("/api/orders", "/api/auto"):
        body = web.get(path)
        assert "모의 장부를 읽을 수 없" in body["ledger_error"], path
        assert body["pending" if path == "/api/orders" else "protections"] is None, path


def cancel_token(web, order_id):
    r = web.post("/api/orders/cancel", {"order_id": order_id})
    assert r.status_code == 200, r.status_code
    return r.json()["token"]


def test_cancelling_a_protective_order_needs_a_confirm(env, web):
    open_stop_unfilled(env)
    [o] = env.state.open_orders("SELL")
    before = env.led.path.read_bytes()
    r = web.post("/api/orders/cancel", {"order_id": o.id})
    assert r.status_code == 200 and env.led.path.read_bytes() == before
    body = r.json()
    assert body["kind"] == "cancel" and body["view"] == "order_confirm.html"
    assert body["cancelled"]["id"] == o.id and body["stock_name"] == "삼성전자"
    assert "redirect" not in body
    where = web.confirm(body["token"])
    assert "주문을 취소했습니다" in web.result(where)["text"]
    assert env.state.orders[o.id].status == "CANCELED"
    after = env.led.path.read_bytes()
    assert web.confirm(body["token"]) == where and env.led.path.read_bytes() == after


def test_an_old_protective_cancel_confirm_cancels_nothing(env, web):
    open_stop_unfilled(env)
    [o] = env.state.open_orders("SELL")
    token = cancel_token(web, o.id)
    web.now += 301
    assert "확인 화면이 오래되어" in web.result(web.confirm(token))["text"]
    assert env.state.orders[o.id].is_open


# --- what was reviewed is what is used ------------------------------------------------------

CHANGED = "설정이 바뀌어 다시 확인해 주십시오"


@pytest.mark.parametrize("fields", [{}, {"order_type": "LIMIT", "price": "9900"}])
def test_ratios_changed_after_the_review_send_nothing(env, web, fields):
    token = web.token(**fields)
    saved = web.post("/api/auto", {"stop": "10", "take": "30"})
    assert saved.status_code == 200 and saved.json()["redirect"] == "/auto?saved=1"
    assert CHANGED in web.result(web.confirm(token))["text"]
    assert not orders(env) and not env.state.protections
    assert CHANGED not in web.order(**fields)["text"]      # reviewed again: sent
    assert len(orders(env)) == 1


def test_the_engine_checks_the_reviewed_ratios_itself(env):
    env.engine.set_exit_rates(Decimal("0.05"), Decimal("0.10"))
    old = (Decimal("0.03"), Decimal("0.06"))
    r = env.engine.request_buy(STOCK, 1, "MARKET", None, "t1", rates=old)
    assert not r.ok and CHANGED in r.message and not orders(env)
    r = env.engine.request_buy(STOCK, 1, "MARKET", None, "t2",
                               rates=(Decimal("0.050"), Decimal("0.1")))
    assert r.ok, r.message


def test_an_answer_sells_only_the_reviewed_quantity(env, web):
    open_out_of_range(env)
    token = web.token(kind="answer", symbol=STOCK)            # reviewed: 2 shares
    env.led.create_order("own", OrderRequest(symbol=STOCK, side="SELL", order_type="LIMIT",
                                             quantity=1, price=12000), at=env.clock())
    assert "수량이 바뀌어" in web.result(web.confirm(token))["text"]
    assert [o.quantity for o in orders(env, "SELL")] == [1]    # only the user's own
    assert env.state.held(STOCK) == 2


# --- a failing engine report ----------------------------------------------------------------

def test_a_failing_engine_status_is_an_alert_not_an_error(env, web, monkeypatch):
    def boom():
        raise RuntimeError("secret 123-45-678901")

    monkeypatch.setattr(env.engine, "status", boom)
    for path in ("/api/paper", "/api/orders", "/api/auto", "/api/orders/result/x"):
        r = web.http.get(path)
        assert r.status_code == 200, path
        assert r.json()["alerts"] == [STATUS_UNREADABLE], path
        assert "123-45" not in r.text, path
    env.engine.release()                                    # not running: also asks status
    body = web.get("/api/orders")
    assert body["live"] is False and body["note"] == NOT_RUNNING
    assert "매매 엔진이 실행 중이 아닙니다" in NOT_RUNNING


def test_the_stop_is_said_once_by_its_banner(env, web):
    assert web.post("/api/paper/stop").status_code == 200
    assert env.engine.status()["alerts"][-1].startswith(STOP_ALERT_PREFIX)
    for path in ("/api/paper", "/api/orders", "/api/auto"):
        body = web.get(path)
        assert body["stop"]["reason"], path
        assert not any(a.startswith(STOP_ALERT_PREFIX) for a in body["alerts"]), path


# --- the emergency stop -------------------------------------------------------------------

def test_stop_flow(env, web):
    web.order(order_type="LIMIT", price="9900")
    assert not control.stop_active()
    r = web.post("/api/paper/stop")
    assert r.status_code == 200
    assert r.json()["ok"] is True and "비상 정지를 켰습니다" in r.json()["message"]
    assert control.stop_active()
    assert [o.status for o in orders(env)] == ["CANCELED"]
    for path in ("/api/paper", "/api/orders", "/api/auto"):
        assert web.get(path)["stop"]["reason"] == "앱에서 비상 정지를 켰습니다", path
    refused = web.order()                              # a new buy is refused with the reason
    assert refused["ok"] is False and "비상 정지" in refused["text"]
    assert len(orders(env)) == 1


def test_stop_works_without_an_engine(env):
    web = Web(None, env.client, "매매 엔진이 다른 곳에서 실행 중입니다")
    r = web.post("/api/paper/stop")
    assert r.status_code == 200 and control.stop_active()
    text = r.json()["message"]
    assert "새 매수를 막았습니다" in text and "취소하지 못했습니다" in text


# --- no engine ----------------------------------------------------------------------------

@pytest.mark.parametrize("released", [False, True])
def test_without_a_running_engine_there_are_notes_and_no_orders(env, released):
    env.hold_limit(1)
    assert env.buy(1, "LIMIT", 9900).ok
    [pending] = env.state.open_orders("BUY")
    web = Web(env.engine, env.client)
    token = web.token()                                # reviewed while it was running
    if released:
        env.engine.release()
        note = "매매 엔진이 실행 중이 아닙니다"
    else:
        note = "매매 엔진이 다른 곳에서 실행 중입니다"
        web.app.state.engine, web.app.state.engine_note = None, note
    before = env.led.path.read_bytes()
    for path in ("/api/paper", f"/api/orders?symbol={STOCK}", "/api/auto"):
        body = web.get(path)
        assert body["live"] is False and note in body["note"], path
    r = web.review()
    assert r.status_code == 409 and note in r.json()["note"] and "token" not in r.json()
    assert note in web.result(web.confirm(token))["text"]
    for path, fields in (("/api/orders/cancel", {"order_id": pending.id}),
                         ("/api/paper/answer", {"symbol": STOCK})):
        r = web.post(path, fields)
        assert note in web.result(r.json()["redirect"])["text"], path
    r = web.post("/api/auto", {"stop": "5", "take": "10"})
    assert r.status_code == 409 and note in r.json()["note"] and r.json()["error"]
    assert env.led.path.read_bytes() == before
    assert not (data_root() / "app" / "settings.json").exists()
    assert web.get("/api/home")["cards"]["value"] == REAL_TOTAL


# --- the auto answer ------------------------------------------------------------------------

def test_ratios_are_stored_and_apply_to_new_buys(env, web):
    body = web.get("/api/auto")
    assert (body["stop_percent"], body["take_percent"]) == ("3", "6") and body["saved"] is False
    r = web.post("/api/auto", {"stop": "2.5", "take": "10"})
    assert r.status_code == 200 and r.json()["redirect"] == "/auto?saved=1"
    path = data_root() / "app" / "settings.json"
    assert json.loads(path.read_text()) == {"stop": "0.025", "take": "0.1"}
    assert path.stat().st_mode & 0o777 == 0o600
    assert env.engine.exit_rates() == (Decimal("0.025"), Decimal("0.1"))
    assert env.new_engine(acquire=False).exit_rates() == env.engine.exit_rates()
    saved = web.get("/api/auto?saved=1")
    assert saved["saved"] is True
    assert (saved["stop_percent"], saved["take_percent"]) == ("2.5", "10")
    web.order()
    p = env.state.active_protection(STOCK)
    assert p.first.trigger_price == 11010 and p.second.trigger_price == 9760


@pytest.mark.parametrize("stop,take", [
    ("0.9", "6"), ("10.1", "6"), ("3", "1.9"), ("3", "31"), ("-3", "6"), ("nan", "6"),
    ("3", "Infinity"), ("abc", "6"), ("", "6"), ("1e0", "6")])
def test_ratios_out_of_range_are_refused(env, web, stop, take):
    r = web.post("/api/auto", {"stop": stop, "take": take})
    assert r.status_code == 400
    body = r.json()
    assert body["ok"] is False and ("1~10%" in body["error"] or "2~30%" in body["error"])
    assert env.engine.exit_rates() == (Decimal("0.03"), Decimal("0.06"))
    assert not (data_root() / "app" / "settings.json").exists()


def test_a_broken_settings_file_is_reported_and_blocks_buys(env, web):
    (data_root() / "app").mkdir(parents=True, exist_ok=True)
    (data_root() / "app" / "settings.json").write_text('{"stop": "0.5"}')
    assert "settings.json" in web.get("/api/auto")["unusable"]
    refused = web.order()
    assert refused["ok"] is False and "settings.json" in refused["text"]
    assert not orders(env)


def test_auto_lists_limits_protections_events_and_incidents(env, web):
    web.order()
    env.led.append({"type": "incident", "kind": "monitoring_gap",
                    "detail": "[k 1] 005930 정규장 3분을 평가하지 못했습니다"})
    body = web.get("/api/auto")
    limits = body["limits"]
    assert limits["error"] is None
    assert (limits["total_invested"], limits["per_order"], limits["max_positions"],
            limits["daily_loss"]) == (100000, 50000, 2, 3000)
    [p] = body["protections"]
    assert p["name"] == "삼성전자" and p["record"]["first"]["trigger_price"] == 10610
    assert p["record"]["second"]["order_price"] == 9660
    titles = [e["title"] for e in body["events"]]
    assert {"매수 주문", "매수 체결", "보호 매도 등록"} <= set(titles)
    [incident] = body["incidents"]
    assert incident["label"] == "감시 공백" and "3분" in incident["detail"]
    assert "[k 1]" not in json.dumps(body, ensure_ascii=False)


def test_a_manual_settlement_has_a_korean_title(env, web):
    web.order()
    [oid] = env.led.state().orders
    env.led.append({"type": "manual_resolved", "order_id": oid, "outcome": "void"})
    event = web.get("/api/auto")["events"][0]
    assert (event["title"], event["name"], event["text"]) == ("수동 정리", "삼성전자",
                                                              "확인 불가로 정리")


def test_only_the_latest_100_events_are_listed(env, web):
    for i in range(120):
        env.led.append({"type": "incident", "kind": "engine_error", "detail": f"번호{i:03d}"})
    events = web.get("/api/auto")["events"]
    texts = [e["text"] for e in events]
    assert len(events) == 100
    assert "번호119" in texts and "번호019" not in texts
    assert texts.index("번호119") < texts.index("번호118")


def test_invalid_limits_file_is_reported(env, web):
    (data_root() / "app").mkdir(parents=True, exist_ok=True)
    (data_root() / "app" / "limits.json").write_text("{bad")
    limits = web.get("/api/auto")["limits"]
    # the error comes with the default numbers: the error is what counts (the test engine
    # reads its limits from a stub, so blocking the buy is the engine tests' job)
    assert "limits.json" in limits["error"]
    usage = web.get("/api/paper")["usage"]
    assert "limits.json" in usage["error"] and "limits" not in usage


# --- untrusted names --------------------------------------------------------------------------

def test_names_are_data_in_json_answers_never_a_page(env, web):
    env.client.price[EVIL_SYMBOL] = 10000
    env.client.limits[EVIL_SYMBOL] = (7000, 13000)
    env.client.bars[EVIL_SYMBOL] = {}
    answers = [web.review(symbol=EVIL_SYMBOL, order_type="LIMIT", price="9900"),
               web.http.get(f"/api/orders?symbol={EVIL_SYMBOL}")]
    env.led.create_order("evil", OrderRequest(symbol=EVIL_SYMBOL, side="BUY",
                                             order_type="LIMIT", quantity=1, price=9900))
    env.led.append({"type": "incident", "kind": "engine_error", "detail": EVIL})
    answers += [web.http.get(p) for p in ("/api/paper", "/api/orders", "/api/auto",
                                          f"/api/orders?symbol=%22%3E{EVIL}")]
    for r in answers:
        assert r.headers["content-type"].startswith("application/json"), r.text
        assert r.headers["x-content-type-options"] == "nosniff"
        assert "default-src 'self'" in r.headers["content-security-policy"]
    # the name is handed over as it is: the React app shows it as text
    assert answers[0].json()["stock_name"] == EVIL
    assert [p["name"] for p in answers[2].json()["pending"]] == [EVIL]
    assert len(answers[-1].json()["symbol"]) <= stocks.MAX_QUERY


# --- login ----------------------------------------------------------------------------------

def test_a_paper_answer_without_login_is_a_401(env):
    app = create_app(AccountCache(Real()), engine=env.engine)
    client = TestClient(app, base_url=LOCAL, follow_redirects=False)
    for path in PAPER_APIS:
        r = client.get(path)
        assert r.status_code == 401 and r.json() == {"ok": False}, path
    r = client.post("/api/orders/confirm", content="token=x", headers=FORM)
    assert r.status_code == 401 and r.json() == {"ok": False}
    r = client.get("/paper")
    assert r.status_code == 303 and r.headers["location"] == "/login"
    assert not orders(env)


# ------------------------------------------------------------------ portfolio review
def test_portfolio_shows_sector_weights_and_cash(env, web):
    from autotrade.app import portfolio
    portfolio.save_sectors({STOCK: "반도체"})
    web.order()
    result = web.get("/api/paper")["portfolio"]
    [sector] = result["sectors"]
    assert sector["name"] == "반도체" and sector["weight"] == 100    # the pie's one slice
    [row] = result["rows"]
    assert row["sector"] == "반도체" and row["name"] == "삼성전자"
    assert 0 < result["cash_weight"] < 100
    warnings = " ".join(result["warnings"])
    assert "종목 쏠림" in warnings and "업종 쏠림" in warnings    # one stock = all of the holdings


def test_portfolio_unclassified_symbol_is_etc_and_never_a_sector_warning(env, web):
    web.order()
    result = web.get("/api/paper")["portfolio"]
    assert [s["name"] for s in result["sectors"]] == ["기타"]
    assert not any(w.startswith("업종 쏠림") for w in result["warnings"])


def test_portfolio_without_holdings_says_so(web):
    result = web.get("/api/paper")["portfolio"]
    assert result["rows"] == [] and result["sectors"] == [] and result["warnings"] == []


def test_portfolio_unknown_price_is_unknown_not_zero(env, web):
    web.order()
    env.client.broken.add("prices")
    assert web.get("/api/paper")["portfolio"] is None
