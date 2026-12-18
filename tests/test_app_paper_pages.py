"""The paper trading pages: one order per confirm, nothing on GET, real and paper money never
mixed. The real engine, broker and ledger on a tmp data root with a fake read-only client and
injected clocks: no server, no network."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from autotrade.app import security, stocks
from autotrade.app.account import AccountCache, Snapshot
from autotrade.app.paper import control
from autotrade.app.paper.engine import STOP_ALERT_PREFIX, STOP_NOTE, WATCH_NOTE
from autotrade.app.paper.ledger import Ledger
from autotrade.app.paper.types import OrderRequest
from autotrade.app.web import create_app
from autotrade.data.store import data_root, save_meta

from tests.test_paper_engine import DAY, ETF, STOCK, Env, t

PASSWORD = "correct horse 비밀번호"
LOCAL = "http://localhost"
FORM = {"content-type": "application/x-www-form-urlencoded", "origin": LOCAL}
PAPER_BADGE = '<span class="badge paper">모의</span>'
REAL_BADGE = '<span class="badge">보기 전용</span>'
EVIL = "<script>alert(1)</script>"
EVIL_SYMBOL = "000020"
DELISTED = "000010"
REAL_TOTAL = "1,214,538원"
PAPER_CASH = "100,000원"
REFRESH = 'http-equiv="refresh"'
PAPER_PAGES = ("/paper", "/paper/stop", "/orders", f"/orders?symbol={STOCK}", "/auto",
               "/orders/result/nothing")
OWN_SCRIPT = '<script src="/static/order.js" defer></script>'


def no_foreign_script(text):
    """The order screen's own script file is the only one; nothing else runs."""
    return "<script" not in text.replace(OWN_SCRIPT, "")


CSRF_RE = re.compile(r'name="csrf" value="([^"]*)"')
TOKEN_RE = re.compile(r'name="token" value="([^"]*)"')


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
    """A logged-in browser on the app."""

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
        r = self.http.get(path)
        assert r.status_code == status, (path, r.status_code)
        return r.text

    def post(self, path, fields=None, csrf=True):
        fields = dict(fields or {})
        if csrf:
            fields["csrf"] = self.csrf
        return self.http.post(path, content=urlencode(fields), headers=FORM)

    def review(self, **fields):
        base = {"kind": "order", "symbol": STOCK, "side": "BUY", "quantity": "2",
                "order_type": "MARKET", "price": ""}
        return self.post("/orders/review", {**base, **fields})

    def token(self, **fields):
        r = self.review(**fields)
        assert r.status_code == 200, r.text
        found = TOKEN_RE.findall(r.text)
        assert len(found) == 1, r.text
        return found[0]

    def confirm(self, token, **extra):
        r = self.post("/orders/confirm", {"token": token, **extra})
        assert r.status_code == 303, r.text
        return r.headers["location"]

    def order(self, **fields):
        """Review, confirm and the result page's text."""
        return self.get(self.confirm(self.token(**fields)))


@pytest.fixture
def web(env):
    return Web(env.engine, env.client)


def section(text, name):
    found = re.search(rf'<section class="card" id="{name}">(.*?)</section>', text, re.S)
    assert found, name
    return found.group(1)


def orders(env, side=None):
    return [o for o in env.state.orders.values() if side in (None, o.side)]


def files():
    """Every file under the data root with its content hash (the login's file and the real
    account's value history, which the home page records, aside)."""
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


# --- the buy flow -----------------------------------------------------------------------

def test_order_form_prefills_the_current_price_with_limit_as_default(web):
    text = web.get(f"/orders?symbol={STOCK}")
    assert "삼성전자" in text and PAPER_BADGE in text
    assert 'action="/orders/review"' in text
    assert re.search(r'name="price"[^>]*value="10000"', text)
    assert re.search(r'value="LIMIT"[^>]*checked', text)
    assert not re.search(r'value="MARKET"[^>]*checked', text)
    assert 'value="BUY"' in text and 'value="SELL"' in text
    assert STOP_NOTE in text and WATCH_NOTE in text
    assert REFRESH not in text and no_foreign_script(text)


def test_review_shows_the_estimate_and_places_nothing(env, web):
    r = web.review()
    assert r.status_code == 200
    text = r.text
    assert PAPER_BADGE in text and REAL_BADGE not in text
    # market buy of 2 at 10,000 + 1 tick: 20,020 + commission 4
    assert "10,010원" in text and "20,020원" in text and "4원" in text and "20,024원" in text
    assert "10,610원" in text                          # take-profit
    assert "9,710원" in text and "9,660원" in text      # stop trigger and its order price
    assert STOP_NOTE in text and WATCH_NOTE in text
    assert 'action="/orders/confirm"' in text and REFRESH not in text
    assert not orders(env)


def test_limit_review_with_a_blank_price_uses_the_current_price(web):
    r = web.review(order_type="LIMIT", price="")
    assert "20,000원" in r.text and "10,000원" in r.text
    r = web.review(order_type="LIMIT", price="9,900")
    assert "19,800원" in r.text


def test_confirm_twice_places_one_order_and_shows_the_same_result(env, web):
    token = web.token()
    first = web.confirm(token)
    assert first.startswith("/orders/result/")
    assert token not in first
    second = web.confirm(token)
    assert second == first
    assert len(orders(env, "BUY")) == 1
    text = web.get(first)
    assert "모의 매수가 체결되었습니다" in text and PAPER_BADGE in text
    assert "삼성전자" in text and STOP_NOTE in text and WATCH_NOTE in text
    before = files()
    assert web.get(first) == text                     # a reload sends nothing again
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
        waiting = web.get(second)
        assert "처리 중" in waiting and REFRESH in waiting
    finally:
        release.set()
        first.join(5)
    assert answers == [second] and len(calls) == 1
    done = web.get(second)
    assert "모의 매수가 체결되었습니다" in done and REFRESH not in done
    assert len(orders(env, "BUY")) == 1


def test_the_confirm_sends_what_was_reviewed_not_what_the_body_says(env, web):
    web.confirm(web.token(), quantity="9", symbol=ETF, side="SELL", price="1")
    [o] = orders(env)
    assert (o.symbol, o.side, o.quantity) == (STOCK, "BUY", 2)


def test_an_unknown_or_expired_token_places_nothing(env, web):
    text = web.get(web.confirm("never-reviewed"))
    assert "주문 결과를 찾을 수 없습니다" in text
    token = web.token()
    web.now += 301
    text = web.get(web.confirm(token))
    assert "확인 화면이 오래되어" in text
    assert not orders(env)


def test_a_restart_cannot_replay_a_confirm_and_still_shows_an_accepted_order(env, web):
    token = web.token()
    where = web.confirm(token)
    again = Web(env.engine, env.client)               # a fresh app: its memory is empty
    assert again.confirm(token) == where
    assert len(orders(env)) == 1
    assert "접수된 주문" in again.get(where)


def test_an_unexpected_failure_never_claims_the_order_was_refused(env, web):
    def broken(*args):
        raise RuntimeError("secret 123-45-678901")

    env.engine.request_buy = broken
    text = web.get(web.confirm(web.token()))
    assert "접수 여부를 확인" in text and "123-45" not in text


@pytest.mark.parametrize("fields,reason", [
    ({"quantity": "6"}, "1회 매수 한도"),
    ({"quantity": "11", "order_type": "LIMIT", "price": "10000"}, "주문 가능 금액이 부족"),
    ({"order_type": "LIMIT", "price": "20000"}, "가격 제한폭"),
])
def test_a_refused_order_shows_why(env, web, fields, reason):
    text = web.order(**fields)
    assert reason in text
    assert not orders(env)


def test_a_warned_stock_is_refused_with_the_warning(env, web):
    env.client.warnings[STOCK] = ["OVERHEATED"]
    assert "단기과열" in web.order()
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
    assert reason in r.text and 'name="token"' not in r.text
    assert PAPER_BADGE in r.text
    assert not orders(env)


def test_a_market_order_without_a_price_cannot_be_confirmed(env, web):
    env.client.broken.add("prices")
    r = web.review()
    assert 'name="token"' not in r.text and "현재가" in r.text


def test_unreadable_stock_list_refuses_orders(env, web):
    (data_root() / "kr" / "meta.parquet").write_bytes(b"not parquet")
    stocks.clear_cache()
    r = web.review()
    assert r.status_code == 400 and 'name="token"' not in r.text


def test_selling_protected_shares_through_the_form(env, web):
    assert "체결" in web.order()
    env.at(9, 6)
    r = web.review(side="SELL", quantity="2")
    assert "받을 금액" in r.text and "세금" in r.text
    text = web.get(web.confirm(TOKEN_RE.findall(r.text)[0]))
    assert "모의 매도가 체결되었습니다" in text
    assert STOCK not in env.state.positions


# --- request safety ---------------------------------------------------------------------

POSTS = {"/orders/review", "/orders/confirm", "/orders/cancel", "/paper/stop",
         "/paper/answer", "/auto", "/auto/sell", "/auto/buy",
         "/basket", "/ai/switch", "/stocks/{symbol}/summary", "/watchlist",
         # the React app's JSON twins: same guard (form body + csrf), same functions behind
         "/api/ai/switch", "/api/watchlist", "/api/basket", "/api/paper/stop",
         "/api/orders/review", "/api/orders/confirm", "/api/orders/cancel", "/api/paper/answer",
         "/api/auto", "/api/auto/sell", "/api/auto/buy"}


def test_the_state_changing_routes_are_these_and_none_releases_the_stop(web):
    posts = {r.path for r in web.app.routes
             if set(getattr(r, "methods", None) or ()) - {"GET", "HEAD"}}
    assert posts == POSTS | {"/login", "/logout"}
    paths = {r.path for r in web.app.routes}
    assert not any(word in p for p in paths for word in ("resume", "release"))
    app_dir = Path(__file__).parents[1] / "src" / "autotrade" / "app"
    for name in ("web.py", "paper_web.py", "ai_web.py"):
        assert "release_stop" not in (app_dir / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("path", sorted(POSTS))
def test_every_post_needs_the_csrf_token(env, web, path):
    token = web.token()
    before = files()
    r = web.post(path, {"token": token, "stop": "5", "take": "10", "symbol": STOCK,
                        "kind": "order", "order_id": "paper-2"}, csrf=False)
    assert r.status_code == 403
    assert files() == before and not control.stop_active()


def test_get_never_changes_state(env, web):
    env.hold_limit(1)
    assert env.buy(1, "LIMIT", 9900).ok               # a pending order
    before = files()
    for path in (*PAPER_PAGES, "/", f"/stocks/{STOCK}",
                 f"/orders/cancel?order_id=paper-2", f"/paper/answer?symbol={STOCK}",
                 f"/orders/review?symbol={STOCK}", "/orders/confirm?token=x"):
        assert web.http.get(path).status_code in (200, 404, 405), path
    assert files() == before
    assert not control.stop_active()


# --- the paper page ---------------------------------------------------------------------

def test_every_paper_page_shows_the_paper_badge_and_the_real_ones_do_not(env, web):
    for path in PAPER_PAGES:
        text = web.get(path)
        assert PAPER_BADGE in text and REAL_BADGE not in text, path
        assert STOP_NOTE in text and WATCH_NOTE in text, path
        assert no_foreign_script(text) and REAL_TOTAL not in text, path
    assert web.real.calls == 0                        # paper pages never read the account
    for path in ("/", "/stocks", f"/stocks/{STOCK}"):
        text = web.get(path)
        assert REAL_BADGE in text and PAPER_BADGE not in text, path


def test_real_and_paper_money_are_never_on_the_same_page(env, web):
    paper = web.get("/paper")
    real = web.get("/")
    assert PAPER_CASH in paper and REAL_TOTAL not in paper
    assert REAL_TOTAL in real and PAPER_CASH not in real
    for text in (paper, real):
        assert 'href="/"' in text and 'href="/paper"' in text
        assert "실계좌" in text and "모의" in text


def test_paper_page_with_nothing_yet(env, web):
    text = web.get("/paper")
    assert text.index('href="/paper/stop"') < text.index('id="summary"')
    assert "비상 정지" in text and "보유 종목이 없습니다" in text
    assert PAPER_CASH in section(text, "summary")
    assert REFRESH in text                            # nothing to press: it refreshes


def test_paper_page_shows_value_protection_fills_and_limits(env, web):
    assert "체결" in web.order()
    env.client.price[STOCK] = 10200
    text = web.get("/paper")
    summary = section(text, "summary")
    # cash 100,000 − 20,024 + 2 × 10,200
    assert "100,376원" in summary
    holdings = section(text, "holdings")
    assert "삼성전자" in holdings and "2주" in holdings
    assert "보호 중 · 익절 10,610원 / 손절 9,710원" in holdings
    assert "보호 없음" not in holdings
    assert "매수" in section(text, "fills") and "10,010원" in section(text, "fills")
    limits = section(text, "limits")
    assert "20,024원" in limits and "100,000원" in limits and "3,000원" in limits
    assert "1 / 2종목" in limits


def test_unknown_price_is_never_zero_on_the_paper_page(env, web):
    web.order()
    env.client.broken.add("prices")
    text = web.get("/paper")
    assert "확인 불가" in section(text, "summary")
    assert "100,376원" not in text


def test_pending_orders_can_be_cancelled(env, web):
    web.order(order_type="LIMIT", price="9900")
    [o] = orders(env)
    text = web.get("/paper")
    pending = section(text, "pending")
    assert "9,900원" in pending and f'value="{o.id}"' in pending
    assert 'action="/orders/cancel"' in pending and REFRESH not in text
    r = web.post("/orders/cancel", {"order_id": o.id})
    assert r.status_code == 303
    assert "주문을 취소했습니다" in web.get(r.headers["location"])
    assert env.state.orders[o.id].status == "CANCELED"
    again = web.post("/orders/cancel", {"order_id": o.id})
    assert "취소할 수 없습니다" in web.get(again.headers["location"])
    assert web.post("/orders/cancel", {"order_id": "x"}).status_code == 400


def test_unfilled_stop_is_red_and_selling_needs_the_stop_order_cancelled_first(env, web):
    open_stop_unfilled(env)
    text = web.get("/paper")
    holdings = section(text, "holdings")
    assert 'class="state error">손절 주문 미체결' in holdings
    assert "먼저 손절 주문을 취소해 주십시오" in holdings and "지금 팔기" not in holdings
    assert "side=SELL" not in holdings
    assert "자동으로 시장가 매도하지 않습니다" in section(text, "alerts")
    token = web.token(kind="sell_now", symbol=STOCK)
    assert "먼저 취소해야" in web.get(web.confirm(token))
    assert env.state.held(STOCK) == 3
    [o] = env.state.open_orders("SELL")
    assert f'value="{o.id}"' in section(text, "pending")
    web.get(web.confirm(cancel_token(web, o.id)))
    done = web.get(web.confirm(web.token(kind="sell_now", symbol=STOCK)))
    assert "모의 매도가 체결되었습니다" in done and STOCK not in env.state.positions


def test_out_of_range_asks_and_sells_only_after_a_confirm(env, web):
    open_out_of_range(env)
    text = web.get("/paper")
    assert "지금 팔까요?" in section(text, "questions")
    assert "보호 없음" in section(text, "holdings")
    r = web.review(kind="answer", symbol=STOCK)
    assert 'name="token"' in r.text and not orders(env, "SELL")
    web.get(web.confirm(TOKEN_RE.findall(r.text)[0]))
    assert [o.quantity for o in orders(env, "SELL")] == [2]
    assert STOCK not in env.state.positions


def test_out_of_range_can_be_kept(env, web):
    open_out_of_range(env)
    r = web.post("/paper/answer", {"symbol": STOCK})
    assert r.status_code == 303
    assert "팔지 않고 둡니다" in web.get(r.headers["location"])
    text = web.get("/paper")
    assert "지금 팔까요?" not in text and "보호 없음" in text
    assert not orders(env, "SELL")


def test_engine_alerts_are_shown_in_red(env, web):
    env.engine._alerts["error"] = "매매 엔진 오류(test): 점검"
    for path in ("/paper", "/orders", "/auto"):
        alerts = section(web.get(path), "alerts")
        assert "매매 엔진 오류(test): 점검" in alerts and 'class="error"' in alerts, path


def test_unreadable_ledger_is_said_so(env, web):
    web.order()
    env.led.path.write_text("garbage\n")
    for path in ("/paper", "/orders", "/auto"):
        text = web.get(path)
        assert "모의 장부를 읽을 수 없" in text and PAPER_CASH not in section_or(text, "summary")


def section_or(text, name):
    found = re.search(rf'<section class="card" id="{name}">(.*?)</section>', text, re.S)
    return found.group(1) if found else ""


def cancel_token(web, order_id):
    r = web.post("/orders/cancel", {"order_id": order_id})
    assert r.status_code == 200, r.status_code
    [token] = TOKEN_RE.findall(r.text)
    return token


def test_cancelling_a_protective_order_needs_a_confirm(env, web):
    open_stop_unfilled(env)
    [o] = env.state.open_orders("SELL")
    before = env.led.path.read_bytes()
    r = web.post("/orders/cancel", {"order_id": o.id})
    assert r.status_code == 200 and env.led.path.read_bytes() == before
    assert "보호가 풀립니다" in r.text and PAPER_BADGE in r.text
    assert STOP_NOTE in r.text and 'action="/orders/confirm"' in r.text
    token = TOKEN_RE.findall(r.text)[0]
    where = web.confirm(token)
    assert "주문을 취소했습니다" in web.get(where)
    assert env.state.orders[o.id].status == "CANCELED"
    after = env.led.path.read_bytes()
    assert web.confirm(token) == where and env.led.path.read_bytes() == after


def test_an_old_protective_cancel_confirm_cancels_nothing(env, web):
    open_stop_unfilled(env)
    [o] = env.state.open_orders("SELL")
    token = cancel_token(web, o.id)
    web.now += 301
    assert "확인 화면이 오래되어" in web.get(web.confirm(token))
    assert env.state.orders[o.id].is_open


# --- what was reviewed is what is used ------------------------------------------------------

CHANGED = "설정이 바뀌어 다시 확인해 주십시오"


@pytest.mark.parametrize("fields", [{}, {"order_type": "LIMIT", "price": "9900"}])
def test_ratios_changed_after_the_review_send_nothing(env, web, fields):
    token = web.token(**fields)
    assert web.post("/auto", {"stop": "10", "take": "30"}).status_code == 303
    assert CHANGED in web.get(web.confirm(token))
    assert not orders(env) and not env.state.protections
    assert CHANGED not in web.order(**fields)             # reviewed again: sent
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
    text = web.get(web.confirm(token))
    assert "수량이 바뀌어" in text
    assert [o.quantity for o in orders(env, "SELL")] == [1]    # only the user's own
    assert env.state.held(STOCK) == 2


# --- a failing engine report ----------------------------------------------------------------

def test_a_failing_engine_status_is_an_alert_not_an_error(env, web, monkeypatch):
    def boom():
        raise RuntimeError("secret 123-45-678901")

    monkeypatch.setattr(env.engine, "status", boom)
    for path in ("/paper", "/orders", "/auto", "/paper/stop", "/orders/result/x"):
        text = web.get(path)
        assert "엔진 상태를 읽을 수 없습니다" in section(text, "alerts"), path
        assert "123-45" not in text
    env.engine.release()                                    # not running: also asks status
    assert "매매 엔진이 실행 중이 아닙니다" in web.get("/orders")


def test_the_stop_is_said_once_by_its_banner(env, web):
    web.post("/paper/stop")
    assert env.engine.status()["alerts"][-1].startswith(STOP_ALERT_PREFIX)
    for path in ("/paper", "/orders", "/auto"):
        assert web.get(path).count(STOP_ALERT_PREFIX) == 1, path


# --- the emergency stop -------------------------------------------------------------------

def test_stop_flow(env, web):
    web.order(order_type="LIMIT", price="9900")
    confirm = web.get("/paper/stop")
    assert 'action="/paper/stop"' in confirm and "lab app resume" in confirm
    assert not control.stop_active()
    r = web.post("/paper/stop")
    assert r.status_code == 303
    assert "비상 정지를 켰습니다" in web.get(r.headers["location"])
    assert control.stop_active()
    assert [o.status for o in orders(env)] == ["CANCELED"]
    for path in ("/paper", "/orders", "/auto"):
        text = web.get(path)
        assert "비상 정지 중" in text and "lab app resume" in text, path
        assert 'action="/paper/stop"' not in text
    assert "비상 정지" in web.order()                  # a new buy is refused with the reason
    assert len(orders(env)) == 1


def test_stop_works_without_an_engine(env):
    web = Web(None, env.client, "매매 엔진이 다른 곳에서 실행 중입니다")
    r = web.post("/paper/stop")
    assert r.status_code == 303 and control.stop_active()
    text = web.get(r.headers["location"])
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
    for path in ("/paper", f"/orders?symbol={STOCK}", "/auto"):
        text = web.get(path)
        assert note in text, path
        for action in ("/orders/review", "/orders/confirm", "/orders/cancel",
                       "/paper/answer"):
            assert f'action="{action}"' not in text, (path, action)
        assert 'action="/auto"' not in text
    assert note in web.review().text and 'name="token"' not in web.review().text
    assert note in web.get(web.confirm(token))
    for path, fields in (("/orders/cancel", {"order_id": pending.id}),
                         ("/paper/answer", {"symbol": STOCK})):
        r = web.post(path, fields)
        assert note in web.get(r.headers["location"])
    assert note in web.post("/auto", {"stop": "5", "take": "10"}).text
    assert env.led.path.read_bytes() == before
    assert not (data_root() / "app" / "settings.json").exists()
    assert REAL_TOTAL in web.get("/")


# --- the auto page ------------------------------------------------------------------------

def test_ratios_are_stored_and_apply_to_new_buys(env, web):
    text = web.get("/auto")
    assert re.search(r'name="stop"[^>]*value="3"', text)
    assert re.search(r'name="take"[^>]*value="6"', text)
    assert REFRESH not in text
    r = web.post("/auto", {"stop": "2.5", "take": "10"})
    assert r.status_code == 303 and r.headers["location"] == "/auto?saved=1"
    path = data_root() / "app" / "settings.json"
    assert json.loads(path.read_text()) == {"stop": "0.025", "take": "0.1"}
    assert path.stat().st_mode & 0o777 == 0o600
    assert env.engine.exit_rates() == (Decimal("0.025"), Decimal("0.1"))
    assert env.new_engine(acquire=False).exit_rates() == env.engine.exit_rates()
    saved = web.get("/auto?saved=1")
    assert "저장했습니다" in saved and 'value="2.5"' in saved and 'value="10"' in saved
    web.order()
    p = env.state.active_protection(STOCK)
    assert p.first.trigger_price == 11010 and p.second.trigger_price == 9760


@pytest.mark.parametrize("stop,take", [
    ("0.9", "6"), ("10.1", "6"), ("3", "1.9"), ("3", "31"), ("-3", "6"), ("nan", "6"),
    ("3", "Infinity"), ("abc", "6"), ("", "6"), ("1e0", "6")])
def test_ratios_out_of_range_are_refused(env, web, stop, take):
    r = web.post("/auto", {"stop": stop, "take": take})
    assert r.status_code == 400
    assert ("1~10%" in r.text or "2~30%" in r.text) and PAPER_BADGE in r.text
    assert env.engine.exit_rates() == (Decimal("0.03"), Decimal("0.06"))
    assert not (data_root() / "app" / "settings.json").exists()


def test_a_broken_settings_file_is_reported_and_blocks_buys(env, web):
    (data_root() / "app").mkdir(parents=True, exist_ok=True)
    (data_root() / "app" / "settings.json").write_text('{"stop": "0.5"}')
    assert "settings.json" in web.get("/auto")
    assert "settings.json" in web.order()
    assert not orders(env)


def test_auto_page_lists_limits_protections_events_and_incidents(env, web):
    web.order()
    env.led.append({"type": "incident", "kind": "monitoring_gap",
                    "detail": "[k 1] 005930 정규장 3분을 평가하지 못했습니다"})
    text = web.get("/auto")
    limits = section(text, "limits")
    for part in ("100,000원", "50,000원", "2종목", "3,000원", "limits.json"):
        assert part in limits
    assert "<input" not in limits
    protections = section(text, "protections")
    assert "삼성전자" in protections and "10,610원" in protections and "9,660원" in protections
    events = section(text, "events")
    assert "매수 주문" in events and "체결" in events and "보호 매도 등록" in events
    incidents = section(text, "incidents")
    assert "감시 공백" in incidents and "3분" in incidents and "[k 1]" not in incidents


def test_only_the_latest_100_events_are_listed(env, web):
    for i in range(120):
        env.led.append({"type": "incident", "kind": "engine_error", "detail": f"번호{i:03d}"})
    events = section(web.get("/auto"), "events")
    assert events.count("<li") == 100
    assert "번호119" in events and "번호019" not in events
    assert events.index("번호119") < events.index("번호118")


def test_invalid_limits_file_is_shown_not_the_defaults(env, web):
    (data_root() / "app").mkdir(parents=True, exist_ok=True)
    (data_root() / "app" / "limits.json").write_text("{bad")
    for path in ("/auto", "/paper"):
        limits = section(web.get(path), "limits")
        assert "limits.json" in limits and "50,000원" not in limits, path


# --- escaping and links -------------------------------------------------------------------

def test_names_are_escaped_everywhere(env, web):
    env.client.price[EVIL_SYMBOL] = 10000
    env.client.limits[EVIL_SYMBOL] = (7000, 13000)
    env.client.bars[EVIL_SYMBOL] = {}
    r = web.review(symbol=EVIL_SYMBOL, order_type="LIMIT", price="9900")
    texts = [r.text, web.get(f"/orders?symbol={EVIL_SYMBOL}")]
    env.led.create_order("evil", OrderRequest(symbol=EVIL_SYMBOL, side="BUY",
                                             order_type="LIMIT", quantity=1, price=9900))
    env.led.append({"type": "incident", "kind": "engine_error", "detail": EVIL})
    texts += [web.get("/paper"), web.get("/orders"), web.get("/auto"),
              web.get(f'/orders?symbol=%22%3E{EVIL}')]
    for text in texts:
        assert no_foreign_script(text) and "<script>alert(1)" not in text
    assert "&lt;script&gt;" in texts[0] and "&lt;script&gt;" in texts[2]


def test_stock_detail_links_to_a_paper_buy(env, web):
    assert f'href="/orders?symbol={STOCK}">모의 매수</a>' in web.get(f"/stocks/{STOCK}")
    assert "모의 매수" not in web.get(f"/stocks/{DELISTED}")


def test_radio_buttons_do_not_take_the_text_field_style(web):
    css = web.get("/static/app.css")
    assert 'input[type="radio"]' in css and "--up: #f04452" in css


def test_a_paper_page_without_login_goes_to_login(env):
    app = create_app(AccountCache(Real()), engine=env.engine)
    client = TestClient(app, base_url=LOCAL, follow_redirects=False)
    for path in PAPER_PAGES:
        r = client.get(path)
        assert r.status_code == 303 and r.headers["location"] == "/login"
    assert client.post("/orders/confirm", content="token=x",
                       headers=FORM).status_code == 303


# ------------------------------------------------------------------ layout
def test_accounts_tabs_say_which_is_view_only(web):
    real, paper = web.get("/"), web.get("/paper")
    assert '<a href="/paper">내 모의</a>' in real
    assert '<a href="/" class="on" aria-current="page">실계좌 · 보기 전용</a>' in real
    assert '<a href="/paper" class="on" aria-current="page">내 모의</a>' in paper
    assert '<a href="/">실계좌 · 보기 전용</a>' in paper


def test_menu_has_groups_and_no_unbuilt_items(web):
    menu = re.search(r"<nav>(.*?)</nav>", web.get("/paper"), re.S).group(1)
    for label in ("현황", "종목", "자동"):
        assert f'<span class="group g-{ {"현황": "now", "종목": "stocks", "자동": "auto"}[label] }">{label}</span>' in menu
    assert "자동매수" not in menu and "골든크로스" not in menu


def stat(text, title):
    """The card titled `title` in the summary."""
    found = re.search(rf'<span class="label">{title}</span>(.*?)</div>',
                      section(text, "summary"), re.S)
    assert found, title
    return found.group(1)


def test_paper_cards_show_value_cost_profit_cash(env, web):
    web.order()
    env.client.price[STOCK] = 10200
    text = web.get("/paper")
    cost = env.state.positions[STOCK].cost
    assert "100,376원" in stat(text, "총 평가금액")
    assert f"{int(cost):,}원" in stat(text, "총 매입금액")
    assert "%" in stat(text, "평가손익")
    assert f"{int(env.state.cash):,}원" in stat(text, "예수금")


def test_paper_holdings_table_has_sell_link(env, web):
    web.order()
    holdings = section(web.get("/paper"), "holdings")
    assert "<table" in holdings
    for title in ("보유", "매도 가능", "평균 단가", "현재가", "평가금액", "평가손익"):
        assert f">{title}</th>" in holdings
    assert f'href="/orders?symbol={STOCK}&amp;side=SELL">매도</a>' in holdings
    assert "보호 중" in holdings
    assert 'data-label="매도 가능">2주' in holdings


def test_paper_cards_unknown_price_is_not_zero(env, web):
    web.order()
    env.client.broken.add("prices")
    text = web.get("/paper")
    assert "확인 불가" in stat(text, "총 평가금액") and "확인 불가" in stat(text, "평가손익")
    assert "원" in stat(text, "총 매입금액") and "원" in stat(text, "예수금")


def test_sell_side_is_preselected(web):
    chosen = web.get(f"/orders?symbol={STOCK}&side=SELL")
    assert 'name="side" value="SELL" checked' in chosen
    assert 'name="side" value="BUY" checked' not in chosen
    assert 'name="side" value="BUY" checked' in web.get(f"/orders?symbol={STOCK}&side=x")


def test_a_refused_sell_review_keeps_the_sell_side(web):
    r = web.review(side="SELL", quantity="x")
    assert r.status_code == 400
    assert 'name="side" value="SELL" checked' in r.text
    assert 'name="side" value="BUY" checked' not in r.text


# ------------------------------------------------------------------ portfolio review
def test_portfolio_section_shows_sector_weights_and_cash(env, web):
    from autotrade.app import portfolio
    portfolio.save_sectors({STOCK: "반도체"})
    web.order()
    text = section(web.get("/paper"), "portfolio")
    assert "반도체" in text and "100.0%" in text
    assert "현금 비중" in text
    assert "종목 쏠림" in text and "업종 쏠림" in text      # one stock = all of the holdings


def test_portfolio_pie_is_a_css_gradient_with_a_legend(env, web):
    from autotrade.app import portfolio
    portfolio.save_sectors({STOCK: "반도체"})
    web.order()
    text = section(web.get("/paper"), "portfolio")
    assert 'class="pie"' in text and "conic-gradient(#3182f6 0.0deg 360.0deg)" in text
    assert 'class="pie-legend"' in text and "<script" not in text and "<img" not in text


def test_portfolio_unclassified_symbol_is_etc_and_never_a_sector_warning(env, web):
    web.order()
    text = section(web.get("/paper"), "portfolio")
    assert "기타" in text and "업종 쏠림" not in text


def test_portfolio_without_holdings_says_so(web):
    text = section(web.get("/paper"), "portfolio")
    assert "보유 종목이 없습니다" in text


def test_portfolio_unknown_price_is_unknown_not_zero(env, web):
    web.order()
    env.client.broken.add("prices")
    text = section(web.get("/paper"), "portfolio")
    assert "확인 불가" in text and "%" not in text
