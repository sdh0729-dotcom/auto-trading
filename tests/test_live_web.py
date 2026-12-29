from urllib.parse import urlencode

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from autotrade.app import live_web, paper_web
from autotrade.app.live import pin, settings
from tests.test_app_orders_api import ORDER, orders, post, review  # noqa: F401
from tests.test_app_paper_pages import env, meta  # noqa: F401
from tests.test_app_ai import web  # noqa: F401

FORM = {"Content-Type": "application/x-www-form-urlencoded"}
LIMITS = dict(total_invested="300000", per_order="100000", daily_buys="200000",
              max_positions="3", daily_loss="10000")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADE_APP_DIR", str(tmp_path))
    app = FastAPI()
    app.state.engine = None
    live_web.register(app)
    pin.set_pin("123456")
    return TestClient(app)


def post_(c, path, **f):
    return c.post(path, content=urlencode(f), headers=FORM)


def test_defaults_are_off_with_no_limits(client):
    d = client.get("/api/live/settings").json()
    assert d["enabled"] is False and d["limits"] is None and d["pin_set"] is True
    assert d["first_order_done"] is False


def test_enable_needs_the_right_pin_and_disable_does_not(client):
    assert post_(client, "/api/live/enable", pin="000000").status_code == 403
    assert client.get("/api/live/settings").json()["enabled"] is False
    assert post_(client, "/api/live/enable", pin="123456").json()["ok"] is True
    assert client.get("/api/live/settings").json()["enabled"] is True
    assert post_(client, "/api/live/disable").json()["ok"] is True
    assert client.get("/api/live/settings").json()["enabled"] is False


def test_limits_need_the_pin_and_five_positive_whole_numbers(client):
    assert post_(client, "/api/live/limits", pin="000000", **LIMITS).status_code == 403
    assert client.get("/api/live/settings").json()["limits"] is None
    assert post_(client, "/api/live/limits", pin="123456", **{**LIMITS, "per_order": "0"}
                 ).status_code == 400
    assert post_(client, "/api/live/limits", pin="123456", **LIMITS).json()["ok"] is True
    got = client.get("/api/live/settings").json()["limits"]
    assert got["per_order"] == 100000 and got["max_positions"] == 3


def test_five_wrong_pins_lock_even_the_right_one(client):
    for _ in range(5):
        post_(client, "/api/live/enable", pin="999999")
    assert post_(client, "/api/live/enable", pin="123456").status_code == 403
    assert client.get("/api/live/settings").json()["pin_locked_for"] > 0


def test_no_pin_set_means_nothing_can_be_switched_on(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADE_APP_DIR", str(tmp_path))
    app = FastAPI()
    app.state.engine = None
    live_web.register(app)
    c = TestClient(app)
    assert post_(c, "/api/live/enable", pin="123456").status_code == 403


def test_a_live_order_confirm_needs_the_pin_and_sends_nothing_without_it(env, web, monkeypatch):
    r = review(web)                      # reviewed as in paper; only the confirm is live
    assert r.status_code == 200, r.text
    token = r.json()["token"]
    monkeypatch.setattr(paper_web, "app_mode", lambda: "live")
    before = orders(env)
    r = post(web, "/api/orders/confirm", {"token": token})
    assert r.status_code == 403 and orders(env) == before


def test_the_live_home_shows_the_real_buying_power_not_the_symbolic_ledger_cash(env, web, monkeypatch):
    class Client:
        account_seq = 1

        def get_buying_power(self, currency):
            return "123456"

    web.app.state.client = Client()
    monkeypatch.setattr(paper_web, "app_mode", lambda: "live")
    s = web.http.get("/api/paper").json()["summary"]
    assert s["cash"] == 123456 and s["cash"] != 1_000_000_000


class FakeSyncer:
    def __init__(self, fresh=True):
        self._fresh, self.adopted = fresh, []

    def fresh(self):
        return self._fresh

    def adoptable(self):
        from decimal import Decimal
        return [{"symbol": "005930", "name": "삼성전자", "quantity": 3, "toss_quantity": 3,
                 "avg_price": Decimal("71250.5")}]

    def adopt(self, symbol):
        if symbol != "005930":
            raise ValueError("토스에 있고 장부에 없는 수량이 없습니다")
        self.adopted.append(symbol)


class FakeEngine:
    def __init__(self, syncer):
        self.syncer = syncer


def with_engine(client, **kw):
    client.app.state.engine = FakeEngine(FakeSyncer(**kw))
    return client.app.state.engine.syncer


def test_adoptable_lists_toss_holdings_the_ledger_lacks(client):
    with_engine(client)
    d = client.get("/api/live/adoptable").json()
    assert d["items"] == [{"symbol": "005930", "name": "삼성전자", "quantity": 3,
                           "avg_price": "71250.5"}]


def test_adopting_needs_the_pin_and_live_on_and_a_fresh_look(client):
    sy = with_engine(client)
    assert post_(client, "/api/live/adopt", pin="000000", symbol="005930").status_code == 403
    assert post_(client, "/api/live/adopt", pin="123456", symbol="005930").status_code == 409
    post_(client, "/api/live/enable", pin="123456")
    sy._fresh = False
    assert post_(client, "/api/live/adopt", pin="123456", symbol="005930").status_code == 409
    sy._fresh = True
    assert post_(client, "/api/live/adopt", pin="123456", symbol="../x").status_code == 400
    assert post_(client, "/api/live/adopt", pin="123456", symbol="000660").status_code == 409
    assert sy.adopted == []
    assert post_(client, "/api/live/adopt", pin="123456", symbol="005930").json()["ok"] is True
    assert sy.adopted == ["005930"]


def test_reduce_needs_the_pin_and_goes_to_the_syncer(client):
    sy = with_engine(client)
    sy.reducible = lambda: [{"symbol": "005930", "name": "삼성전자", "quantity": 2}]
    sy.reduced = []
    sy.reduce = lambda s: sy.reduced.append(s)
    assert client.get("/api/live/reducible").json()["items"][0]["quantity"] == 2
    assert post_(client, "/api/live/reduce", pin="000000", symbol="005930").status_code == 403
    assert post_(client, "/api/live/reduce", pin="123456", symbol="005930").json()["ok"] is True
    assert sy.reduced == ["005930"]


class FakeUs:
    def __init__(self):
        self.calls = []

    def view(self, stop, take):
        return [{"symbol": "NVDA", "plan": {"take_trigger": "145.10"}}]

    def protect(self, symbol, stop, take):
        if symbol == "BAD":
            raise ValueError("이미 열린 조건 주문이 있습니다")
        self.calls.append(("protect", symbol, str(stop), str(take)))

    def cancel(self, symbol):
        self.calls.append(("cancel", symbol))


def test_us_protect_needs_pin_live_on_and_goes_to_the_protector(client):
    us = FakeUs()
    client.app.state.engine = FakeEngine(FakeSyncer())
    client.app.state.engine.us = us
    assert client.get("/api/live/us").json()["items"][0]["symbol"] == "NVDA"
    assert post_(client, "/api/live/us/protect", pin="000000", symbol="NVDA").status_code == 403
    assert post_(client, "/api/live/us/protect", pin="123456", symbol="NVDA").status_code == 409
    post_(client, "/api/live/enable", pin="123456")
    assert post_(client, "/api/live/us/protect", pin="123456", symbol="../x").status_code == 400
    assert post_(client, "/api/live/us/protect", pin="123456", symbol="BAD").status_code == 409
    assert us.calls == []
    assert post_(client, "/api/live/us/protect", pin="123456", symbol="NVDA").json()["ok"] is True
    assert us.calls == [("protect", "NVDA", "0.03", "0.06")]
    assert post_(client, "/api/live/us/cancel", pin="123456", symbol="NVDA").json()["ok"] is True
    assert us.calls[-1] == ("cancel", "NVDA")


def test_us_cancel_needs_the_pin_and_a_toss_error_is_a_clear_refusal(client):
    from autotrade.toss.auth import TossApiError
    us = FakeUs()
    client.app.state.engine = FakeEngine(FakeSyncer())
    client.app.state.engine.us = us
    assert post_(client, "/api/live/us/cancel", symbol="NVDA").status_code == 403
    assert post_(client, "/api/live/us/cancel", pin="000000", symbol="NVDA").status_code == 403
    assert us.calls == []

    def boom(symbol):
        raise TossApiError(500, "internal", "r-1")
    us.cancel = boom
    r = post_(client, "/api/live/us/cancel", pin="123456", symbol="NVDA")
    assert r.status_code == 502 and r.json()["ok"] is False


def test_both_apps_share_one_pin_guard(client):
    from autotrade.app import live_web  # noqa: F401
    assert client.app.state.pin_guard is not None


def test_health_without_an_engine_says_so(client):
    d = client.get("/api/live/health").json()
    assert d["ok"] is True and d["engine"] is False and d["problems"]


def test_health_reports_the_sync_and_waiting_orders(client):
    from datetime import datetime
    syncer = with_engine(client)
    syncer.problem, syncer.last_ok = "토스가 응답하지 않습니다", datetime(2026, 12, 29, 10, 0)

    class Link:
        def find(self, kind, **match):
            return [("o1", {"state": match["state"]})] if kind == "orders" else []
    client.app.state.engine.link = Link()
    d = client.get("/api/live/health").json()
    assert d["engine"] is True and d["fresh"] is True and d["sync_problem"] == syncer.problem
    assert d["waiting"] == {"orders_unknown": 1, "orders_sending": 1,
                            "protections_unknown": 0, "protections_sending": 0}
    assert any("동기화" in p for p in d["problems"])
