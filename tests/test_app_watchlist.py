"""The watchlist (/api/watchlist): its own file (never the auto-buy basket), CSRF, validation,
Toss prices only."""
from __future__ import annotations

import json
import stat
from urllib.parse import urlencode

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from autotrade.app import basket, security, stocks, watchlist
from autotrade.app.account import AccountCache
from autotrade.app.web import create_app
from autotrade.data.store import data_root, save_meta

PASSWORD = "correct horse 비밀번호"
LOCAL = "http://localhost"
FORM = {"content-type": "application/x-www-form-urlencoded", "origin": LOCAL}


class FakeToss:
    def __init__(self, fail=False):
        self.fail, self.asked = fail, []

    def get_prices(self, symbols):
        self.asked.append(list(symbols))
        if self.fail:
            raise RuntimeError("secret detail")
        return [{"symbol": s, "lastPrice": "2500"} for s in symbols]

    def get_warnings(self, symbol):
        return []

    def get_candles(self, symbol, interval, count):
        raise RuntimeError("no candles in this test")


@pytest.fixture(autouse=True)
def fresh():
    stocks.clear_cache()
    yield
    stocks.clear_cache()


def seed(n=2):
    codes = [f"{i:06d}" for i in range(1, n + 1)]
    save_meta("kr", pd.DataFrame({"name": [f"종목{i}" for i in range(1, n + 1)],
                                  "delisted": [False] * n},
                                 index=pd.Index(codes, name="symbol")))
    return codes


def logged_in(client=None):
    security.set_password(PASSWORD)
    web = TestClient(create_app(AccountCache(type("C", (), {"get": lambda s: (None, "x")})()),
                                client), base_url=LOCAL, follow_redirects=False)
    assert web.post("/login", content=urlencode({"password": PASSWORD}),
                    headers=FORM).status_code == 303
    return web


def csrf(web):
    return web.get("/api/session").json()["csrf"]


def change(web, symbol, action, token=None):
    return web.post("/api/watchlist", content=urlencode(
        {"csrf": token or csrf(web), "symbol": symbol, "action": action}), headers=FORM)


def rows(web):
    return web.get("/api/watchlist").json()["rows"]


def test_add_and_remove_use_their_own_file_and_leave_the_basket_alone():
    seed()
    basket.add("000002")
    web = logged_in(FakeToss())
    assert change(web, "000001", "add").json() == {"ok": True}
    assert watchlist.load() == ["000001"] and basket.load() == ["000002"]
    assert json.loads((data_root() / "app" / "watchlist.json").read_text()) == ["000001"]
    assert stat.S_IMODE((data_root() / "app" / "watchlist.json").stat().st_mode) == 0o600
    assert change(web, "000001", "remove").json() == {"ok": True}
    assert watchlist.load() == [] and basket.load() == ["000002"]


def test_adding_twice_keeps_one():
    seed()
    web = logged_in()
    change(web, "000001", "add")
    change(web, "000001", "add")
    assert watchlist.load() == ["000001"]


def test_api_lists_names_and_toss_prices_in_one_call():
    seed()
    toss = FakeToss()
    web = logged_in(toss)
    change(web, "000001", "add")
    change(web, "000002", "add")
    body = web.get("/api/watchlist").json()
    assert body["rows"] == [{"symbol": "000001", "name": "종목1", "price": 2500},
                            {"symbol": "000002", "name": "종목2", "price": 2500}]
    assert toss.asked[-1] == ["000001", "000002"] and body["limit"] == watchlist.MAX_ITEMS


def test_a_toss_failure_is_only_a_null_price_per_row():
    seed()
    web = logged_in(FakeToss(fail=True))
    change(web, "000001", "add")
    r = web.get("/api/watchlist")
    assert r.json()["rows"] == [{"symbol": "000001", "name": "종목1", "price": None}]
    assert "secret detail" not in r.text and r.json()["failed"]


def test_without_toss_no_stored_price_is_used_instead():
    seed()
    web = logged_in(None)
    change(web, "000001", "add")
    assert rows(web)[0]["price"] is None


@pytest.mark.parametrize("symbol, action", [("999999", "add"), ("../x", "add"), ("", "add"),
                                            ("000001", "drop")])
def test_bad_requests_are_refused_and_nothing_is_written(symbol, action):
    seed()
    web = logged_in()
    r = change(web, symbol, action)
    assert r.status_code == 400 and r.json()["ok"] is False
    assert watchlist.load() == []


def test_the_list_has_a_limit():
    codes = seed(watchlist.MAX_ITEMS + 1)
    web = logged_in()
    for code in codes[:-1]:
        assert change(web, code, "add").status_code == 200
    r = change(web, codes[-1], "add")
    assert r.status_code == 400 and f"{watchlist.MAX_ITEMS}개까지" in r.json()["error"]
    assert len(watchlist.load()) == watchlist.MAX_ITEMS


def test_an_unreadable_file_is_never_overwritten():
    seed()
    web = logged_in()
    path = data_root() / "app" / "watchlist.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not json")
    assert change(web, "000001", "add", token="x").status_code == 403
    r = change(web, "000001", "add")
    assert r.status_code == 400 and path.read_text() == "not json"
    assert web.get("/api/watchlist").json()["rows"] is None      # unknown, not empty


def test_post_needs_the_csrf_token_and_a_login():
    seed()
    web = logged_in()
    assert change(web, "000001", "add", token="wrong").status_code == 403
    assert watchlist.load() == []
    anon = TestClient(create_app(AccountCache(type("C", (), {"get": lambda s: (None, "x")})())),
                      base_url=LOCAL, follow_redirects=False)
    for r in (anon.get("/api/watchlist"),
              anon.post("/api/watchlist", content="csrf=x&symbol=000001&action=add",
                        headers=FORM)):
        assert r.status_code == 401 and r.json() == {"ok": False}
    assert watchlist.load() == []


def test_stock_detail_tells_whether_it_is_in_the_watchlist():
    seed()
    web = logged_in(FakeToss())
    assert web.get("/api/stocks/000001").json()["in_watchlist"] is False
    change(web, "000001", "add")
    assert web.get("/api/stocks/000001").json()["in_watchlist"] is True
    change(web, "000001", "remove")
    assert web.get("/api/stocks/000001").json()["in_watchlist"] is False


def test_the_old_form_address_is_gone():
    seed()
    web = logged_in()
    r = web.post("/watchlist", content=urlencode(
        {"csrf": csrf(web), "symbol": "000001", "action": "add"}), headers=FORM)
    assert r.status_code in (404, 405) and watchlist.load() == []


def test_nothing_in_the_engine_or_rules_reads_the_watchlist():
    from pathlib import Path
    app = Path(__file__).parents[1] / "src" / "autotrade"
    users = [p.relative_to(app).as_posix() for p in app.rglob("*.py")
             if "watchlist" in p.read_text("utf-8")]
    # the page, its list module and the page's JSON twin; never the engine or a rule
    assert sorted(users) == ["app/stocks_api.py", "app/watchlist.py", "app/web.py"]
