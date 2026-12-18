"""JSON for the React app's stock screens: search/ranks, detail, watchlist, basket, signals.
View only, except the two lists (form body + the session's csrf, like the old pages)."""
from __future__ import annotations

from urllib.parse import urlencode

import pytest

from autotrade.app import basket, watchlist

from tests.test_app_watchlist import FORM, FakeToss, fresh, logged_in, seed  # noqa: F401


def csrf(web):
    return web.get("/api/session").json()["csrf"]


def change(web, path, symbol, action, token=None):
    return web.post(path, content=urlencode(
        {"csrf": token or csrf(web), "symbol": symbol, "action": action}), headers=FORM)


@pytest.mark.parametrize("path", ["/api/stocks", "/api/stocks/000001", "/api/watchlist",
                                  "/api/basket", "/api/signals"])
def test_every_stock_api_needs_a_login(path):
    web = logged_in(FakeToss())
    web.cookies.clear()
    r = web.get(path)
    assert r.status_code == 401 and r.json() == {"ok": False}


def test_search_lists_matches_and_the_indices():
    seed()
    web = logged_in(FakeToss())
    body = web.get("/api/stocks", params={"q": "종목1"}).json()
    assert body["ok"] is True and body["q"] == "종목1"
    assert [r["symbol"] for r in body["results"]] == ["000001"]
    assert web.get("/api/stocks", params={"q": "없는종목"}).json()["results"] == []
    assert web.get("/api/stocks", params={"rank": "nonsense"}).json()["rank"] == "cap"


def test_watchlist_add_show_and_remove():
    seed()
    web = logged_in(FakeToss())
    assert change(web, "/api/watchlist", "000001", "add").json() == {"ok": True}
    got = web.get("/api/watchlist").json()
    assert got["rows"] == [{"symbol": "000001", "name": "종목1", "price": 2500}]
    assert watchlist.load() == ["000001"] and basket.load() in (None, [])
    assert change(web, "/api/watchlist", "000001", "remove").json() == {"ok": True}
    assert web.get("/api/watchlist").json()["rows"] == []


def test_basket_add_and_show():
    seed()
    web = logged_in(FakeToss())
    assert change(web, "/api/basket", "000002", "add").json() == {"ok": True}
    rows = web.get("/api/basket").json()["rows"]
    assert [r["symbol"] for r in rows] == ["000002"] and rows[0]["name"] == "종목2"
    assert watchlist.load() in (None, [])


def test_changes_are_refused_without_the_token_and_for_bad_input():
    seed()
    web = logged_in(FakeToss())
    assert change(web, "/api/watchlist", "000001", "add", token="wrong").status_code == 403
    r = change(web, "/api/watchlist", "999999", "add")
    assert r.status_code == 400 and r.json()["ok"] is False and r.json()["error"]
    r = change(web, "/api/basket", "000001", "explode")
    assert r.status_code == 400 and r.json()["ok"] is False
    assert watchlist.load() in (None, []) and basket.load() in (None, [])


def test_stock_detail_and_unknown_symbol():
    seed()
    web = logged_in(FakeToss())
    change(web, "/api/watchlist", "000001", "add")
    d = web.get("/api/stocks/000001").json()
    assert d["ok"] and d["stock"]["name"] == "종목1" and d["price"] == 2500
    assert d["in_watchlist"] is True and d["in_basket"] is False
    assert d["toss_failed"] is True and d["signal"] is None
    r = web.get("/api/stocks/999999")
    assert r.status_code == 404 and r.json()["ok"] is False


def test_signal_board_lists_picked_stocks_even_when_toss_has_no_bars():
    seed()
    web = logged_in(FakeToss())
    change(web, "/api/basket", "000001", "add")
    board = web.get("/api/signals").json()
    assert [(r["symbol"], r["source"], r["failed"]) for r in board["rows"]] == [
        ("000001", "바구니", True)]
    assert board["counts"] == {"강세": 0, "중립": 0, "약세": 0} and board["warning"]
