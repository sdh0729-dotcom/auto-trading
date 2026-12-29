"""The auto-sell rules as JSON (/api/auto, /api/auto/sell): everything starts off, a setting
that would sell at once is asked about first, and nothing changes without the engine."""
from __future__ import annotations

import pytest

from autotrade.app.paper import auto
from autotrade.data.store import data_root

from tests.test_app_order import Web, env, fresh_cache, meta  # noqa: F401
from tests.test_paper_engine import DAY2, STOCK


@pytest.fixture
def web(env):
    env.buy(2)
    w = Web(env.engine, env.client)
    w.app.state.auto = auto.AutoSeller(env.engine, closes=lambda s: None)
    return w


def sell_fields(**extra):
    return {"trail_percent": "5", "hold_days": "20", **extra}


def saved(web):
    return web.app.state.auto.settings()[0]


def view(web):
    return web.get("/api/auto")["autosell"]


def on(web, name):
    """A switch of the auto-sell form as the screen gets it."""
    sell = view(web)
    if name.startswith("symbol_"):
        [row] = [h for h in sell["holdings"] if h["symbol"] == name.removeprefix("symbol_")]
        return row["on"]
    return sell["settings"][name]


def paper_auto(web):
    """The paper home's "자동 매도 켜짐" mark of the stock."""
    [row] = [h for h in web.get("/api/paper")["holdings"] if h["symbol"] == STOCK]
    return row["auto"]


def test_everything_is_off(env, web):
    sell = view(web)
    assert sell["ready"] is True and sell["error"] is None
    assert sell["holdings"] == [{"symbol": STOCK, "name": "삼성전자", "on": False}]
    for name in ("master", "trailing", "dead_cross", "holding", f"symbol_{STOCK}"):
        assert not on(web, name)
    assert sell["settings"]["trail_percent"] == 5 and sell["settings"]["hold_days"] == 20
    assert sell["records"] == []
    assert not paper_auto(web)
    assert not (data_root() / "app" / "auto.json").exists()      # a GET writes nothing


def test_switching_on_is_saved_and_shown(env, web):
    r = web.post("/api/auto/sell", sell_fields(master="on", trailing="on", trail_percent="3.5",
                                               **{f"symbol_{STOCK}": "on"}))
    assert r.status_code == 200 and r.json() == {"ok": True, "redirect": "/auto?saved=sell"}
    assert saved(web).trailing and list(saved(web).symbols) == [STOCK]
    assert saved(web).trail_percent == 3.5
    for name in ("master", "trailing", f"symbol_{STOCK}"):
        assert on(web, name)
    assert not on(web, "holding")
    assert web.get("/api/auto", saved="sell")["sell_saved"] is True
    assert paper_auto(web)
    web.post("/api/auto/sell", sell_fields())
    assert saved(web) == auto.Settings()
    assert not paper_auto(web)


def test_what_would_sell_at_once_is_asked_first(env, web):
    env.at(9, 5, day=DAY2)
    env.engine.step()
    fields = sell_fields(master="on", holding="on", hold_days="1",
                         **{f"symbol_{STOCK}": "on"})
    r = web.post("/api/auto/sell", {**fields, "pin": "123456"})
    assert r.status_code == 200
    asked = r.json()
    assert asked["view"] == "auto_confirm.html"
    assert asked["rows"] == [{"name": "삼성전자", "label": auto.RULE_LABELS["holding"]}]
    assert asked["agreed"] == f"{STOCK}:holding"
    assert "csrf" not in asked["hidden"] and "agreed" not in asked["hidden"]
    assert "pin" not in asked["hidden"]                             # never sent back to the page
    assert asked["hidden"]["master"] == "on"
    assert saved(web) == auto.Settings()                           # nothing yet
    r = web.post("/api/auto/sell", {**asked["hidden"], "agreed": asked["agreed"]})
    assert r.json()["redirect"] == "/auto?saved=sell" and saved(web).holding


def test_an_agreement_to_something_else_is_asked_again(env, web):
    env.at(9, 5, day=DAY2)
    env.engine.step()
    fields = sell_fields(master="on", holding="on", hold_days="1",
                         **{f"symbol_{STOCK}": "on"})
    r = web.post("/api/auto/sell", {**fields, "agreed": f"{STOCK}:trailing"})
    assert r.json()["view"] == "auto_confirm.html" and saved(web) == auto.Settings()


@pytest.mark.parametrize("fields", [{"trail_percent": "1"}, {"trail_percent": "16"},
                                    {"trail_percent": "abc"}, {"hold_days": "0"},
                                    {"hold_days": "61"}, {"hold_days": "2.5"}])
def test_values_out_of_range_are_refused(env, web, fields):
    r = web.post("/api/auto/sell", sell_fields(master="on", **fields))
    assert r.status_code == 400
    assert r.json()["ok"] is False and r.json()["sell_error"]
    assert saved(web) == auto.Settings()


def test_without_the_engine_nothing_changes(env, web):
    web.app.state.auto = None
    r = web.post("/api/auto/sell", sell_fields(master="on"))
    assert r.status_code == 409 and "매매 엔진이 없어" in r.json()["sell_error"]
    assert not (data_root() / "app" / "auto.json").exists()
    assert view(web)["ready"] is False


def test_a_forged_form_changes_nothing(env, web):
    r = web.post("/api/auto/sell", sell_fields(master="on"), csrf=False)
    assert r.status_code == 403 and saved(web) == auto.Settings()


def test_a_broken_file_is_said_and_can_be_replaced(env, web):
    path = data_root() / "app" / "auto.json"
    path.write_text("{", encoding="utf-8")
    assert view(web)["error"] == auto.UNREADABLE
    web.post("/api/auto/sell", sell_fields(master="on"))
    assert view(web)["error"] is None and saved(web).master


def test_records_are_listed_with_the_stock_name(env, web):
    web.app.state.auto._record(STOCK, "trailing", "2주 시장가 매도")
    [record] = view(web)["records"]
    assert record["name"] == "삼성전자" and record["label"] == "트레일링 스탑"
    assert record["text"] == "2주 시장가 매도"


def test_without_a_runner_no_holding_claims_to_be_on(env, web):
    web.post("/api/auto/sell", sell_fields(master="on", trailing="on",
                                           **{f"symbol_{STOCK}": "on"}))
    assert paper_auto(web)
    web.app.state.auto = None
    assert not paper_auto(web)
