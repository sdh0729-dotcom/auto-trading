"""The auto-buy section of the 자동 page: off by default, shown with the past test, switched
off by the emergency stop, and nothing changes without the engine."""
from __future__ import annotations

import re

import pytest

from autotrade.app.paper import auto_buy, control
from autotrade.data.store import data_root

from tests.test_app_paper_pages import (Web, env, fresh_cache, meta, section)  # noqa: F401
from tests.test_paper_engine import ETF, STOCK


@pytest.fixture
def web(env):
    w = Web(env.engine, env.client)
    w.app.state.buyer = auto_buy.AutoBuyer(env.engine, closes=lambda s: None,
                                           basket=lambda: [STOCK])
    return w


def fields(**extra):
    return {"action": "save", "amount": "50000", **extra}


def saved(web):
    return web.app.state.buyer.settings()[0]


def on(web, name):
    text = section(web.get("/auto"), "autobuy")
    found = re.search(rf'<input[^>]*name="{name}"[^>]*>', text)
    assert found, name
    return "checked" in found.group(0)


def test_everything_is_off_and_the_past_test_is_shown(env, web):
    text = section(web.get("/auto"), "autobuy")
    for words in ("처음에는 모두 꺼져 있습니다", "예약 매수", "골든크로스", "검증 안 됨",
                  "-40.4%", "-31.7%", "+14.4%", "그날 하루만", "삼성전자"):
        assert words in text
    for name in ("master", "reserve", "golden"):
        assert not on(web, name)
    assert "자동 매수 기록이 없습니다" in section(web.get("/auto"), "buylog")
    assert not (data_root() / "app" / "auto-buy.json").exists()


def test_switching_on_is_saved_and_shown(env, web):
    r = web.post("/auto/buy", fields(master="on", golden="on", amount="30,000"))
    assert r.status_code == 303 and r.headers["location"] == "/auto?saved=buy"
    assert saved(web).golden and saved(web).amount == 30_000
    assert on(web, "master") and on(web, "golden") and not on(web, "reserve")
    assert "자동 매수 켜짐" in web.get("/paper")
    web.post("/auto/buy", fields())
    assert not saved(web).master
    assert "자동 매수 켜짐" not in web.get("/paper")


def test_reserving_and_cancelling(env, web):
    r = web.post("/auto/buy", {"action": "reserve", "symbol": STOCK, "quantity": "2"})
    assert r.status_code == 303
    [entry] = saved(web).reservations
    text = section(web.get("/auto"), "autobuy")
    assert entry["day"] in text and "2주" in text
    assert "꺼져 있어" in text                         # reserved, but nothing will buy
    web.post("/auto/buy", {"action": "cancel", "id": entry["id"]})
    assert saved(web).reservations == ()


@pytest.mark.parametrize("body", [fields(amount="999"), fields(amount="abc"),
                                  fields(amount="1.5"),
                                  {"action": "reserve", "symbol": ETF, "quantity": "1"},
                                  {"action": "reserve", "symbol": STOCK, "quantity": "0"},
                                  {"action": "reserve", "symbol": STOCK, "quantity": "x"},
                                  {"action": "nothing"}])
def test_bad_input_is_refused(env, web, body):
    r = web.post("/auto/buy", body)
    assert r.status_code == 400 and saved(web) == auto_buy.Settings()


def test_without_the_engine_nothing_changes(env, web):
    web.app.state.buyer = None
    r = web.post("/auto/buy", fields(master="on"))
    assert r.status_code == 409
    assert not (data_root() / "app" / "auto-buy.json").exists()
    assert "매매 엔진이 없어" in section(web.get("/auto"), "autobuy")


def test_a_forged_form_changes_nothing(env, web):
    r = web.post("/auto/buy", fields(master="on"), csrf=False)
    assert r.status_code == 403 and saved(web) == auto_buy.Settings()


@pytest.mark.parametrize("runner", [True, False])
def test_the_emergency_stop_switches_it_off_and_it_stays_off(env, web, runner):
    web.post("/auto/buy", fields(master="on", golden="on"))
    buyer = web.app.state.buyer
    if not runner:
        web.app.state.buyer = None
    web.post("/paper/stop")
    assert not buyer.settings()[0].master
    web.app.state.buyer = buyer
    r = web.post("/auto/buy", fields(master="on", golden="on"))
    assert r.status_code == 409 and "비상 정지" in r.text and not saved(web).master
    control.release_stop()
    assert not saved(web).master


def test_a_broken_file_is_said_and_can_be_replaced(env, web):
    path = data_root() / "app" / "auto-buy.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{", encoding="utf-8")
    assert auto_buy.UNREADABLE in web.get("/auto")
    web.post("/auto/buy", fields(master="on"))
    assert auto_buy.UNREADABLE not in web.get("/auto") and saved(web).master


def test_records_are_listed_with_the_stock_name(env, web):
    web.app.state.buyer._record(STOCK, "golden", "2주 시장가 매수")
    text = section(web.get("/auto"), "buylog")
    assert "삼성전자" in text and "골든크로스" in text and "2주 시장가 매수" in text
    assert "2주 시장가 매수" not in section(web.get("/auto"), "autolog")
