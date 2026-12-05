"""The auto-sell section of the 자동 page: everything starts off, a setting that would sell at
once is asked about first, and nothing changes without the engine."""
from __future__ import annotations

import re

import pytest

from autotrade.app.paper import auto
from autotrade.data.store import data_root

from tests.test_app_paper_pages import (Web, env, fresh_cache, meta, section)  # noqa: F401
from tests.test_paper_engine import DAY2, STOCK

OFF = "처음에는 모두 꺼져 있습니다"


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


def on(web, name):
    text = section(web.get("/auto"), "autosell")
    found = re.search(rf'<input[^>]*name="{name}"[^>]*>', text)
    assert found, name
    return "checked" in found.group(0)


def test_everything_is_off_and_explained(env, web):
    page = web.get("/auto")
    text = section(page, "autosell")
    for words in (OFF, "Mac과 앱이 켜져 있을 때만", "익절가에 닿기 전까지만", "트레일링 스탑",
                  "데드크로스", "보유 기간", "삼성전자"):
        assert words in text
    for name in ("master", "trailing", "dead_cross", "holding", f"symbol_{STOCK}"):
        assert not on(web, name)
    assert "자동 매도 기록이 없습니다" in section(page, "autolog")
    assert not (data_root() / "app" / "auto.json").exists()


def test_switching_on_is_saved_and_shown(env, web):
    r = web.post("/auto/sell", sell_fields(master="on", trailing="on", trail_percent="3.5",
                                           **{f"symbol_{STOCK}": "on"}))
    assert r.status_code == 303 and r.headers["location"] == "/auto?saved=sell"
    assert saved(web).trailing and list(saved(web).symbols) == [STOCK]
    for name in ("master", "trailing", f"symbol_{STOCK}"):
        assert on(web, name)
    assert not on(web, "holding")
    assert "자동 매도 켜짐" in web.get("/paper")
    web.post("/auto/sell", sell_fields())
    assert saved(web) == auto.Settings()
    assert "자동 매도 켜짐" not in web.get("/paper")


def test_what_would_sell_at_once_is_asked_first(env, web):
    env.at(9, 5, day=DAY2)
    env.engine.step()
    fields = sell_fields(master="on", holding="on", hold_days="1",
                         **{f"symbol_{STOCK}": "on"})
    r = web.post("/auto/sell", fields)
    assert r.status_code == 200 and "바로 팔립니다" in r.text and "삼성전자" in r.text
    assert saved(web) == auto.Settings()
    agreed = re.search(r'name="agreed" value="([^"]+)"', r.text).group(1)
    assert agreed == f"{STOCK}:holding"
    r = web.post("/auto/sell", {**fields, "agreed": agreed})
    assert r.status_code == 303 and saved(web).holding


@pytest.mark.parametrize("fields", [{"trail_percent": "1"}, {"trail_percent": "16"},
                                    {"trail_percent": "abc"}, {"hold_days": "0"},
                                    {"hold_days": "61"}, {"hold_days": "2.5"}])
def test_values_out_of_range_are_refused(env, web, fields):
    r = web.post("/auto/sell", sell_fields(master="on", **fields))
    assert r.status_code == 400 and saved(web) == auto.Settings()


def test_without_the_engine_nothing_changes(env, web):
    web.app.state.auto = None
    r = web.post("/auto/sell", sell_fields(master="on"))
    assert r.status_code == 409
    assert not (data_root() / "app" / "auto.json").exists()
    assert "매매 엔진이 없어" in section(web.get("/auto"), "autosell")


def test_a_forged_form_changes_nothing(env, web):
    r = web.post("/auto/sell", sell_fields(master="on"), csrf=False)
    assert r.status_code == 403 and saved(web) == auto.Settings()


def test_a_broken_file_is_said_and_can_be_replaced(env, web):
    path = data_root() / "app" / "auto.json"
    path.write_text("{", encoding="utf-8")
    assert auto.UNREADABLE in web.get("/auto")
    web.post("/auto/sell", sell_fields(master="on"))
    assert auto.UNREADABLE not in web.get("/auto") and saved(web).master


def test_records_are_listed_with_the_stock_name(env, web):
    web.app.state.auto._record(STOCK, "trailing", "2주 시장가 매도")
    text = section(web.get("/auto"), "autolog")
    assert "삼성전자" in text and "트레일링 스탑" in text and "2주 시장가 매도" in text


def test_without_a_runner_no_holding_claims_to_be_on(env, web):
    web.post("/auto/sell", sell_fields(master="on", trailing="on",
                                       **{f"symbol_{STOCK}": "on"}))
    assert "자동 매도 켜짐" in web.get("/paper")
    web.app.state.auto = None
    assert "자동 매도 켜짐" not in web.get("/paper")


def test_the_page_says_that_shares_bought_later_are_sold_too(env, web):
    assert "추가로 산 주식도" in section(web.get("/auto"), "autosell")
