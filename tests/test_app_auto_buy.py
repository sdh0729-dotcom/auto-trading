"""The auto-buy rules as JSON (/api/auto, /api/auto/buy): off by default, switched off by the
emergency stop and kept off, and nothing changes without the engine."""
from __future__ import annotations

import pytest

from autotrade.app.paper import auto, auto_buy, control
from autotrade.data.store import data_root

from tests.test_app_order import Web, env, fresh_cache, meta  # noqa: F401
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


def view(web):
    return web.get("/api/auto")["autobuy"]


def on(web, name):
    return view(web)["settings"][name]


def buying(web):
    """The paper home's "자동 매수 켜짐" mark."""
    return web.get("/api/paper")["buying"]


def test_everything_is_off(env, web):
    buy = view(web)
    assert buy["ready"] is True and buy["error"] is None
    for name in ("master", "reserve", "golden"):
        assert not on(web, name)
    assert buy["settings"]["amount"] == 50_000
    assert buy["basket"] == [{"symbol": STOCK, "name": "삼성전자"}]
    assert buy["records"] == [] and buy["reservations"] == []
    assert not buying(web)
    assert not (data_root() / "app" / "auto-buy.json").exists()    # a GET writes nothing


def test_switching_on_is_saved_and_shown(env, web):
    r = web.post("/api/auto/buy", fields(master="on", golden="on", amount="30,000"))
    assert r.status_code == 200 and r.json() == {"ok": True, "redirect": "/auto?saved=buy"}
    assert saved(web).golden and saved(web).amount == 30_000
    assert on(web, "master") and on(web, "golden") and not on(web, "reserve")
    assert view(web)["settings"]["amount"] == 30_000
    assert web.get("/api/auto", saved="buy")["buy_saved"] is True
    assert buying(web)
    web.post("/api/auto/buy", fields())
    assert not saved(web).master
    assert not buying(web)


def test_reserving_and_cancelling(env, web):
    r = web.post("/api/auto/buy", {"action": "reserve", "symbol": STOCK, "quantity": "2"})
    assert r.status_code == 200 and r.json()["redirect"] == "/auto?saved=buy"
    [entry] = saved(web).reservations
    [shown] = view(web)["reservations"]
    assert shown["id"] == entry["id"] and shown["day"] == entry["day"]
    assert shown["qty"] == 2 and shown["name"] == "삼성전자"
    assert not buying(web)                          # reserved, but the switches are off
    web.post("/api/auto/buy", {"action": "cancel", "id": entry["id"]})
    assert saved(web).reservations == () and view(web)["reservations"] == []


@pytest.mark.parametrize("body", [fields(amount="999"), fields(amount="abc"),
                                  fields(amount="1.5"),
                                  {"action": "reserve", "symbol": ETF, "quantity": "1"},
                                  {"action": "reserve", "symbol": STOCK, "quantity": "0"},
                                  {"action": "reserve", "symbol": STOCK, "quantity": "x"},
                                  {"action": "nothing"}])
def test_bad_input_is_refused(env, web, body):
    r = web.post("/api/auto/buy", body)
    assert r.status_code == 400
    assert r.json()["ok"] is False and r.json()["buy_error"]
    assert saved(web) == auto_buy.Settings()


def test_without_the_engine_nothing_changes(env, web):
    web.app.state.buyer = None
    r = web.post("/api/auto/buy", fields(master="on"))
    assert r.status_code == 409 and "매매 엔진이 없어" in r.json()["buy_error"]
    assert not (data_root() / "app" / "auto-buy.json").exists()
    assert view(web)["ready"] is False


def test_a_forged_form_changes_nothing(env, web):
    r = web.post("/api/auto/buy", fields(master="on"), csrf=False)
    assert r.status_code == 403 and saved(web) == auto_buy.Settings()


@pytest.mark.parametrize("runner", [True, False])
def test_the_emergency_stop_switches_it_off_and_it_stays_off(env, web, runner):
    web.post("/api/auto/buy", fields(master="on", golden="on"))
    assert saved(web).master
    buyer = web.app.state.buyer
    if not runner:
        web.app.state.buyer = None
    stopped = web.post("/api/paper/stop")
    assert stopped.status_code == 200 and stopped.json()["ok"] is True
    assert not buyer.settings()[0].master
    web.app.state.buyer = buyer
    assert not buying(web)
    r = web.post("/api/auto/buy", fields(master="on", golden="on"))
    assert r.status_code == 409 and "비상 정지" in r.json()["buy_error"]
    assert not saved(web).master
    control.release_stop()
    assert not saved(web).master                    # a release does not switch it back on


def test_a_broken_file_is_said_and_can_be_replaced(env, web):
    path = data_root() / "app" / "auto-buy.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{", encoding="utf-8")
    assert view(web)["error"] == auto_buy.UNREADABLE
    web.post("/api/auto/buy", fields(master="on"))
    assert view(web)["error"] is None and saved(web).master


def test_records_are_listed_with_the_stock_name(env, web):
    web.app.state.buyer._record(STOCK, "golden", "2주 시장가 매수")
    web.app.state.auto = auto.AutoSeller(env.engine, closes=lambda s: None)
    body = web.get("/api/auto")
    [record] = body["autobuy"]["records"]
    assert record["name"] == "삼성전자" and record["label"] == "골든크로스"
    assert record["text"] == "2주 시장가 매수"
    assert body["autosell"]["records"] == []        # one log file: the sell list keeps its own
