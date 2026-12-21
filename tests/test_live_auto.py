"""The live app's auto rules: the same rule code on the live broker, behind the PIN, the
live switch, the first-manual-order rule and the live per-order limit."""
from __future__ import annotations

import pytest

from autotrade.app import paper_web
from autotrade.app.live import pin, settings
from autotrade.app.paper import auto, auto_buy
from tests.test_app_auto_buy import fields, saved  # noqa: F401
from tests.test_app_order import Web, env, fresh_cache, meta  # noqa: F401
from tests.test_paper_engine import STOCK
from tests.test_live_engine import engine as live_engine, setup as _setup  # noqa: F401


@pytest.fixture
def web(env, monkeypatch, tmp_path):
    w = Web(env.engine, env.client)
    w.app.state.buyer = auto_buy.AutoBuyer(env.engine, closes=lambda s: None,
                                           basket=lambda: [STOCK])
    w.app.state.auto = auto.AutoSeller(env.engine, closes=lambda s: None)
    monkeypatch.setattr(paper_web, "app_mode", lambda: "live")
    pin.set_pin("123456")
    return w


def test_turning_a_buy_rule_on_needs_the_pin(env, web):
    r = web.post("/api/auto/buy", fields(master="on", golden="on"))
    assert r.status_code == 403 or r.json().get("ok") is False
    assert not saved(web).master
    r = web.post("/api/auto/buy", fields(master="on", golden="on", pin="000000"))
    assert not saved(web).master


def test_turning_everything_off_needs_no_pin(env, web):
    r = web.post("/api/auto/buy", fields())
    assert r.json().get("ok") is True


def test_a_reservation_needs_the_pin(env, web):
    r = web.post("/api/auto/buy", {"action": "reserve", "symbol": STOCK, "quantity": "1"})
    assert r.json().get("ok") is not True


def test_the_amount_may_not_exceed_the_live_per_order_limit(env, web):
    settings.write_limits(dict(total_invested=300000, per_order=40000, daily_buys=100000,
                               max_positions=3, daily_loss=10000))
    r = web.post("/api/auto/buy", fields(master="on", pin="123456", amount="50000"))
    assert r.json().get("ok") is not True and not saved(web).master
    r = web.post("/api/auto/buy", fields(master="on", pin="123456", amount="40000"))
    assert r.json().get("ok") is True and saved(web).master


def test_the_rule_classes_accept_the_live_broker(tmp_path, monkeypatch):
    e, syncer, orders = live_engine(tmp_path, monkeypatch)
    auto.AutoSeller(e, closes=lambda s: None)
    auto_buy.AutoBuyer(e, closes=lambda s: None, basket=lambda: [])


def test_a_rule_sell_waits_while_live_is_off_but_a_person_may_sell(tmp_path, monkeypatch):
    e, syncer, orders = live_engine(tmp_path, monkeypatch)
    e.acquire()
    r = e.request_sell("005930", 1, "MARKET", None, "auto-trailing-x")
    assert not r.ok and "꺼져" in r.message
    r = e.request_sell("005930", 1, "MARKET", None, "manual-1")
    assert "꺼져" not in r.message        # refused later for another reason (nothing held)


def test_an_auto_buy_waits_for_the_first_manual_order(tmp_path, monkeypatch):
    e, syncer, orders = live_engine(tmp_path, monkeypatch)
    e.acquire()
    syncer.sync_once()
    settings.set_enabled(True)
    r = e.request_buy("005930", 1, "MARKET", None, "auto-buy-x")
    assert not r.ok and "자동 매수" in r.message and orders.calls == []
