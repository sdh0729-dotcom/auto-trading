"""Auto-buy on the paper account: off by default, valid for one day, one order per rule,
stock and day, only through the engine's own buy."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from autotrade.app.paper import auto_buy, control
from autotrade.app.paper.engine import Result
from autotrade.app.paper.ledger import client_order_id_for

from tests.test_paper_engine import DAY, DAY2, ETF, STOCK, Env, t

BEFORE = date(2026, 12, 1)           # the session before DAY
GOLDEN = [100] * 25 + [130]          # the 5-day line goes over the 20-day one on the last day
FLAT = [100] * 26


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path)
    e.at(9, 5)
    yield e
    e.engine.release()


def closes(values, last=BEFORE):
    days = pd.bdate_range(end=pd.Timestamp(last), periods=len(values))
    return pd.Series([float(v) for v in values], index=days)


class World:
    def __init__(self, env):
        self.basket = [STOCK]
        self.bars = {STOCK: closes(GOLDEN), ETF: closes(FLAT)}
        self.env = env

    def buyer(self):
        e = self.env
        return auto_buy.AutoBuyer(e.engine, path=e.tmp / "auto-buy.json",
                                  log_path=e.tmp / "auto-log.jsonl",
                                  orders_path=e.tmp / "auto-orders.txt",
                                  closes=lambda s: self.bars.get(s),
                                  basket=lambda: list(self.basket))


@pytest.fixture
def world(env):
    return World(env)


def buys(env):
    return [o for o in env.led.state().orders.values() if o.side == "BUY"]


def switch_on(env, buyer, **switches):
    """Switched on the evening before DAY, so DAY is the first session it acts on."""
    now = env.clock()
    env.at(18, 0, day=BEFORE)
    buyer.apply(auto_buy.Settings(master=True, **switches))
    env.clock.now = now


# --- settings -------------------------------------------------------------------

def test_without_a_file_everything_is_off(tmp_path):
    got, error = auto_buy.load(tmp_path / "x.json")
    assert error is None and got == auto_buy.Settings()
    assert not (got.master or got.reserve or got.golden or got.reservations)


@pytest.mark.parametrize("text", ["{", "[]", '{"master": true}'])
def test_a_broken_file_turns_everything_off(tmp_path, text):
    (tmp_path / "x.json").write_text(text)
    got, error = auto_buy.load(tmp_path / "x.json")
    assert got == auto_buy.Settings() and error


def test_nothing_is_bought_by_default(env, world):
    b = world.buyer()
    b.step()
    assert buys(env) == []


@pytest.mark.parametrize("amount", [999, 10_000_001])
def test_the_amount_has_a_range(env, world, amount):
    with pytest.raises(ValueError):
        world.buyer().apply(auto_buy.Settings(amount=amount))


# --- reservations ---------------------------------------------------------------

def test_a_reservation_buys_once_on_the_next_session(env, world):
    b = world.buyer()
    switch_on(env, b, reserve=True)
    env.at(18, 0, day=BEFORE)
    assert b.reserve(STOCK, 2) is None
    assert b.settings()[0].reservations[0]["day"] == DAY.isoformat()
    env.at(9, 5)
    b.step()
    b.step()
    world.buyer().step()                              # a restart
    [order] = buys(env)
    assert order.quantity == 2
    assert order.client_order_id in auto_buy.auto_orders(env.tmp / "auto-orders.txt")
    assert b.settings()[0].reservations == ()
    assert env.led.state().active_protection(STOCK) is not None


def test_made_before_the_open_it_is_for_today(env, world):
    env.at(8, 0)
    b = world.buyer()
    b.reserve(STOCK, 1)
    assert b.settings()[0].reservations[0]["day"] == DAY.isoformat()
    env.at(10, 0)
    b.reserve(STOCK, 1)
    assert b.settings()[0].reservations[1]["day"] == DAY2.isoformat()


def test_a_missed_day_expires(env, world):
    b = world.buyer()
    switch_on(env, b, reserve=True)
    env.at(18, 0, day=BEFORE)
    b.reserve(STOCK, 1)
    env.at(9, 5, day=DAY2)
    env.engine.step()
    b.step()
    assert buys(env) == [] and b.settings()[0].reservations == ()
    assert "만료" in b.records(5)[0]["text"]


def test_reservations_outside_the_basket_or_without_a_quantity_are_refused(env, world):
    b = world.buyer()
    assert b.reserve(ETF, 1) and b.reserve(STOCK, 0)
    assert b.settings()[0].reservations == ()


def test_a_cancelled_reservation_is_gone(env, world):
    env.at(8, 0)
    b = world.buyer()
    b.reserve(STOCK, 1)
    b.cancel(b.settings()[0].reservations[0]["id"])
    assert b.settings()[0].reservations == ()


def test_a_rule_that_is_off_buys_nothing(env, world):
    b = world.buyer()
    switch_on(env, b)                                  # master only
    env.at(8, 0)
    b.reserve(STOCK, 1)
    env.at(9, 5)
    b.step()
    assert buys(env) == []


# --- golden cross ----------------------------------------------------------------

def test_a_golden_cross_buys_the_amount_once(env, world):
    b = world.buyer()
    switch_on(env, b, golden=True, amount=35_000)
    b.step()
    b.step()
    [order] = buys(env)
    assert order.quantity == 3                         # 35,000 // (10,000 + one tick)


def test_switching_on_during_the_session_does_not_buy_yesterdays_signal(env, world):
    b = world.buyer()
    b.apply(auto_buy.Settings(master=True, golden=True))
    b.step()
    assert buys(env) == []


def test_no_signal_stale_bars_or_already_held_buys_nothing(env, world):
    b = world.buyer()
    switch_on(env, b, golden=True)
    world.bars[STOCK] = closes(FLAT)
    b.step()
    world.bars[STOCK] = closes(GOLDEN, date(2026, 11, 30))
    b.step()
    b.step()
    assert buys(env) == []
    assert len([r for r in b.records(9) if "일봉" in r["text"]]) == 1
    env.buy(1)
    world.bars[STOCK] = closes(GOLDEN)
    b.step()
    assert len(buys(env)) == 1


def test_a_stock_added_during_the_day_waits_for_tomorrow(env, world):
    b = world.buyer()
    world.basket = []
    switch_on(env, b, golden=True)
    b.step()
    world.basket = [STOCK]
    b.step()
    assert buys(env) == []


def test_outside_the_session_nothing_is_sent(env, world):
    b = world.buyer()
    switch_on(env, b, golden=True)
    env.at(15, 25)
    b.step()
    assert buys(env) == [] and b.records(5) == []


def test_a_refusal_is_recorded_and_retried_after_a_while(env, world, monkeypatch):
    b = world.buyer()
    switch_on(env, b, golden=True)
    calls = []
    monkeypatch.setattr(env.engine, "request_buy",
                        lambda *a, **k: calls.append(a) or Result(False, "한도 초과"))
    b.step()
    env.at(9, 9, 59)
    b.step()
    assert len(calls) == 1 and "한도 초과" in b.records(1)[0]["text"]
    env.at(9, 10, 1)
    b.step()
    assert len(calls) == 2


def test_the_order_is_written_down_before_it_is_sent(env, world, monkeypatch):
    b = world.buyer()
    switch_on(env, b, golden=True)
    seen = []

    def spy(symbol, qty, order_type, price, token, **kw):
        seen.append(client_order_id_for(token) in auto_buy.auto_orders(env.tmp / "auto-orders.txt"))
        return Result(False, "x")

    monkeypatch.setattr(env.engine, "request_buy", spy)
    b.step()
    assert seen == [True]


def test_the_emergency_stop_switches_auto_buying_off_for_good(env, world):
    b = world.buyer()
    switch_on(env, b, golden=True)
    control.engage_stop("test", now=t(9, 4))
    b.step()
    assert not b.settings()[0].master and buys(env) == []
    control.release_stop()
    b.step()
    assert buys(env) == []


def test_only_the_paper_broker(env, world):
    env.engine.broker = object()
    with pytest.raises(TypeError):
        world.buyer()


def test_an_error_is_one_incident_and_a_price_hiccup_none(env, world):
    b = world.buyer()
    switch_on(env, b, golden=True)
    env.client.broken.add("prices")
    b.step()
    assert env.led.state().incidents == [] and buys(env) == []
    env.client.broken.clear()
    world.bars = None                                  # .get fails
    b.step()
    b.step()
    assert [i.kind for i in env.led.state().incidents] == ["engine_error"]


def test_the_amount_includes_the_commission(env, world):
    b = world.buyer()
    switch_on(env, b, golden=True, amount=30_030)      # exactly 3 x 10,010 before commission
    b.step()
    [order] = buys(env)
    assert order.quantity == 2


def test_each_log_keeps_its_own_records(env, world):
    from autotrade.app.paper import auto
    b = world.buyer()
    seller = auto.AutoSeller(env.engine, path=env.tmp / "auto.json",
                             log_path=env.tmp / "auto-log.jsonl", closes=lambda s: None)
    b._record(STOCK, "golden", "산 기록")
    seller._record(STOCK, "trailing", "판 기록")
    assert [r["text"] for r in b.records(9)] == ["산 기록"]
    assert [r["text"] for r in seller.records(9)] == ["판 기록"]
