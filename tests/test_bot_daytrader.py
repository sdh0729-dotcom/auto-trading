"""The same-day accounts: stop -2%, flat at 15:15, nothing held overnight, off by default.
The ledger and the paper broker are the real ones; the Toss client and the clock are fakes."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from autotrade.app.paper import control
from autotrade.app.paper.broker import PaperBroker
from autotrade.bot import account, trader
from autotrade.bot import daytrader as dt

from tests.test_bot_trader import BEFORE, DAY, SYMBOLS, World
from tests.test_paper_engine import DAY2

SYM = SYMBOLS[0]


class DayWorld(World):
    def trader(self, name="d1"):
        led = account.ledger(name, clock=self.clock)
        broker = PaperBroker(led, self.costs, self.session, clock=self.clock)
        return dt.DayTrader(broker, led, self.client, self.session, self.clock, name=name,
                            closes=lambda s: None)

    def hold(self, bot, symbol=SYM):
        self.at(9, 20)
        bot._buy(symbol, "test", "", DAY, self.clock(), self.session.for_day(DAY).open,
                 dt.PER_NAME)
        assert bot.ledger.state().held(symbol)


@pytest.fixture
def world():
    return DayWorld()


def held(bot):
    return sorted(bot.ledger.state().positions)


def texts(bot, rule=None):
    return [r["text"] for r in bot.records(200) if rule is None or r["rule"] == rule]


def test_only_day_names_and_paper_broker(world):
    led = account.ledger("ai1", clock=world.clock)
    broker = PaperBroker(led, world.costs, world.session, clock=world.clock)
    with pytest.raises(ValueError):
        dt.DayTrader(broker, led, world.client, world.session, world.clock, name="ai1")
    led = account.ledger("d1", clock=world.clock)
    with pytest.raises(TypeError):
        dt.DayTrader(object(), led, world.client, world.session, world.clock, name="d1")


def test_accounts_are_registered_and_swing_ones_unchanged():
    assert list(account.ACCOUNTS)[:5] == ["ai1", "ai2", "ai3", "ai4", "ai5"]
    assert list(account.ACCOUNTS)[5:] == ["d1", "d2", "d3", "d4", "d5"]


def test_for_engine_routes_day_names_only(world):
    engine = SimpleNamespace(clock=world.clock, session=world.session, client=world.client,
                             broker=SimpleNamespace(costs=world.costs,
                                                    restricted=lambda s: None))
    assert type(trader.AiTrader.for_engine(engine, name="d3")) is dt.DayTrader
    assert type(trader.AiTrader.for_engine(engine, name="ai1")) is trader.AiTrader


def test_off_by_default_nothing_is_asked_or_bought(world):
    bot = world.trader()
    world.at(9, 30)
    bot.step()
    assert held(bot) == [] and world.client.calls == [] and bot.records(9) == []


def test_stop_at_minus_two_percent(world):
    bot = world.trader()
    world.hold(bot)
    world.client.price[SYM] = 9_900
    world.at(9, 30)
    bot.step()
    assert held(bot) == [SYM]                       # -1%: kept
    world.client.price[SYM] = 9_790                 # below -2% of cost incl. commission
    world.at(9, 31)
    bot.step()
    assert held(bot) == [] and any("손절" in x for x in texts(bot, "sell"))


def test_flat_at_1515_not_before(world):
    bot = world.trader()
    world.hold(bot)
    world.at(15, 14)
    bot.step()
    assert held(bot) == [SYM]
    world.at(15, 15)
    bot.step()
    assert held(bot) == [] and any("15:15" in x for x in texts(bot, "sell"))


def test_overnight_holding_is_sold_first_chance_even_when_off(world):
    bot = world.trader()
    world.hold(bot)
    world.at(9, 5, day=DAY2)
    bot.step()
    assert held(bot) == [] and any("밤을 넘긴" in x for x in texts(bot, "sell"))


def test_no_price_no_stop_sale(world):
    bot = world.trader()
    world.hold(bot)
    world.client.price[SYM] = 5_000
    world.client.broken.add("prices")
    world.at(9, 40)
    bot.step()
    assert held(bot) == [SYM]


def test_emergency_stop_still_flattens(world, monkeypatch):
    bot = world.trader()
    world.hold(bot)
    monkeypatch.setattr(control, "stop_active", lambda: True)
    world.at(15, 16)
    bot.step()
    assert held(bot) == []


def test_per_name_is_500k_and_switch_starts_next_session(world):
    assert dt.PER_NAME == 500_000
    bot = world.trader()
    world.at(18, 0, day=BEFORE)
    assert bot.switch(True) is None
    assert account.load("d1")[0].from_day == DAY.isoformat()


def test_day_summary_written_at_1515(world):
    bot = world.trader()
    world.at(18, 0, day=BEFORE)
    bot.switch(True)
    world.at(15, 15)
    bot.step()
    assert account.load("d1")[0].days[DAY.isoformat()].startswith("거래 없음")
    s = account.load("d1")[0]
    assert replace(s).on
