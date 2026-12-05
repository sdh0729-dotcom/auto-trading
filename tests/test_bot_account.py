"""The AI paper account's settings and value history: off unless a good file says on."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from autotrade.app.paper import ledger as ledger_module
from autotrade.app.paper.broker import PaperBroker
from autotrade.app.paper.types import OrderRequest
from autotrade.bot import account

from tests.test_paper_engine import DAY, DAY2, STOCK, Env, t


def test_without_a_file_the_account_is_off():
    got, error = account.load()
    assert error is None and not got.on and got.from_day is None and got.days == {}


@pytest.mark.parametrize("text", ["{", "[]", '{"on": true}', '{"on": "yes"}'])
def test_a_broken_file_is_off(text):
    path = account.settings_path()
    path.parent.mkdir(parents=True)
    path.write_text(text)
    got, error = account.load()
    assert not got.on and error


def test_settings_round_trip_and_switch_off():
    account.save(account.Settings(on=True, from_day="2026-12-07", peak_from="2026-12-07",
                                  days={"2026-12-07": "none"}))
    assert account.load()[0].on and account.load()[0].days == {"2026-12-07": "none"}
    assert account.switch_off() is True
    got = account.load()[0]
    assert not got.on and got.from_day is None and got.days == {"2026-12-07": "none"}
    assert account.switch_off() is False


def test_its_ledger_is_not_the_users_and_starts_with_five_million():
    mine = account.ledger()
    assert mine.path != ledger_module.default_path()
    assert mine.state().cash == 5_000_000
    assert "paper" not in mine.path.parts


def test_value_by_day_from_the_fills_and_stored_closes(tmp_path):
    env = Env(tmp_path)
    broker = PaperBroker(env.led, env.costs, env.session, clock=env.clock)

    def order(side, qty, price, day, token):
        env.at(10, 0, day=day)
        broker.set_price_limits(STOCK, day, lower=7000, upper=13000)
        broker.on_price(STOCK, price, env.clock())
        broker.place(OrderRequest(symbol=STOCK, side=side, order_type="MARKET", quantity=qty),
                     token=token)

    order("BUY", 5, 10_000, DAY, "a")          # 10,010 each + 8 commission
    order("SELL", 2, 11_000, DAY2, "b")         # 10,990 each - 7 commission - tax
    state = env.led.state()
    sold = 2 * 10_990 - sum(float(f[3]) + float(f[4]) for f in state.fill_ids.values()
                            if state.orders[f[0]].side == "SELL")
    closes = pd.Series([10_500.0], index=[pd.Timestamp(DAY)])        # none stored for DAY2: the newer fill price
    got = account.values(state, [date(2026, 12, 1), DAY, DAY2], lambda s: closes)
    start = float(state.start_cash)
    paid = 50_050 + 8
    assert got.tolist() == pytest.approx([start, start - paid + 52_500,
                                          start - paid + sold + 3 * 10_990])
    assert list(got.index) == [pd.Timestamp(d) for d in (date(2026, 12, 1), DAY, DAY2)]


def test_drawdown_is_the_largest_fall_from_a_peak():
    assert account.drawdown(pd.Series([100.0, 120.0, 90.0, 110.0])) == pytest.approx(0.25)
    assert account.drawdown(pd.Series(dtype=float)) == 0.0
