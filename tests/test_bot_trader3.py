"""AI-3: places only the checked plan of the previous session (Claude's buys and sells), under
the same limits again, and sells on its own at -25% and on the 30th session. The ledger and
the paper broker are real; the Toss client, the clock and Claude are fakes."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, datetime

import pytest

from autotrade.app.paper import control
from autotrade.app.paper.broker import PaperBroker
from autotrade.app.paper.ledger import KST
from autotrade.bot import account, paths, plan, trader, trader3

from tests.test_bot_trader import BEFORE, DAY, SYMBOLS, World, sessions_after, t
from tests.test_paper_engine import DAY2

NAME = "ai3"


class W(World):
    def trader(self):
        led = account.ledger(NAME, clock=self.clock)
        broker = PaperBroker(led, self.costs, self.session, clock=self.clock,
                             restricted=lambda s: "상장폐지된 종목입니다."
                             if s in self.restricted else None)
        return trader3.Ai3Trader(broker, led, self.client, self.session, self.clock,
                                 closes=lambda s: None)


@pytest.fixture
def world():
    w = W()
    w.score()
    return w


def plan_file(orders, asof=BEFORE, **changes):
    body = {"asof": asof.isoformat(), "score_version": paths.VERSION,
            "plan_version": paths.PLAN_VERSION, "model": plan.MODEL,
            "candidates": sorted(SYMBOLS), "orders": orders, "holds": [], "rejected": [],
            **changes}
    path = paths.plans_dir() / f"{asof.isoformat()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding="utf-8")


def buy(symbol, amount=500_000, reason=None):
    return {"symbol": symbol, "action": "buy", "amount_won": amount,
            "reason": reason or f"이유{symbol}"}


def sell(symbol, reason=None):
    return {"symbol": symbol, "action": "sell", "reason": reason or f"판다{symbol}"}


def held(bot):
    return sorted(bot.ledger.state().positions)


def texts(bot, rule=None):
    return [r["text"] for r in bot.records(300) if rule is None or r["rule"] == rule]


def on(world, bot):
    world.on(bot)


def test_ai3_is_an_account_with_its_own_trader():
    assert "ai3" in account.ACCOUNTS
    with pytest.raises(ValueError):
        trader3.Ai3Trader(None, None, None, None, None, name="ai1")


def test_off_by_default_nothing_is_asked_or_bought(world):
    plan_file([buy(SYMBOLS[0])])
    bot = world.trader()
    bot.step()
    assert held(bot) == [] and world.client.calls == [] and bot.records(9) == []


def test_switched_off_a_plan_places_nothing(world):
    plan_file([buy(SYMBOLS[0])])
    bot = world.trader()
    on(world, bot)
    bot.switch(False)
    bot.step()
    assert held(bot) == [] and texts(bot, "buy") == []


def test_before_its_first_day_a_plan_places_nothing(world):
    plan_file([buy(SYMBOLS[0])])
    bot = world.trader()
    world.at(9, 2)
    assert bot.switch(True) is None                 # from the next session on
    bot.step()
    assert held(bot) == [] and account.load(NAME)[0].from_day == DAY2.isoformat()


def test_buys_the_plan_in_order_for_its_amounts(world):
    plan_file([buy(SYMBOLS[4], 200_000), buy(SYMBOLS[1], 500_000)])
    bot = world.trader()
    on(world, bot)
    bot.step()
    state = bot.ledger.state()
    assert held(bot) == sorted([SYMBOLS[4], SYMBOLS[1]])
    assert 189_000 < float(state.positions[SYMBOLS[4]].cost) <= 200_000
    assert 489_000 < float(state.positions[SYMBOLS[1]].cost) <= 500_000
    assert "Claude 선택 1번째" in " ".join(texts(bot, "buy"))
    assert f"이유{SYMBOLS[4]}" in " ".join(texts(bot, "buy"))
    assert not state.protections
    assert not account.ledger("ai1").state().positions          # other accounts untouched


def test_an_amount_over_the_limit_in_a_changed_file_is_still_capped(world):
    plan_file([buy(SYMBOLS[0], 5_000_000)])
    bot = world.trader()
    on(world, bot)
    bot.step()
    assert float(bot.ledger.state().positions[SYMBOLS[0]].cost) <= 2_000_000


def test_never_more_than_three_buys_a_day_even_from_a_changed_file(world):
    plan_file([buy(s, 200_000) for s in SYMBOLS[:6]])
    bot = world.trader()
    on(world, bot)
    bot.step()
    bot.step()
    assert len(held(bot)) == 3


def test_a_name_outside_the_candidates_is_not_bought(world):
    world.score(symbols=SYMBOLS[:5])
    plan_file([buy(SYMBOLS[9]), buy(SYMBOLS[1])])
    bot = world.trader()
    on(world, bot)
    bot.step()
    assert held(bot) == [SYMBOLS[1]]


@pytest.mark.parametrize("kwargs", [None, {"asof": date(2026, 11, 30)},
                                    {"score_version": "other"}, {"plan_version": "plan-0"}])
def test_without_a_current_plan_nothing_is_placed(world, kwargs):
    if kwargs is not None:
        asof = kwargs.pop("asof", BEFORE)
        plan_file([buy(SYMBOLS[0])], asof=asof, **kwargs)
    bot = world.trader()
    on(world, bot)
    bot.step()
    assert held(bot) == [] and "Claude 계획" in texts(bot, "wait")[0]
    world.at(10, 1)
    bot.step()
    assert account.load(NAME)[0].days[DAY.isoformat()].startswith("놓침")


def test_an_empty_plan_is_a_day_without_buys_not_a_missed_one(world):
    plan_file([])
    bot = world.trader()
    on(world, bot)
    bot.step()
    world.at(10, 1)
    bot.step()
    assert held(bot) == [] and not texts(bot, "missed")


def bought_three(world):
    plan_file([buy(s) for s in SYMBOLS[:3]])
    bot = world.trader()
    on(world, bot)
    bot.step()
    assert held(bot) == SYMBOLS[:3]
    return bot


def test_claude_sells_from_the_next_plan(world):
    bot = bought_three(world)
    world.score(asof=DAY)
    plan_file([sell(SYMBOLS[0], "악재 공시"), sell(SYMBOLS[9]), buy(SYMBOLS[5])], asof=DAY)
    world.at(9, 2, day=DAY2)
    bot.step()
    assert held(bot) == sorted([SYMBOLS[1], SYMBOLS[2], SYMBOLS[5]])
    sold = " ".join(texts(bot, "sell"))
    assert "Claude 매도" in sold and "악재 공시" in sold


def test_claude_sells_only_in_the_window_and_only_while_on(world):
    bot = bought_three(world)
    plan_file([sell(SYMBOLS[0])], asof=DAY)
    world.at(10, 30, day=DAY2)
    bot.step()
    assert SYMBOLS[0] in held(bot)
    bot.switch(False)
    world.at(9, 5, day=DAY2)
    bot.step()
    assert SYMBOLS[0] in held(bot)


def test_a_full_account_waits_for_its_planned_sale_before_buying(world, monkeypatch):
    monkeypatch.setattr(trader3, "MAX_POSITIONS", 3)
    monkeypatch.setattr(trader, "MAX_POSITIONS", 3)
    bot = bought_three(world)
    world.score(asof=DAY)
    plan_file([sell(SYMBOLS[0]), buy(SYMBOLS[5])], asof=DAY)
    world.client.limits[SYMBOLS[0]] = None                  # the sale's quote fails for now

    def limits(symbol, real=world.client.get_price_limits):
        if world.client.limits[symbol] is None:
            raise RuntimeError("down")
        return real(symbol)
    monkeypatch.setattr(world.client, "get_price_limits", limits)
    world.at(9, 2, day=DAY2)
    bot.step()
    assert held(bot) == SYMBOLS[:3]
    assert DAY2.isoformat() not in account.load(NAME)[0].days      # not given up
    world.client.limits[SYMBOLS[0]] = (7_000, 13_000)
    world.at(9, 3, day=DAY2)
    bot.step()
    assert held(bot) == sorted([SYMBOLS[1], SYMBOLS[2], SYMBOLS[5]])


def test_a_sold_name_is_not_bought_back_the_same_day(world):
    bot = bought_three(world)
    plan_file([sell(SYMBOLS[0]), buy(SYMBOLS[0])], asof=DAY)
    world.at(9, 2, day=DAY2)
    bot.step()
    assert SYMBOLS[0] not in held(bot)


def test_no_automatic_sale_on_the_twentieth_session(world):
    bot = bought_three(world)
    bot.switch(False)
    day = sessions_after(world, DAY, 20)[-1]
    world.open_day(day)
    world.at(10, 30, day=day)
    bot.step()
    assert len(held(bot)) == 3


def test_sold_by_code_on_the_thirtieth_session_even_when_off(world):
    bot = bought_three(world)
    bot.switch(False)
    days = sessions_after(world, DAY, 30)
    for day in days[-2:]:
        world.open_day(day)
    world.at(13, 0, day=days[28])
    bot.step()
    assert len(held(bot)) == 3
    world.at(13, 0, day=days[29])
    bot.step()
    assert held(bot) == [] and all("30거래일" in x for x in texts(bot, "sell"))


def test_a_fall_of_a_quarter_is_sold_by_code_even_after_an_emergency_stop(world):
    bot = bought_three(world)
    control.engage_stop("시험")
    a = SYMBOLS[0]
    world.at(11, 0)
    world.client.price[a] = 7_600                           # -24%: kept
    world.client.flat(a, t(10, 0), t(15, 31), 7_600)
    bot.step()
    assert a in held(bot)
    world.client.price[a] = 7_400                           # -26%: sold
    world.client.flat(a, t(10, 0), t(15, 31), 7_400)
    world.client.limits[a] = (5_000, 13_000)
    world.at(11, 1)
    bot.step()
    assert a not in held(bot) and "25%" in " ".join(texts(bot, "sell"))
    assert not account.load(NAME)[0].on


def test_the_account_drawdown_stop_still_holds_buying(world, monkeypatch):
    plan_file([buy(SYMBOLS[0])])
    bot = world.trader()
    on(world, bot)
    monkeypatch.setattr(trader, "DRAWDOWN", -1.0)          # any value trips it
    bot.step()
    assert held(bot) == [] and account.load(NAME)[0].tripped


# ---------------------------------------------------------------- with a fake Claude

def test_a_fake_claude_answer_goes_through_the_check_to_the_paper_broker(world, monkeypatch):
    """`lab bot plan` with a fake CLI answer, then the next session's trading."""
    account.save(account.Settings(on=True, from_day=DAY.isoformat(),
                                  peak_from=BEFORE.isoformat()), NAME)
    monkeypatch.setattr(plan, "_held", lambda: {})
    answer = {"decisions": [
        {"symbol": SYMBOLS[2], "action": "buy", "amount_won": 300_000, "reason": "좋은 공시"},
        {"symbol": "999999", "action": "buy", "amount_won": 300_000, "reason": "환각"},
        {"symbol": SYMBOLS[3], "action": "buy", "amount_won": 2_100_000, "reason": "과다"},
        {"symbol": SYMBOLS[4], "action": "sell", "reason": "공매도"},
        {"symbol": SYMBOLS[5], "action": "buy", "amount_won": 150_000, "reason": "둘째"}]}

    def fake(prompt, budget):
        assert "999999" not in prompt
        return {"reply": answer, "models": [plan.MODEL], "cost_usd": 0.04}

    out = plan.run(DAY, call=fake, now=datetime(2026, 12, 2, 3, 0, tzinfo=KST),
                   session=world.session)
    assert [o["symbol"] for o in out["orders"]] == [SYMBOLS[2], SYMBOLS[5]]
    assert len(out["rejected"]) == 3
    bot = world.trader()
    world.at(9, 2)
    bot.step()
    state = bot.ledger.state()
    assert held(bot) == sorted([SYMBOLS[2], SYMBOLS[5]])
    assert float(state.positions[SYMBOLS[2]].cost) <= 300_000
    assert float(state.positions[SYMBOLS[5]].cost) <= 150_000
    log = " ".join(texts(bot))
    assert "후보 밖" in log and "200만 원 초과" in log and "공매도" in log


def test_a_failed_fake_claude_leaves_no_orders(world, monkeypatch):
    account.save(account.Settings(on=True, from_day=DAY.isoformat(),
                                  peak_from=BEFORE.isoformat()), NAME)
    monkeypatch.setattr(plan, "_held", lambda: {})

    def broken(prompt, budget):
        return {"reply": {"oops": True}, "models": [plan.MODEL], "cost_usd": 0.01}

    with pytest.raises(plan.PlanFailed):
        plan.run(DAY, call=broken, session=world.session)
    bot = world.trader()
    world.at(9, 2)
    bot.step()
    assert held(bot) == [] and texts(bot, "buy") == []


def test_ai3_is_switched_off_by_every_stop():
    account.save(account.Settings(on=True, from_day=DAY.isoformat()), NAME)
    assert account.switch_off_all() and not account.load(NAME)[0].on


def test_the_days_buys_cannot_exceed_three_with_a_restart(world):
    plan_file([buy(s, 200_000) for s in SYMBOLS[:5]])
    bot = world.trader()
    on(world, bot)
    bot.step()
    account.save(replace(account.load(NAME)[0], days={}), NAME)
    world.trader().step()
    assert len(held(bot)) == 3
