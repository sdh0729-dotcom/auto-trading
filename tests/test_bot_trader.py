"""AI-1: buys the day's ranking in order, sells on the 20th session, off until switched on.
The ledger and the paper broker are the real ones; the Toss client and the clock are fakes."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal

import pandas as pd
import pytest

from autotrade.app.paper import control
from autotrade.app.paper import ledger as ledger_module
from autotrade.app.paper.broker import PaperBroker
from autotrade.app.paper.market import KrSession
from autotrade.bot import account, paths, score, trader
from autotrade.config import load_market_raw
from autotrade.costs.model import CostModel

from tests.test_paper_engine import DAY, DAY2, Clock, FakeClient, t

BEFORE = date(2026, 12, 1)                      # the session before DAY
SYMBOLS = [f"{i:06d}" for i in range(1, 15)]    # in rank order


class World:
    def __init__(self):
        self.clock = Clock(t(9, 2))
        self.mc = replace(load_market_raw("kr"), commission_rate=0.00015)
        self.costs = CostModel(self.mc, lambda s: "stock")
        self.session = KrSession(self.mc)
        self.client = FakeClient(self.clock)
        self.restricted: set[str] = set()
        for s in SYMBOLS:
            self.client.price[s] = 10_000
            self.client.bars[s] = {}
            self.client.limits[s] = (7_000, 13_000)
        self.open_day(DAY)
        self.open_day(DAY2)

    def open_day(self, day):
        for s in SYMBOLS:
            self.client.flat(s, t(9, 0, day=day), t(15, 31, day=day), self.client.price[s])

    def trader(self):
        led = account.ledger(clock=self.clock)
        broker = PaperBroker(led, self.costs, self.session, clock=self.clock,
                             restricted=lambda s: "상장폐지된 종목입니다."
                             if s in self.restricted else None)
        return trader.AiTrader(broker, led, self.client, self.session, self.clock,
                               closes=lambda s: None)

    def score(self, asof=BEFORE, symbols=SYMBOLS, version=score.VERSION):
        path = score.scores_dir() / f"{asof.isoformat()}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"asof": asof.isoformat(), "version": version, "top": [
            {"rank": i + 1, "symbol": s, "name": f"종목{s}", "score": 1 - i / 100}
            for i, s in enumerate(symbols)]}), encoding="utf-8")

    def at(self, h, m, s=0, day=DAY):
        self.clock.now = t(h, m, s, day)

    def on(self, bot):
        """Switched on the evening before DAY, so DAY is the first session it buys on."""
        now = self.clock.now
        self.at(18, 0, day=BEFORE)
        assert bot.switch(True) is None
        self.clock.now = now


@pytest.fixture
def world():
    w = World()
    w.score()
    return w


def held(bot):
    return sorted(bot.ledger.state().positions)


def texts(bot, rule=None):
    return [r["text"] for r in bot.records(200) if rule is None or r["rule"] == rule]


def test_only_the_paper_broker(world):
    led = account.ledger(clock=world.clock)
    with pytest.raises(TypeError):
        trader.AiTrader(object(), led, world.client, world.session, world.clock)


def test_off_by_default_nothing_is_asked_or_bought(world):
    bot = world.trader()
    bot.step()
    assert held(bot) == [] and world.client.calls == [] and bot.records(9) == []


def test_switched_on_during_a_session_it_starts_the_next_one(world):
    bot = world.trader()
    world.at(9, 2)
    assert bot.switch(True) is None
    bot.step()
    assert held(bot) == [] and account.load()[0].from_day == DAY2.isoformat()


def test_buys_the_top_three_in_order_without_protection(world):
    bot = world.trader()
    world.on(bot)
    bot.step()
    bot.step()
    assert held(bot) == SYMBOLS[:3]
    state = bot.ledger.state()
    assert not state.protections
    for position in state.positions.values():
        assert 489_000 < float(position.cost) <= 2_000_000
    assert account.load()[0].days[DAY.isoformat()] == "3종목 매수"
    assert len(texts(bot, "buy")) == 3


def test_a_restart_does_not_buy_a_fourth(world):
    bot = world.trader()
    world.on(bot)
    bot.step()
    account.save(replace(account.load()[0], days={}))       # even without the day's mark
    world.trader().step()
    assert len(held(bot)) == 3


@pytest.mark.parametrize("kwargs", [{"asof": date(2026, 11, 30)}, {"version": "other"}])
def test_a_stale_or_unknown_score_buys_nothing(world, kwargs):
    (score.scores_dir() / f"{BEFORE}.json").unlink()
    world.score(**kwargs)
    bot = world.trader()
    world.on(bot)
    bot.step()
    assert held(bot) == [] and "점수" in texts(bot, "wait")[0]
    world.at(10, 1)
    bot.step()
    assert account.load()[0].days[DAY.isoformat()].startswith("놓침")
    assert "점수" in account.load()[0].days[DAY.isoformat()]


def test_permanent_reasons_move_down_the_ranking(world):
    a, b, c, d, e, f, g = SYMBOLS[:7]
    world.client.warnings[a] = ["INVESTMENT_WARNING"]
    world.restricted.add(b)
    world.client.price[c] = 2_500_000
    world.client.limits[c] = (2_000_000, 3_000_000)
    world.client.price[d] = 13_000                          # at the upper limit
    bot = world.trader()
    world.on(bot)
    bot.step()
    assert held(bot) == [e, f, g]
    skipped = " ".join(texts(bot, "skip"))
    for words in ("유의", "상장폐지", "1주", "상한가"):
        assert words in skipped


def test_a_failed_lookup_waits_for_the_same_name(world):
    bot = world.trader()
    world.on(bot)
    world.client.broken.add("warnings")
    bot.step()
    assert held(bot) == []
    assert DAY.isoformat() not in account.load()[0].days
    world.client.broken.clear()
    world.at(9, 3)
    bot.step()
    assert held(bot) == SYMBOLS[:3]


def test_no_trade_yet_waits_then_moves_on(world):
    world.client.bars[SYMBOLS[0]] = {}                      # nothing traded today
    bot = world.trader()
    world.on(bot)
    world.at(9, 5)
    bot.step()
    assert held(bot) == []
    world.at(9, 11)
    bot.step()
    assert held(bot) == SYMBOLS[1:4]


def test_after_the_window_the_day_is_missed_and_not_made_up(world):
    bot = world.trader()
    world.on(bot)
    world.at(10, 1)
    bot.step()
    assert held(bot) == [] and account.load()[0].days[DAY.isoformat()].startswith("놓침")
    world.at(10, 2)
    bot.step()
    assert held(bot) == [] and len(texts(bot, "missed")) == 1


def test_never_more_than_ten_names(world, monkeypatch):
    monkeypatch.setattr(trader, "DAILY_BUYS", 12)
    monkeypatch.setattr(trader, "PER_NAME", 500_000)
    bot = world.trader()
    world.on(bot)
    bot.step()
    assert len(held(bot)) == 10


def sessions_after(world, day, n):
    out = []
    while len(out) < n:
        day += timedelta(days=1)
        if world.session.for_day(day) is not None:
            out.append(day)
    return out


def bought(world):
    bot = world.trader()
    world.on(bot)
    bot.step()
    assert len(held(bot)) == 3
    return bot


def test_sold_on_the_twentieth_session_not_before(world):
    bot = bought(world)
    bot.switch(False)                                       # off: expiry sells go on
    days = sessions_after(world, DAY, 20)
    for day in days[-2:]:
        world.open_day(day)
    world.at(10, 30, day=days[18])
    bot.step()
    assert len(held(bot)) == 3
    world.at(10, 30, day=days[19])      # 01-04 opens at 10:00
    bot.step()
    bot.step()
    assert held(bot) == [] and len(texts(bot, "sell")) == 3


def test_an_overdue_sale_happens_at_the_first_chance_even_when_stopped(world):
    bot = bought(world)
    control.engage_stop("시험")
    day = sessions_after(world, DAY, 23)[-1]
    world.open_day(day)
    world.at(13, 0, day=day)
    bot.step()
    assert held(bot) == []
    assert any("지나" in x for x in texts(bot, "sell"))


def test_a_stock_that_did_not_trade_is_not_sold_at_yesterdays_price(world):
    bot = bought(world)
    day = sessions_after(world, DAY, 20)[-1]
    world.open_day(day)
    world.client.bars[SYMBOLS[0]] = {}
    world.at(10, 30, day=day)
    bot.step()
    assert held(bot) == SYMBOLS[:1]


def test_the_emergency_stop_switches_it_off_for_good(world):
    bot = world.trader()
    world.on(bot)
    control.engage_stop("시험")
    bot.step()
    assert not account.load()[0].on and held(bot) == []
    assert bot.switch(True) is not None
    control.release_stop()
    bot.step()
    assert held(bot) == [] and not account.load()[0].on


def test_the_drawdown_stop(world, monkeypatch):
    monkeypatch.setattr(trader, "DRAWDOWN", 0.05)
    bot = bought(world)
    for s in SYMBOLS[:3]:
        world.client.price[s] = 7_500
    world.score(asof=DAY)
    world.open_day(DAY2)
    world.at(9, 2, day=DAY2)
    bot.step()
    assert account.load()[0].tripped and len(held(bot)) == 3
    assert texts(bot, "trip")
    world.at(18, 0, day=DAY2)
    assert bot.switch(True) is None
    got = account.load()[0]
    assert got.tripped is None and got.on and got.peak_from == DAY2.isoformat()


def test_errors_stay_in_the_ai_log(world, monkeypatch):
    bot = world.trader()
    world.on(bot)

    def broken(*a):
        raise RuntimeError("boom")

    monkeypatch.setattr(bot, "_buy_pass", broken)
    bot.step()
    bot.step()
    assert len(texts(bot, "error")) == 1
    assert not ledger_module.default_path().exists()


def test_days_the_app_was_off_are_written_down(world):
    bot = world.trader()
    world.on(bot)
    world.at(9, 2, day=DAY2)
    world.score(asof=DAY)
    bot.step()
    days = account.load()[0].days
    assert days[DAY.isoformat()] == "놓침: 앱이 꺼져 있었습니다"
    assert days[DAY2.isoformat()] == "3종목 매수"


def slow(world, name, price=None):
    """The client call `name` takes 30 seconds, during which the price may move."""
    real = getattr(world.client, name)

    def call(*args, **kwargs):
        out = real(*args, **kwargs)
        world.clock.now += timedelta(seconds=30)
        if price is not None:
            for s in SYMBOLS:
                world.client.price[s] = price
        return out

    setattr(world.client, name, call)


def test_the_price_is_asked_after_the_slow_lookups(world):
    bot = world.trader()
    world.on(bot)
    slow(world, "get_candles", price=12_000)
    bot.step()
    state = bot.ledger.state()
    assert state.fill_ids
    assert all(float(f[2]) >= 12_000 for f in state.fill_ids.values())


def test_a_price_that_took_too_long_is_not_filled(world):
    bot = world.trader()
    world.on(bot)
    slow(world, "get_prices")
    bot.step()
    assert held(bot) == [] and texts(bot, "wait")


def test_days_held_by_the_drawdown_stop_say_so(world):
    bot = world.trader()
    world.on(bot)
    account.save(replace(account.load()[0], tripped="낙폭"))
    world.at(10, 1)
    bot.step()
    assert account.load()[0].days[DAY.isoformat()] == trader.HELD
    assert not texts(bot, "missed")


def test_days_away_while_stopped_by_the_drawdown_say_so(world):
    bot = world.trader()
    world.on(bot)
    account.save(replace(account.load()[0], tripped="낙폭"))
    world.at(9, 2, day=DAY2)
    bot.step()
    assert account.load()[0].days[DAY.isoformat()] == trader.HELD
    assert not texts(bot, "missed")


def test_an_error_is_written_again_the_next_day_and_names_the_missed_day(world, monkeypatch):
    bot = world.trader()
    world.on(bot)

    def broken(*a):
        raise RuntimeError("boom")

    monkeypatch.setattr(bot, "_buy_pass", broken)
    bot.step()
    world.at(10, 1)
    bot.step()
    assert "오류" in account.load()[0].days[DAY.isoformat()]
    world.at(9, 2, day=DAY2)
    bot.step()
    assert len(texts(bot, "error")) == 2


def test_a_stop_from_another_process_during_a_step_is_not_undone(world, monkeypatch):
    monkeypatch.setattr(trader, "DRAWDOWN", 0.05)
    bot = bought(world)
    for s in SYMBOLS[:3]:
        world.client.price[s] = 7_500
    world.open_day(DAY2)
    world.at(9, 2, day=DAY2)

    def closes(symbol):
        account.switch_off()                # `lab app resume`, while the step is running

    bot._closes = closes
    bot.step()
    got = account.load()[0]
    assert got.tripped and not got.on and got.from_day is None


@pytest.mark.parametrize("hour", [(9, 2), (10, 1)])      # days away / today's window passed
def test_writing_a_missed_day_does_not_switch_it_back_on(world, monkeypatch, hour):
    bot = world.trader()
    world.on(bot)
    world.at(*hour, day=DAY2)
    real = bot.session.for_day

    def for_day(day):
        account.switch_off()
        return real(day)

    monkeypatch.setattr(bot.session, "for_day", for_day)
    if hour == (9, 2):
        bot._note_absent_days(replace(account.load()[0], on=True), DAY2)
    else:
        stale = account.load()[0]
        account.switch_off()
        bot._missed(stale, DAY2)
    assert not account.load()[0].on and account.load()[0].days


# ---------------------------------------------------------------- AI-2: only Claude's picks

def pick_file(symbols, asof=BEFORE, score_version=score.VERSION, prompt="pick-1"):
    path = paths.picks_dir() / f"{asof.isoformat()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "asof": asof.isoformat(), "score_version": score_version, "prompt_version": prompt,
        "buys": [{"symbol": s, "reason": f"이유{s}"} for s in symbols], "skips": []}),
        encoding="utf-8")


def second(world):
    led = account.ledger("ai2", clock=world.clock)
    broker = PaperBroker(led, world.costs, world.session, clock=world.clock)
    bot = trader.AiTrader(broker, led, world.client, world.session, world.clock, name="ai2",
                          closes=lambda s: None)
    world.on(bot)
    return bot


def test_ai2_buys_only_the_picks_in_claudes_order(world):
    pick_file([SYMBOLS[7], SYMBOLS[2]])
    bot = second(world)
    bot.step()
    assert held(bot) == sorted([SYMBOLS[7], SYMBOLS[2]])
    bought_texts = " ".join(texts(bot, "buy"))
    assert "Claude 선택 1번째" in bought_texts and f"이유{SYMBOLS[7]}" in bought_texts
    assert account.load("ai2")[0].days[DAY.isoformat()] == "2종목 매수"
    assert not account.ledger().state().positions and not account.load()[0].on


def test_ai2_does_not_fill_up_from_the_model_ranking(world):
    world.client.warnings[SYMBOLS[5]] = ["INVESTMENT_WARNING"]
    pick_file([SYMBOLS[5], SYMBOLS[6]])
    bot = second(world)
    bot.step()
    bot.step()
    assert held(bot) == [SYMBOLS[6]]


def test_ai2_may_choose_nothing(world):
    pick_file([])
    bot = second(world)
    bot.step()
    assert held(bot) == []
    assert account.load("ai2")[0].days[DAY.isoformat()] == "Claude가 살 곳을 고르지 않았습니다"
    world.at(10, 1)
    bot.step()
    assert not texts(bot, "missed")


def test_ai2_ignores_a_name_outside_that_days_candidates(world):
    world.score(symbols=SYMBOLS[:5])
    pick_file([SYMBOLS[9], SYMBOLS[1]])
    bot = second(world)
    bot.step()
    assert held(bot) == [SYMBOLS[1]]


@pytest.mark.parametrize("kwargs", [None, {"asof": date(2026, 11, 30)},
                                    {"score_version": "other"}, {"prompt": "pick-0"}])
def test_ai2_without_a_current_pick_buys_nothing(world, kwargs):
    if kwargs is not None:
        pick_file(SYMBOLS[:3], **kwargs)
    bot = second(world)
    bot.step()
    assert held(bot) == [] and "Claude 선택" in texts(bot, "wait")[0]
    world.at(10, 1)
    bot.step()
    assert account.load("ai2")[0].days[DAY.isoformat()].startswith("놓침")


class TickingClock(Clock):
    """Moves on a little every time it is read, like the real one."""
    def __call__(self):
        self.now += timedelta(microseconds=300)
        return self.now


def test_the_first_buy_works_with_a_clock_that_moves(world):
    world.clock = TickingClock(world.clock.now)
    world.client.clock = world.clock
    bot = world.trader()
    world.on(bot)
    world.at(9, 2)
    bot.step()
    bot.step()
    assert held(bot) == SYMBOLS[:3] and texts(bot, "error") == []


# ---------------------------------------------------------------- AI-4: the volume-surge ranking
def surge_file(symbols, asof=BEFORE, version=paths.SURGE_VERSION):
    path = paths.surge_dir() / f"{asof.isoformat()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"asof": asof.isoformat(), "version": version, "top": [
        {"rank": i + 1, "symbol": s, "name": f"종목{s}", "score": 1 - i / 100}
        for i, s in enumerate(symbols)]}), encoding="utf-8")


def fourth(world):
    led = account.ledger("ai4", clock=world.clock)
    broker = PaperBroker(led, world.costs, world.session, clock=world.clock)
    bot = trader.AiTrader(broker, led, world.client, world.session, world.clock, name="ai4",
                          closes=lambda s: None)
    world.on(bot)
    return bot


def test_ai4_is_one_of_the_ai_accounts():
    assert "ai4" in account.ACCOUNTS


def test_ai4_buys_the_surge_ranking_not_the_model_score(world):
    surge_file([SYMBOLS[9], SYMBOLS[4], SYMBOLS[6], SYMBOLS[1]])
    bot = fourth(world)
    bot.step()
    assert held(bot) == sorted([SYMBOLS[9], SYMBOLS[4], SYMBOLS[6]])    # three a day, in order
    assert len(texts(bot, "buy")) == 3


def test_ai4_without_a_surge_ranking_buys_nothing_even_with_a_score(world):
    bot = fourth(world)                       # the model score of BEFORE exists: not used
    bot.step()
    assert held(bot) == [] and "급증 순위" in texts(bot, "wait")[0]


def test_ai4_ignores_another_version_of_the_ranking(world):
    surge_file(SYMBOLS[:3], version="other")
    bot = fourth(world)
    bot.step()
    assert held(bot) == []


def test_ai4_with_an_empty_ranking_buys_nothing_and_says_so(world):
    surge_file([])
    bot = fourth(world)
    bot.step()
    assert held(bot) == [] and texts(bot, "error") == []


def test_ai1_still_reads_the_model_score_not_the_surge_ranking(world):
    surge_file([SYMBOLS[9]])
    bot = world.trader()
    world.on(bot)
    bot.step()
    assert held(bot) == SYMBOLS[:3]


# ---------------------------------------------------------------- AI-5: AI-1's ranking + a stop loss
def fifth(world):
    led = account.ledger("ai5", clock=world.clock)
    broker = PaperBroker(led, world.costs, world.session, clock=world.clock)
    bot = trader.AiTrader(broker, led, world.client, world.session, world.clock, name="ai5",
                          closes=lambda s: None)
    world.on(bot)
    bot.step()
    assert held(bot) == SYMBOLS[:3]
    return bot


def test_ai5_is_one_of_the_ai_accounts():
    assert "ai5" in account.ACCOUNTS


def test_ai5_buys_the_model_score_like_ai1(world):
    bot = fifth(world)
    assert len(texts(bot, "buy")) == 3 and account.load("ai5")[0].days[DAY.isoformat()]


def test_ai5_sells_what_fell_15_percent_and_only_that(world):
    bot = fifth(world)
    world.client.price[SYMBOLS[0]] = 8_400          # -16%: sold
    world.client.price[SYMBOLS[1]] = 8_800          # -12%: kept
    world.at(10, 30)
    bot.step()
    assert held(bot) == SYMBOLS[1:3]
    assert any("손절" in x for x in texts(bot, "sell"))


def test_ai5_keeps_what_fell_less_than_15_percent(world):
    bot = fifth(world)
    for s in SYMBOLS[:3]:
        world.client.price[s] = 8_600               # -14%
    world.at(10, 30)
    bot.step()
    assert held(bot) == SYMBOLS[:3] and texts(bot, "sell") == []


def test_ai5_stop_sale_goes_on_when_switched_off(world):
    bot = fifth(world)
    bot.switch(False)
    world.client.price[SYMBOLS[2]] = 8_000
    world.at(10, 30)
    bot.step()
    assert SYMBOLS[2] not in held(bot)


def test_ai5_without_a_price_does_not_sell_and_does_not_fail(world):
    bot = fifth(world)
    world.client.price[SYMBOLS[0]] = 8_000
    del world.client.price[SYMBOLS[0]]
    world.at(10, 30)
    bot.step()
    assert held(bot) == SYMBOLS[:3] and texts(bot, "error") == []


def test_ai5_does_not_buy_back_a_stopped_name_the_same_day(world):
    bot = fifth(world)
    world.client.price[SYMBOLS[0]] = 8_000
    world.at(10, 30)
    bot.step()
    bot.step()
    assert SYMBOLS[0] not in held(bot)


def test_ai1_never_sells_on_a_fall(world):
    bot = bought(world)
    for s in SYMBOLS[:3]:
        world.client.price[s] = 7_100               # -29%
    world.at(10, 30)
    bot.step()
    assert held(bot) == SYMBOLS[:3] and texts(bot, "sell") == []


def test_ai4_sells_everything_when_the_account_is_25_percent_up_and_starts_over(world):
    surge_file([SYMBOLS[9], SYMBOLS[4], SYMBOLS[6]])
    bot = fourth(world)
    bot.step()
    assert len(held(bot)) == 3
    for s in held(bot):
        world.client.price[s] = 30_000              # the three names tripled
    world.score(asof=DAY)
    surge_file([SYMBOLS[1], SYMBOLS[2], SYMBOLS[3]], asof=DAY)
    world.open_day(DAY2)
    world.at(9, 2, day=DAY2)
    bot.step()
    assert held(bot) == sorted([SYMBOLS[1], SYMBOLS[2], SYMBOLS[3]])    # sold, then bought anew
    assert texts(bot, "profit") and len(texts(bot, "sell")) == 3
    got = account.load("ai4")[0]
    assert got.liquidate is None and got.base and got.base > account.START * 1.25


def test_ai4_keeps_its_names_below_the_25_percent_line(world):
    surge_file([SYMBOLS[9], SYMBOLS[4], SYMBOLS[6]])
    bot = fourth(world)
    bot.step()
    for s in held(bot):
        world.client.price[s] = 11_000
    world.open_day(DAY2)
    world.at(9, 2, day=DAY2)
    bot.step()
    assert not texts(bot, "profit") and len(held(bot)) >= 3


def test_ai4_sells_all_when_told_to_and_does_not_buy_until_flat(world):
    surge_file([SYMBOLS[9], SYMBOLS[4], SYMBOLS[6]])
    bot = fourth(world)
    bot.step()
    account.save(replace(account.load("ai4")[0], liquidate="전량 정리"), "ai4")
    surge_file([SYMBOLS[1], SYMBOLS[2], SYMBOLS[3]], asof=DAY)
    world.open_day(DAY2)
    world.at(9, 2, day=DAY2)
    bot.step()
    assert account.load("ai4")[0].liquidate is None
    assert len(texts(bot, "sell")) == 3


def test_other_accounts_ignore_the_profit_rule(world):
    bot = bought(world)
    for s in held(bot):
        world.client.price[s] = 30_000
    world.open_day(DAY2)
    world.at(9, 2, day=DAY2)
    bot.step()
    assert not texts(bot, "profit")


def test_ai4_moves_its_base_up_when_it_is_flat_and_already_25_percent_up(world):
    surge_file([SYMBOLS[9], SYMBOLS[4], SYMBOLS[6]])
    bot = fourth(world)
    account.save(replace(account.load("ai4")[0], base=1_000_000), "ai4")   # cash 5M is far above
    bot.step()
    got = account.load("ai4")[0]
    assert got.base is not None and got.base != 1_000_000 and not got.liquidate
    assert len(held(bot)) == 3                                   # and it buys, not sells at once
    world.open_day(DAY2)
    world.at(9, 2, day=DAY2)
    bot.step()
    assert not texts(bot, "sell")


def test_ai4_gives_up_a_liquidation_that_a_halted_name_blocks(world, monkeypatch):
    monkeypatch.setattr(trader, "LIQUIDATE_PATIENCE", 0)        # no day of patience
    surge_file([SYMBOLS[9], SYMBOLS[4], SYMBOLS[6]])
    bot = fourth(world)
    bot.step()
    halted = held(bot)[0]
    account.save(replace(account.load("ai4")[0], liquidate="전량 정리",
                         liquidate_from=DAY.isoformat()), "ai4")
    real = bot._sell_one
    bot._sell_one = lambda state, symbol, today, label, note="": (
        False if symbol == halted else real(state, symbol, today, label, note))
    world.open_day(DAY2)
    world.at(9, 2, day=DAY2)
    bot.step()
    got = account.load("ai4")[0]
    assert got.liquidate is None and halted in held(bot)
    assert texts(bot, "profit")


def test_a_name_is_not_looked_up_when_there_is_no_cash_left(world, monkeypatch):
    monkeypatch.setattr(trader, "PER_NAME", 5_000_000)           # the first name takes it all
    surge_file(SYMBOLS[:4])
    bot = fourth(world)
    bot.step()
    assert account.ledger("ai4").state().cash < trader.MIN_CASH
    surge_file(SYMBOLS[4:8], asof=DAY)
    world.open_day(DAY2)
    world.at(9, 2, day=DAY2)
    asked = []
    original = world.client.get_warnings
    world.client.get_warnings = lambda s: (asked.append(s), original(s))[1]
    bot.step()
    assert asked == [] and "현금" in account.load("ai4")[0].days[DAY2.isoformat()]


def test_the_drawdown_history_is_worked_out_once_a_day(world, monkeypatch):
    bot = bought(world)
    world.score(asof=DAY)
    world.open_day(DAY2)
    calls = []
    real = account.values
    monkeypatch.setattr(account, "values", lambda *a, **k: calls.append(1) or real(*a, **k))
    world.at(9, 2, day=DAY2)
    bot.step()
    world.at(9, 5, day=DAY2)
    bot.step()
    assert len(calls) == 1


# ---------------------------------------------------------------- AI-6: AI-4's buys, closing-price exits
def closes_from(days, values):
    return pd.Series([float(v) for v in values], index=pd.DatetimeIndex(days))


@pytest.mark.parametrize("values,reason,nth", [
    ([10_000, 9_201], None, None),
    ([10_000, 9_200], "손절", 1),                        # exactly -8%
    ([10_000, 9_000, 12_000], "손절", 1),                # a recovery does not take it back
    ([10_900, 10_100], None, None),                      # +9%: the line never started
    ([11_000, 10_231], None, None),
    ([11_000, 10_230], "트레일링", 1),                   # exactly 0.93 of the peak
    ([11_000, 13_000, 12_500, 12_090], "트레일링", 3),   # the line rose with the peak
    ([11_000, 13_000, 12_100, 12_100], None, None),      # and does not fall with the close
    ([11_000, 9_100], "손절", 1),                        # a gap through both lines
    ([20_000] * 40, None, None),                         # no last day, no take profit
])
def test_the_closing_price_rule(values, reason, nth):
    days = pd.bdate_range("2026-12-02", periods=len(values))
    found = trader.close_exit(closes_from(days, values), Decimal(10_000))
    if reason is None:
        assert found is None
    else:
        assert found[1].startswith(reason) and found[0] == days[nth].date()


def sixth(world, symbols=SYMBOLS[:2]):
    """AI-6 holding `symbols`, bought on DAY near 10,000; `bot.stored` is its closes."""
    surge_file(symbols)
    led = account.ledger("ai6", clock=world.clock)
    broker = PaperBroker(led, world.costs, world.session, clock=world.clock)
    stored = {}
    bot = trader.AiTrader(broker, led, world.client, world.session, world.clock, name="ai6",
                          closes=stored.get)
    bot.stored = stored
    world.on(bot)
    bot.step()
    assert held(bot) == sorted(symbols)
    return bot


def test_ai6_is_off_until_switched_on_and_starts_empty():
    assert "ai6" in account.ACCOUNTS and not account.load("ai6")[0].on
    assert not account.ledger("ai6").state().positions


def test_ai6_buys_what_ai4_buys_for_the_same_money(world):
    six = sixth(world, SYMBOLS[4:7])
    four = fourth(world)
    four.step()
    a, b = six.ledger.state(), four.ledger.state()
    assert {s: (p.qty, p.cost) for s, p in a.positions.items()} \
        == {s: (p.qty, p.cost) for s, p in b.positions.items()} and a.cash == b.cash


def test_ai6_sells_at_the_next_open_after_a_close_8_percent_down(world):
    bot = sixth(world)
    low, fine = SYMBOLS[:2]
    world.client.price[low] = 7_500                       # intraday: not judged
    world.at(14, 0)
    bot.step()
    assert held(bot) == [low, fine]
    bot.stored[low] = closes_from([DAY], [9_000])
    bot.stored[fine] = closes_from([DAY], [9_500])
    world.client.price[low] = 8_000                       # opens lower still: sold there
    world.open_day(DAY2)
    world.at(9, 0, 40, day=DAY2)
    bot.step()
    assert held(bot) == [low, fine]                       # not before 09:01
    world.at(9, 2, day=DAY2)
    bot.step()
    bot.step()
    assert held(bot) == [fine]
    assert len(texts(bot, "sell")) == 1 and "손절" in texts(bot, "sell")[0]
    fill = list(bot.ledger.state().fill_ids.values())[-1]
    assert 7_900 <= fill[2] <= 8_000


def test_ai6_trailing_sale_says_so_and_goes_on_when_switched_off(world):
    bot = sixth(world)
    a, b = SYMBOLS[:2]
    bot.switch(False)
    days = sessions_after(world, DAY, 3)
    bot.stored[a] = closes_from([DAY, *days[:2]], [11_500, 12_000, 11_000])
    bot.stored[b] = closes_from([DAY, *days[:2]], [11_500, 12_000, 11_900])
    world.open_day(days[2])
    world.at(9, 2, day=days[2])
    bot.step()
    assert held(bot) == [b] and "트레일링" in texts(bot, "sell")[0]


def test_ai6_without_the_last_close_judges_nothing(world):
    bot = sixth(world)
    days = sessions_after(world, DAY, 2)
    bot.stored[SYMBOLS[0]] = closes_from([DAY], [10_000])        # days[0] is missing
    world.client.price[SYMBOLS[0]] = 7_500                       # the price alone sells nothing
    world.open_day(days[1])
    world.at(9, 2, day=days[1])
    bot.step()
    assert held(bot) == SYMBOLS[:2] and texts(bot, "error") == []
    assert sum("보류" in x for x in texts(bot, "wait")) == 2


def test_ai6_sells_later_when_the_quote_failed_and_the_price_recovered(world):
    bot = sixth(world)
    a, b = SYMBOLS[:2]
    days = sessions_after(world, DAY, 2)
    bot.stored[b] = closes_from([DAY, days[0]], [10_000, 10_000])
    bot.stored[a] = closes_from([DAY], [9_000])
    world.open_day(days[0])
    price = world.client.price.pop(a)
    world.at(9, 2, day=days[0])
    bot.step()
    assert held(bot) == [a, b]
    world.client.price[a] = price
    bot.stored[a] = closes_from([DAY, days[0]], [9_000, 10_500])
    world.open_day(days[1])
    world.at(9, 2, day=days[1])
    bot.step()
    assert held(bot) == [b]


def test_ai6_holds_judgement_when_the_closes_were_rescaled(world):
    bot = sixth(world)
    for s in SYMBOLS[:2]:
        bot.stored[s] = closes_from([DAY], [2_000])              # a 5:1 split
    world.open_day(DAY2)
    world.at(9, 2, day=DAY2)
    bot.step()
    assert held(bot) == SYMBOLS[:2] and any("액면분할" in x for x in texts(bot, "wait"))


def test_ai6_has_no_twentieth_session_and_no_25_percent_sale(world):
    bot = sixth(world)
    days = sessions_after(world, DAY, 25)
    for s in SYMBOLS[:2]:
        world.client.price[s] = 12_900
        bot.stored[s] = closes_from([DAY, *days[:-1]], [18_700] * 25)
    # +87% on the closes and inside the trailing line all along
    world.open_day(days[-1])
    world.at(10, 30, day=days[-1])
    account.save(replace(account.load("ai6")[0], base=1_000_000), "ai6")
    bot.step()
    assert held(bot) == SYMBOLS[:2]
    assert texts(bot, "sell") == [] and texts(bot, "profit") == []


def test_ai6_fills_the_freed_place_from_the_ranking_once_the_sale_is_done(world):
    bot = sixth(world, SYMBOLS[:3])                              # 2M + 2M + the rest
    low = SYMBOLS[0]
    for s in SYMBOLS[:3]:
        bot.stored[s] = closes_from([DAY], [9_000 if s == low else 10_000])
    surge_file([low, SYMBOLS[5]], asof=DAY)
    world.open_day(DAY2)
    bars = world.client.bars[low]
    world.client.bars[low] = {}                                  # no trade yet: the buying waits
    world.at(9, 2, day=DAY2)
    bot.step()
    assert DAY2.isoformat() not in account.load("ai6")[0].days
    world.client.bars[low] = bars
    world.at(9, 4, day=DAY2)
    bot.step()
    assert held(bot) == sorted([*SYMBOLS[1:3], SYMBOLS[5]])


def test_ai4_ignores_the_closing_price_rule(world):
    surge_file(SYMBOLS[:2])
    bot = fourth(world)
    bot._closes = lambda s: closes_from([DAY], [8_000])
    bot.step()
    world.open_day(DAY2)
    world.at(9, 2, day=DAY2)
    bot.step()
    assert held(bot) == SYMBOLS[:2] and texts(bot, "sell") == []
