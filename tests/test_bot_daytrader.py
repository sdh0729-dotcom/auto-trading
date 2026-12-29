"""The same-day accounts: stop -2%, flat at 15:15, nothing held overnight, off by default.
The ledger and the paper broker are the real ones; the Toss client and the clock are fakes."""
from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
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
    assert list(account.ACCOUNTS)[:6] == ["ai1", "ai2", "ai3", "ai4", "ai5", "ai6"]
    assert list(account.ACCOUNTS)[6:] == ["d1", "d2", "d3", "d4", "d5"]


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


def test_flat_at_1150_not_before(world):
    bot = world.trader()
    world.hold(bot)
    world.at(11, 49)
    bot.step()
    assert held(bot) == [SYM]
    world.at(11, 50)
    bot.step()
    assert held(bot) == [] and any("11:50" in x for x in texts(bot, "sell"))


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
    world.at(11, 51)
    bot.step()
    assert held(bot) == []


def test_per_name_is_500k_and_switch_starts_next_session(world):
    assert dt.PER_NAME == 500_000
    bot = world.trader()
    world.at(18, 0, day=BEFORE)
    assert bot.switch(True) is None
    assert account.load("d1")[0].from_day == DAY.isoformat()


def test_day_summary_written_at_1150(world):
    bot = world.trader()
    world.at(18, 0, day=BEFORE)
    bot.switch(True)
    world.at(11, 50)
    bot.step()
    assert account.load("d1")[0].days[DAY.isoformat()].startswith("거래 없음")
    s = account.load("d1")[0]
    assert replace(s).on


# ---------------------------------------------------------------- d1: the surge stocks
import pandas as pd

from autotrade.bot import surge
from tests.test_paper_engine import t as at


def daily_inputs(symbols, recent=1000.0, base=100.0, net=1.0):
    idx = pd.bdate_range(end=pd.Timestamp("2026-12-01"), periods=70)
    vol = pd.DataFrame(base, index=idx, columns=symbols)
    vol.iloc[-5:] = recent
    close = pd.DataFrame(10_000.0, index=idx, columns=symbols)
    flow = pd.DataFrame(net, index=idx, columns=symbols)
    mask = pd.DataFrame(True, index=idx, columns=symbols)
    return dt.Daily(close=close, volume=vol, foreign=flow, inst=flow.copy(), mask=mask)


def d1_bot(world, symbols, **kw):
    bot = world.trader("d1")
    bot.daily = lambda today: daily_inputs(symbols, **kw)
    world.at(18, 0, day=BEFORE)
    bot.switch(True)
    for s in symbols:
        world.client.flat(s, at(9, 0), at(9, 15), 10_000)       # the opening 15 minutes
    return bot


def breakout(world, symbol, price=10_100):
    world.client.flat(symbol, at(9, 15), at(15, 31), price)
    world.client.price[symbol] = price


def test_d1_buys_a_surge_stock_that_breaks_its_opening_high(world):
    bot = d1_bot(world, [SYM])
    world.client.volume[SYM] = 10.0
    breakout(world, SYM)
    world.at(9, 16, 30)
    bot.step()
    assert held(bot) == [SYM]


def test_d1_waits_without_a_breakout_or_enough_volume(world):
    bot = d1_bot(world, [SYM])
    world.client.volume[SYM] = 10.0
    world.at(9, 16, 30)
    bot.step()
    assert held(bot) == []                       # no breakout
    breakout(world, SYM)
    world.client.volume[SYM] = 1.0               # 16 of ~32 needed
    bot.step()
    assert held(bot) == []


def test_d1_window_ends_at_1100_and_buys_at_most_three(world):
    syms = SYMBOLS[:5]
    bot = d1_bot(world, syms)
    for s in syms:
        world.client.volume[s] = 10.0
        breakout(world, s)
    world.at(11, 1)
    bot.step()
    assert held(bot) == []
    world.at(9, 16, 30)
    bot.step()
    assert len(held(bot)) == 3


def test_d1_not_ready_data_means_no_trade_for_the_day(world):
    bot = d1_bot(world, [SYM])

    def broken(today):
        raise surge.NotReady("수급이 덜 들어왔어요")

    bot.daily = broken
    world.at(9, 16, 30)
    bot.step()
    world.at(11, 50)
    bot.step()
    assert "수급" in account.load("d1")[0].days[DAY.isoformat()]


# ---------------------------------------------------------------- d3: big fall, rebound
def fallen_inputs(symbols, fall=-0.10, net=1.0):
    d = daily_inputs(symbols, recent=100.0, base=100.0, net=net)
    d.close.iloc[-1] = 10_000.0 * (1 + fall)
    return d


def d3_bot(world, symbols, **kw):
    bot = world.trader("d3")
    bot.daily = lambda today: fallen_inputs(symbols, **kw)
    world.at(18, 0, day=BEFORE)
    bot.switch(True)
    for s in symbols:
        world.client.flat(s, at(9, 0), at(15, 31), 10_000)
        world.client.bar(s, at(9, 3), 10_000, 10_000, 9_500, 9_500)
    return bot


def test_d3_buys_the_rebound_after_a_big_fall(world):
    bot = d3_bot(world, [SYM])
    world.client.price[SYM] = 10_100
    world.at(9, 6, 30)
    bot.step()
    assert held(bot) == [SYM]


def test_d3_waits_while_below_open_or_barely_off_the_low(world):
    bot = d3_bot(world, [SYM])
    world.client.price[SYM] = 9_560                 # under +1% of the 9,500 low
    world.at(9, 6, 30)
    bot.step()
    assert held(bot) == []
    world.client.price[SYM] = 9_900                 # +4% off the low, still under the open
    bot.step()
    assert held(bot) == []


def test_d3_needs_the_fall_and_net_buying_and_stops_at_1030(world):
    bot = d3_bot(world, [SYM], fall=-0.03)
    world.client.price[SYM] = 10_100
    world.at(9, 6, 30)
    bot.step()
    assert held(bot) == []
    bot2 = d3_bot(world, [SYM], net=-1.0)
    bot2.step()
    assert held(bot2) == []
    bot3 = d3_bot(world, [SYM])
    world.at(10, 31)
    bot3.step()
    assert held(bot3) == []


# ---------------------------------------------------------------- d4 / d5: picks of others
def muse_log(tmp_path, picks="picks: 000001, 000002", hm="08:50", day="2026-12-02"):
    p = tmp_path / "muse.md"
    p.write_text(f"[{day} {hm}] 뮤즈 d4 아침 자료\n기준일: x\n{picks}\n"
                 "- 000001 가 | 이유 하나\n- 000002 나 | 이유 둘\n\n본문\n", encoding="utf-8")
    return p


def pick_bot(world, tmp_path, name="d4", prev=10_000, **kw):
    bot = world.trader(name)
    bot.muse = lambda: muse_log(tmp_path, **kw)
    bot.valid = lambda c: c.startswith("0000")
    bot._closes = lambda s: pd.Series([prev], index=[pd.Timestamp("2026-12-01")])
    world.at(18, 0, day=BEFORE)
    bot.switch(True)
    return bot


def test_d4_buys_the_muse_picks_at_the_open(world, tmp_path):
    bot = pick_bot(world, tmp_path)
    world.at(9, 1, 10)
    bot.step()
    assert held(bot) == ["000001", "000002"]
    assert any("뮤즈 자료를 읽었습니다" in x for x in texts(bot, "read"))
    assert any("이유 하나" in x for x in texts(bot, "buy"))


def test_d4_skips_a_name_that_opened_over_five_percent_up(world, tmp_path):
    bot = pick_bot(world, tmp_path, prev=9_400)       # open 10,000 = +6.4%
    world.at(9, 1, 10)
    bot.step()
    assert held(bot) == [] and texts(bot, "skip")


def test_d4_without_a_morning_block_does_not_trade(world, tmp_path):
    bot = pick_bot(world, tmp_path, hm="09:05")
    world.at(9, 1, 10)
    bot.step()
    world.at(11, 50)
    bot.step()
    assert held(bot) == []
    assert "뮤즈" in account.load("d4")[0].days[DAY.isoformat()]


def test_d4_says_so_when_the_muse_log_file_is_missing(world, tmp_path):
    """The shared log was deleted once (12-25); that must read differently from 'no block
    today' so a missing file is noticed at once."""
    bot = pick_bot(world, tmp_path)
    bot.muse = lambda: tmp_path / "gone.md"
    world.at(9, 1, 10)
    bot.step()
    assert held(bot) == []
    assert any("로그 파일이 없습니다" in t for t in texts(bot, "read"))


def test_d4_reads_the_log_once(world, tmp_path):
    bot = pick_bot(world, tmp_path)
    world.at(9, 1, 10)
    bot.step()
    muse_log(tmp_path, picks="picks: none")
    bot._cache[("pick", DAY, "000003")] = True
    world.at(9, 2)
    bot.step()
    assert len(texts(bot, "read")) == 1


def test_d4_late_after_0930_buys_nothing(world, tmp_path):
    bot = pick_bot(world, tmp_path)
    world.at(9, 31)
    bot.step()
    assert held(bot) == []


def test_d5_buys_what_claude_chose_and_nothing_when_it_fails(world, tmp_path):
    bot = pick_bot(world, tmp_path, name="d5")
    bot.ask = lambda prompt: {"reply": {"picks": [{"symbol": "000002", "reason": "수급"}]},
                              "cost_usd": 0.1}
    world.at(9, 1, 10)
    bot.step()
    assert held(bot) == ["000002"]
    assert any("Claude 선택" in x for x in texts(bot, "buy"))



def test_d5_claude_failure_means_no_trade_that_day(world, tmp_path):
    bot = pick_bot(world, tmp_path, name="d5")

    def boom(prompt):
        raise RuntimeError("x")

    bot.ask = boom
    world.at(9, 1, 10)
    bot.step()
    assert held(bot) == []
    world.at(11, 50)
    bot.step()
    assert "실패" in account.load("d5")[0].days[DAY.isoformat()]


# ---------------------------------------------------------------- d2: filing + VWAP pullback
class FakeDart:
    def __init__(self, rows):
        self.rows = rows

    def list_day(self, day, kind):
        return self.rows if (day == DAY and kind == "B") else []


def d2_bot(world, rows):
    bot = world.trader("d2")
    bot.dart = lambda: FakeDart(rows)
    bot._closes = lambda s: pd.Series([10_000.0], index=[pd.Timestamp("2026-12-01")])
    world.at(18, 0, day=BEFORE)
    bot.switch(True)
    return bot


def d2_path(world, symbol, closes):
    """One bar per minute from 09:01 with these closes; the rest of the day flat after."""
    world.client.flat(symbol, at(9, 0), at(15, 31), closes[-1])
    for i, c in enumerate(closes):
        end = at(9, 1) + timedelta(minutes=i)
        world.client.bar(symbol, end, c, c, c, c)
    world.client.price[symbol] = closes[-1]


def test_d2_buys_after_surge_pullback_and_reclaim(world):
    rows = [{"rcept_no": "1", "stock_code": SYM, "report_nm": "자기주식취득결정"}]
    bot = d2_bot(world, rows)
    path = [10_400] * 10 + [10_370, 10_440]                   # 09:01 .. 09:12
    d2_path(world, SYM, path)
    world.at(9, 12, 30)
    bot.step()
    assert held(bot) == [SYM]


def test_d2_ignores_stocks_without_a_good_filing_and_big_gaps(world):
    rows = [{"rcept_no": "1", "stock_code": SYM, "report_nm": "유상증자결정"},
            {"rcept_no": "2", "stock_code": SYMBOLS[1], "report_nm": "무상증자결정"}]
    bot = d2_bot(world, rows)
    path = [10_700] * 8 + [10_900, 10_900, 10_900, 10_840, 10_940]      # opened +7%
    for s in (SYM, SYMBOLS[1]):
        d2_path(world, s, path)
    world.at(9, 12, 30)
    bot.step()
    assert held(bot) == []


def test_d2_no_dart_means_no_trade_and_a_note(world):
    bot = world.trader("d2")

    def broken():
        raise RuntimeError("no key")

    bot.dart = broken
    world.at(18, 0, day=BEFORE)
    bot.switch(True)
    world.at(9, 12)
    bot.step()
    world.at(11, 50)
    bot.step()
    assert held(bot) == [] and "자료" in account.load("d2")[0].days[DAY.isoformat()]


# ---------------------------------------------------------------- trading all morning
def test_take_profit_at_plus_three_percent(world):
    bot = world.trader()
    world.hold(bot)
    world.client.price[SYM] = 10_200
    world.at(9, 30)
    bot.step()
    assert held(bot) == [SYM]                      # +2%: kept
    world.client.price[SYM] = 10_400
    world.at(9, 31)
    bot.step()
    assert held(bot) == [] and any("익절" in x for x in texts(bot, "sell"))


def surge_world(world, symbols):
    bot = d1_bot(world, symbols)
    for s in symbols:
        world.client.volume[s] = 10.0
        breakout(world, s)
    return bot


def test_re_enters_after_a_profit_sale_once_the_cooldown_passed(world):
    bot = surge_world(world, [SYM])
    world.at(9, 16, 30)
    bot.step()
    assert held(bot) == [SYM]
    breakout(world, SYM, 10_500)                   # +3.4% on the cost: sold
    world.at(9, 20)
    bot.step()
    assert held(bot) == []
    world.at(9, 25)
    bot.step()
    assert held(bot) == []                         # inside the 15 minutes
    world.at(9, 36)
    bot.step()
    assert held(bot) == [SYM]
    assert len(texts(bot, "buy")) == 2


def test_no_re_entry_after_a_stop_loss(world):
    bot = surge_world(world, [SYM])
    world.at(9, 16, 30)
    bot.step()
    breakout(world, SYM, 9_700)                    # stopped out (and under the high)
    world.at(9, 20)
    bot.step()
    assert held(bot) == []
    breakout(world, SYM, 10_100)
    world.at(10, 30)
    bot.step()
    assert held(bot) == []


def test_at_most_three_held_at_once_and_ten_buys_a_day(world):
    syms = SYMBOLS[:5]
    bot = surge_world(world, syms)
    world.at(9, 16, 30)
    bot.step()
    assert len(held(bot)) == 3
    assert bot._daily_buys() == 10 and bot._max_positions() == 3


def test_day_traders_that_follow_picks_do_not_re_enter(world, tmp_path):
    bot = pick_bot(world, tmp_path, name="d4")
    world.at(9, 1, 10)
    bot.step()
    assert held(bot) == ["000001", "000002"]
    world.hold  # (sold below by hand through the exit rule)
    state = bot.ledger.state()
    assert not bot._can_enter("000001", DAY, world.clock())      # held
    bot._sell_one(state, "000001", DAY, "test")
    world.at(10, 30)
    assert not bot._can_enter("000001", DAY, world.clock())      # bought already today


def test_the_day_summary_counts_trades_and_profit(world):
    bot = surge_world(world, [SYM])
    world.at(9, 16, 30)
    bot.step()
    breakout(world, SYM, 10_500)
    world.at(9, 20)
    bot.step()
    world.at(11, 50)
    bot.step()
    text = account.load("d1")[0].days[DAY.isoformat()]
    assert "1회 매수" in text and "1회 매도" in text and "1승" in text and "원" in text


def test_the_day_leaves_a_snapshot_for_checking_afterwards(world):
    import json
    bot = d1_bot(world, [SYM])
    world.client.volume[SYM] = 10.0
    breakout(world, SYM)
    world.at(9, 16, 30)
    bot.step()
    world.at(11, 50)
    bot.step()
    path = account.root("d1") / "days" / f"{DAY.isoformat()}.json"
    snap = json.loads(path.read_text(encoding="utf-8"))
    assert snap["day"] == DAY.isoformat() and snap["candidates"] == [SYM]
    assert snap["summary"] and any(r["rule"] == "buy" for r in snap["records"])
    assert "price" not in json.dumps(snap)              # no quotes are stored


def test_switching_d5_off_does_not_wait_for_a_slow_claude_call(world, tmp_path):
    import threading
    bot = pick_bot(world, tmp_path, name="d5")
    asking, release = threading.Event(), threading.Event()

    def slow(prompt):
        asking.set()
        release.wait(10)
        return {"reply": {"picks": [{"symbol": "000002", "reason": "수급"}]}, "cost_usd": 0}

    bot.ask = slow
    world.at(9, 1, 10)
    stepper = threading.Thread(target=bot.step)
    stepper.start()
    assert asking.wait(5)
    off = threading.Thread(target=bot.switch_off)
    off.start()
    off.join(2)
    finished = not off.is_alive()
    release.set()
    stepper.join(5)
    off.join(5)
    assert finished, "switch_off waited for the Claude call"
    assert held(bot) == []                    # it was switched off meanwhile: nothing bought
