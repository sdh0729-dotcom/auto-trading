"""Paper engine: protection after fills, replay of missed minutes, gaps, reconcile, incidents.
A fake read-only client and an injected clock; the ledger and broker are the real ones."""
from __future__ import annotations

import json
import threading
from dataclasses import replace
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from autotrade.app.paper import control
from autotrade.app.paper.broker import BrokerError, PaperBroker
from autotrade.app.paper.engine import BUSY_MESSAGE, Engine, EngineBusy, Result
from autotrade.app.paper.ledger import KST, Ledger
from autotrade.app.paper.limits import CostRates, Limits
from autotrade.app.paper.market import KrSession
from autotrade.app.paper.types import ConditionalRequest, Leg, OrderRequest
from autotrade.config import load_market_raw
from autotrade.costs.model import CostModel
from autotrade.toss.client import CANDLE_COLS, CandlePage

DAY = date(2026, 12, 2)      # Wednesday: 09:00-15:30, auction from 15:20
DAY2 = date(2026, 12, 3)
STOCK, ETF = "005930", "069500"
PRODUCTS = {STOCK: "stock", ETF: "etf"}


def t(h, m, s=0, day=DAY):
    return datetime(day.year, day.month, day.day, h, m, s, tzinfo=KST)


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


class FakeClient:
    """Read-only Toss look-alike. `bars[symbol][end] = (o, h, l, c)`; `broken` names methods
    that raise."""

    def __init__(self, clock):
        self.clock = clock
        self.price = {STOCK: 10000, ETF: 10000}
        self.bars: dict[str, dict[datetime, tuple]] = {STOCK: {}, ETF: {}}
        self.limits = {STOCK: (7000, 13000), ETF: (7000, 13000)}
        self.warnings: dict[str, list[str]] = {}
        self.broken: set[str] = set()
        self.volume: dict[str, float] = {}
        self.calls: list[tuple] = []
        for day in (DAY, DAY2):
            for sym in (STOCK, ETF):
                self.flat(sym, t(9, 0, day=day), t(15, 31, day=day), 10000)

    def _call(self, name, *args):
        self.calls.append((name, *args))
        if name in self.broken:
            raise RuntimeError(f"{name} is down")

    def flat(self, symbol, after, until, price):
        end = after + timedelta(minutes=1)
        while end <= until:
            self.bars[symbol][end] = (price, price, price, price)
            end += timedelta(minutes=1)

    def bar(self, symbol, end, o, h, low, c):
        self.bars[symbol][end] = (o, h, low, c)

    def get_prices(self, symbols):
        self._call("prices", tuple(symbols))
        return [{"symbol": s, "lastPrice": str(self.price[s]), "currency": "KRW",
                 "timestamp": self.clock().isoformat()} for s in symbols if s in self.price]

    def get_candles(self, symbol, interval, before=None, count=200, adjusted=True):
        self._call("candles", symbol, before)
        assert interval == "1m"
        ends = sorted(e for e in self.bars.get(symbol, {})
                      if (before is None or e <= before) and e <= self.clock())
        page = ends[-count:]
        rows = [{"timestamp": pd.Timestamp(e), "open": float(self.bars[symbol][e][0]),
                 "high": float(self.bars[symbol][e][1]), "low": float(self.bars[symbol][e][2]),
                 "close": float(self.bars[symbol][e][3]),
                 "volume": float(self.volume.get(symbol, 1.0))} for e in page]
        df = pd.DataFrame(rows, columns=CANDLE_COLS)
        nb = page[0] - timedelta(minutes=1) if len(ends) > len(page) else None
        return CandlePage(df, nb)

    def get_price_limits(self, symbol):
        self._call("limits", symbol)
        lo, up = self.limits[symbol]
        return {"timestamp": self.clock().isoformat(), "lowerLimitPrice": str(lo),
                "upperLimitPrice": str(up), "currency": "KRW"}

    def get_warnings(self, symbol):
        self._call("warnings", symbol)
        return [{"warningType": w} for w in self.warnings.get(symbol, [])]


class Env:
    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.clock = Clock(t(9, 0, 5))
        self.led = Ledger(tmp_path / "ledger.jsonl", clock=self.clock)
        self.mc = replace(load_market_raw("kr"), commission_rate=0.00015)
        self.costs = CostModel(self.mc, lambda s: PRODUCTS[s])
        self.session = KrSession(self.mc)
        self.client = FakeClient(self.clock)
        self.sleeps: list[float] = []
        self.stop_event = threading.Event()
        self.stop_after = 3
        self.n = 0
        self.engine = self.new_engine()

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.clock.now += timedelta(seconds=seconds)
        if len(self.sleeps) >= self.stop_after:
            self.stop_event.set()

    def new_engine(self, acquire=True):
        broker = PaperBroker(self.led, self.costs, self.session, clock=self.clock)
        e = Engine(broker, self.led, self.client, self.session, self.clock, self.sleep,
                   state_path=self.tmp / "engine.json", lock_path=self.tmp / "engine.lock",
                   rates=CostRates.from_market(self.mc, lambda s: PRODUCTS[s]),
                   limits_loader=lambda: Limits())
        if acquire:
            e.acquire()
        return e

    def at(self, h, m, s=0, day=DAY):
        self.clock.now = t(h, m, s, day)
        return self.clock.now

    def step(self, h=None, m=None, s=0, day=DAY):
        if h is not None:
            self.at(h, m, s, day)
        self.engine.step()

    def buy(self, qty=3, order_type="MARKET", price=None, symbol=STOCK) -> Result:
        self.n += 1
        return self.engine.request_buy(symbol, qty, order_type, price, f"tok{self.n}")

    def hold_limit(self, qty=3):
        """Limit buy 10,000 at 09:05, filled by the 09:07 bar (low 9,990); stepped at 09:07:30
        → avg 10,000: take 10,600, stop trigger 9,700 / order 9,650."""
        self.at(9, 5)
        r = self.buy(qty, "LIMIT", 10000)
        assert r.ok, r.message
        self.client.bar(STOCK, t(9, 7), 10000, 10000, 9990, 10000)
        self.step(9, 7, 30)

    @property
    def state(self):
        return self.led.state()

    def incidents(self, kind=None):
        return [i for i in self.state.incidents if kind is None or i.kind == kind]

    def lines(self):
        return [json.loads(x) for x in (self.tmp / "ledger.jsonl").read_text().splitlines()]


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path)
    yield e
    e.engine.release()


def active(state, symbol=STOCK):
    return state.active_protection(symbol)


# --- protection after a fill ------------------------------------------------------------

def test_a_fill_gets_its_oco_within_one_cycle(env):
    env.hold_limit()
    s = env.state
    pos = s.positions[STOCK]
    assert pos.qty == 3 and pos.status == "protected"
    p = active(s)
    assert p.quantity == 3 and p.status == "WATCHING"
    assert (p.first.trigger_price, p.first.order_price) == (10600, 10600)
    assert (p.second.trigger_price, p.second.order_price) == (9700, 9650)
    assert p.expire_date == date(2027, 3, 2)
    assert env.engine.broker.price_limits(STOCK, DAY) == (7000, 13000)
    assert not env.incidents()


def test_a_market_buy_is_protected_in_the_same_call(env):
    env.at(9, 5)
    r = env.buy(2)
    assert r.ok and r.order.status == "FILLED"
    s = env.state
    p = active(s)
    assert p.quantity == 2 and s.positions[STOCK].status == "protected"
    # avg 10,010 (10,000 + 1 tick): take 10,610 (down), stop 9,710 (up)
    assert (p.first.trigger_price, p.second.trigger_price) == (10610, 9710)


def test_a_market_order_uses_a_fresh_price_fetched_just_before(env):
    env.step(9, 4, 50)
    env.client.price[STOCK] = 10100
    env.at(9, 5)
    r = env.buy(1)
    assert r.ok
    assert r.order.filled_amount == 10110          # 10,100 + 1 tick, not the older 10,000
    assert ("prices", (STOCK,)) in env.client.calls


def test_an_add_on_buy_resizes_the_protection(env):
    env.at(9, 5)
    assert env.buy(2).ok
    first = active(env.state).id
    env.at(9, 6)
    assert env.buy(1).ok
    s = env.state
    assert s.protections[first].status == "CANCELED"
    assert active(s).quantity == 3 and s.positions[STOCK].status == "protected"


def test_crash_after_fill_is_protected_on_start(env):
    b = env.engine.broker
    env.at(9, 5)
    b.set_price_limits(STOCK, DAY, lower=7000, upper=13000)
    b.on_price(STOCK, 10000, env.clock())
    b.place(OrderRequest(symbol=STOCK, side="BUY", order_type="MARKET", quantity=2), token="x")
    assert env.state.positions[STOCK].status == "unprotected"
    env.engine.release()                       # the old engine died before protecting
    env.engine = env.new_engine()
    env.step(9, 5, 30)
    assert env.state.positions[STOCK].status == "protected"
    assert not env.incidents()


def test_a_fill_just_before_the_auction_is_protected_during_it(env):
    b = env.engine.broker
    env.at(15, 19, 50)
    b.set_price_limits(STOCK, DAY, lower=7000, upper=13000)
    b.on_price(STOCK, 10000, env.clock())
    b.place(OrderRequest(symbol=STOCK, side="BUY", order_type="MARKET", quantity=1), token="x")
    env.step(15, 20, 10)                       # closing auction: quotes are not stored
    assert env.state.positions[STOCK].status == "protected"


def test_a_protection_close_to_expiry_is_renewed(env):
    b = env.engine.broker
    env.at(9, 5)
    b.set_price_limits(STOCK, DAY, lower=7000, upper=13000)
    b.on_price(STOCK, 10000, env.clock())
    b.place(OrderRequest(symbol=STOCK, side="BUY", order_type="MARKET", quantity=1), token="x")
    old = b.place_conditional(ConditionalRequest(
        symbol=STOCK, quantity=1, client_order_id="short", expire_date=date(2026, 12, 8),
        first=Leg("SELL", 10610, 10610), second=Leg("SELL", 9710, 9660)), current=10000)
    env.step(9, 5, 30)
    s = env.state
    assert s.protections[old.id].status == "CANCELED"
    assert active(s).expire_date == date(2027, 3, 2)


# --- replay ------------------------------------------------------------------------------

def test_asleep_through_a_stop_replays_the_fill_at_the_model_price(env):
    env.hold_limit()
    env.client.bar(STOCK, t(10, 1), 9800, 9800, 9690, 9700)     # stop touched, fills at 9,650
    env.client.flat(STOCK, t(10, 1), t(11, 0), 9000)
    env.client.price[STOCK] = 9000
    env.step(11, 0, 30)                         # nothing stepped since 09:07:30
    s = env.state
    assert STOCK not in s.positions
    sells = [o for o in s.orders.values() if o.side == "SELL"]
    assert len(sells) == 1 and sells[0].filled_amount == 3 * 9650
    fill = [v for v in s.fill_ids.values() if v[0] == sells[0].id][0]
    assert fill[5] == t(10, 1)
    assert not env.incidents()


def test_asleep_through_a_gap_down_leaves_the_stop_unfilled(env):
    env.hold_limit()
    env.client.bar(STOCK, t(10, 1), 9500, 9500, 9400, 9450)     # opens below the stop limit
    env.client.flat(STOCK, t(10, 1), t(11, 0), 9000)
    env.client.price[STOCK] = 9000
    env.step(11, 0, 30)
    s = env.state
    assert s.positions[STOCK].status == "stop_unfilled"
    assert not [o for o in s.orders.values() if o.side == "SELL" and o.filled_quantity]
    assert any("손절 주문 미체결" in a for a in env.engine.status()["alerts"])
    assert not env.incidents()                 # market behaviour, not an incident


def test_take_profit_comes_only_from_bars_so_the_stop_wins_inside_a_minute(env):
    env.hold_limit()
    env.client.price[STOCK] = 10650            # live price above the take trigger
    env.step(10, 5, 30)
    assert active(env.state).status == "WATCHING"
    env.client.bar(STOCK, t(10, 6), 10000, 10650, 9690, 9700)
    env.step(10, 6, 30)
    p = [p for p in env.state.protections.values() if p.symbol == STOCK][0]
    assert p.triggered_leg == "second"


def test_bars_are_used_only_once_complete(env):
    env.hold_limit()
    env.client.bar(STOCK, t(10, 1), 9800, 9800, 9690, 9700)
    env.step(10, 1, 5)                          # the 10:01 bar may still change
    assert active(env.state).status == "WATCHING"
    env.step(10, 1, 30)
    assert active(env.state) is None or active(env.state).status != "WATCHING"


def test_older_bars_are_never_resent(env):
    env.hold_limit()
    env.step(10, 0, 30)
    before = [c for c in env.client.calls if c[0] == "candles"]
    env.step(10, 0, 40)                         # no new complete minute: no fetch
    assert [c for c in env.client.calls if c[0] == "candles"] == before


def test_a_stale_bar_is_recorded_as_a_gap(env):
    env.hold_limit()
    env.engine.broker._last_bar[STOCK] = t(10, 30)   # the broker saw later bars already
    env.step(10, 5, 30)
    gaps = env.incidents("monitoring_gap")
    assert gaps and STOCK in gaps[0].detail


def test_unfetchable_minutes_become_one_gap_incident(env):
    env.hold_limit()
    env.client.broken.add("candles")
    env.step(9, 30)
    assert not env.incidents()
    assert any("1분봉" in a for a in env.engine.status()["alerts"])
    env.step(9, 33, 10)
    gaps = env.incidents("monitoring_gap")
    assert len(gaps) == 1 and STOCK in gaps[0].detail
    env.client.broken.clear()
    env.step(9, 35)
    assert len(env.incidents("monitoring_gap")) == 1
    assert env.engine.coverage(DAY)[STOCK]["gap_minutes"] > 0


def test_missing_minutes_in_a_returned_range_are_a_gap(env):
    env.hold_limit()
    for m in range(10, 16):
        del env.client.bars[STOCK][t(10, m)]
    env.step(10, 20)
    gaps = env.incidents("monitoring_gap")
    assert len(gaps) == 1 and "6" in gaps[0].detail
    cov = env.engine.coverage(DAY)[STOCK]
    assert cov["gap_minutes"] == 6 and cov["bars"] > 0


def test_live_prices_wait_while_bars_are_behind(env):
    env.hold_limit()
    env.client.broken.add("candles")
    env.client.price[STOCK] = 9600              # would trigger the stop
    env.step(9, 31)
    assert active(env.state).status == "WATCHING"


# --- the close ---------------------------------------------------------------------------

def test_end_of_day_waits_for_both_auction_bars_after_1600(env):
    env.hold_limit()
    env.step(9, 10)                             # fresh quotes for the held symbol
    r = env.buy(1, "LIMIT", 9000, symbol=ETF)
    assert r.ok
    env.client.bar(STOCK, t(15, 30), 9800, 9800, 9690, 9700)   # non-NXT auction print
    env.step(15, 45)
    s = env.state
    assert s.orders[r.order.id].status == "PENDING"
    assert active(s).status == "WATCHING"
    env.step(16, 1)
    s = env.state
    assert s.orders[r.order.id].status == "CANCELED" and s.orders[r.order.id].reason == "expired"
    assert STOCK not in s.positions             # stop filled on the 15:30 bar at 9,650
    assert not env.incidents("monitoring_gap")


def test_price_limits_are_set_every_day_and_missing_ones_are_loud(env):
    env.hold_limit()
    env.client.broken.add("limits")
    env.step(9, 1, 30, day=DAY2)
    env.step(9, 2, 30, day=DAY2)
    assert env.engine.broker.price_limits(STOCK, DAY2) is None
    assert any("가격 제한폭" in a for a in env.engine.status()["alerts"])
    errs = [i for i in env.incidents("engine_error") if "가격 제한폭" in i.detail]
    assert len(errs) == 1
    env.client.broken.clear()
    env.step(9, 3, 30, day=DAY2)
    assert env.engine.broker.price_limits(STOCK, DAY2) == (7000, 13000)
    assert not any("가격 제한폭" in a for a in env.engine.status()["alerts"])


# --- out of range, failures, incidents ----------------------------------------------------

def test_out_of_range_registers_nothing_and_sells_nothing(env):
    env.at(9, 5)
    assert env.buy(3, "LIMIT", 10000).ok
    env.client.bar(STOCK, t(9, 7), 10000, 10000, 9990, 10000)
    env.client.price[STOCK] = 9650              # below the stop trigger 9,700
    env.step(9, 7, 30)
    s = env.state
    assert s.positions[STOCK].status == "out_of_range" and active(s) is None
    assert not [o for o in s.orders.values() if o.side == "SELL"]
    q = env.engine.status()["questions"]
    assert [x["symbol"] for x in q] == [STOCK]
    seq = s.seq
    env.step(9, 8, 30)
    assert env.state.seq == seq                 # no retry while outside
    env.client.price[STOCK] = 10000
    env.step(9, 9, 30)
    assert env.state.positions[STOCK].status == "protected"
    assert not env.incidents("unprotected")


def test_answering_sell_to_an_out_of_range_question_sells_at_market(env):
    env.at(9, 5)
    assert env.buy(3, "LIMIT", 10000).ok
    env.client.bar(STOCK, t(9, 7), 10000, 10000, 9990, 10000)
    env.client.price[STOCK] = 9650
    env.step(9, 7, 30)
    r = env.engine.answer_out_of_range(STOCK, sell=True, token="ans")
    assert r.ok
    assert STOCK not in env.state.positions


def test_failed_registration_blocks_buys_then_recovers(env, monkeypatch):
    real = env.engine.broker.place_conditional
    calls = []

    def failing(*a, **k):
        calls.append(1)
        raise BrokerError("invalid-request", "등록 실패")
    monkeypatch.setattr(env.engine.broker, "place_conditional", failing)
    env.at(9, 5)
    assert env.buy(2).ok
    assert env.state.positions[STOCK].status == "protection_failed"
    assert any("보호 매도 등록 실패" in a for a in env.engine.status()["alerts"])
    env.at(9, 5, 10)
    r = env.buy(1, symbol=ETF)
    assert not r.ok and "보호 등록 실패" in r.message
    env.step(9, 5, 20)
    assert len(calls) == 2                      # retried each cycle
    monkeypatch.setattr(env.engine.broker, "place_conditional", real)
    env.step(9, 5, 30)
    assert env.state.positions[STOCK].status == "protected"
    env.at(9, 5, 40)
    assert env.buy(1, symbol=ETF).ok


def test_unprotected_for_more_than_60_seconds_is_one_incident(env, monkeypatch):
    def failing(*a, **k):
        raise BrokerError("invalid-request", "등록 실패")
    monkeypatch.setattr(env.engine.broker, "place_conditional", failing)
    env.at(9, 5)
    assert env.buy(2).ok
    env.step(9, 5, 30)
    assert not env.incidents("unprotected")
    env.step(9, 6, 5)
    assert len(env.incidents("unprotected")) == 1
    env.step(9, 7)
    assert len(env.incidents("unprotected")) == 1


def test_downtime_after_a_fill_counts_as_unprotected(env):
    b = env.engine.broker
    env.at(9, 5)
    b.set_price_limits(STOCK, DAY, lower=7000, upper=13000)
    b.on_price(STOCK, 10000, env.clock())
    b.place(OrderRequest(symbol=STOCK, side="BUY", order_type="MARKET", quantity=2), token="x")
    env.engine.release()
    env.engine = env.new_engine()
    env.step(9, 10)
    assert env.state.positions[STOCK].status == "protected"
    assert len(env.incidents("unprotected")) == 1


def test_a_second_engine_refuses(env):
    other = env.new_engine(acquire=False)
    with pytest.raises(EngineBusy):
        other.acquire()
    r = other.request_buy(STOCK, 1, "MARKET", None, "tok")
    assert not r.ok and r.message == BUSY_MESSAGE
    with pytest.raises(EngineBusy):
        other.step()
    assert other.status()["message"] == BUSY_MESSAGE


def test_an_exception_in_a_cycle_is_an_engine_error_and_the_loop_goes_on(env, monkeypatch):
    env.at(9, 5)
    assert env.buy(2).ok

    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(env.engine.broker, "on_price", boom)
    env.at(9, 6)
    env.engine.run(env.stop_event)
    assert env.sleeps == [10, 10, 10]
    errs = env.incidents("engine_error")
    assert len(errs) == 1 and "boom" in errs[0].detail


def test_a_failing_whole_cycle_is_caught_by_run(env, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("cycle broke")
    monkeypatch.setattr(env.engine, "_cycle", boom)
    env.at(9, 6)
    env.engine.run(env.stop_event)
    assert len(env.sleeps) == 3
    assert len(env.incidents("engine_error")) == 1


def test_the_interval_is_10_s_in_trading_and_60_s_otherwise(env):
    env.at(10, 0)
    assert env.engine.interval() == 10
    env.at(15, 25)
    assert env.engine.interval() == 10
    env.at(20, 0)
    assert env.engine.interval() == 60


# --- user requests -----------------------------------------------------------------------

def test_a_manual_sell_cancels_the_protection_first_then_protects_the_rest(env):
    env.at(9, 5)
    assert env.buy(3).ok
    env.at(9, 6)
    r = env.engine.request_sell(STOCK, 1, "MARKET", None, "sell1")
    assert r.ok, r.message
    lines = env.lines()
    canceled = [i for i, x in enumerate(lines) if x["type"] == "protection_canceled"]
    sold = [i for i, x in enumerate(lines)
            if x["type"] == "order_created" and x["side"] == "SELL"]
    assert canceled and sold and canceled[0] < sold[0]
    s = env.state
    assert active(s).quantity == 2 and s.positions[STOCK].status == "protected"


def test_a_limit_sell_leaves_the_rest_protected_and_is_not_an_incident(env):
    env.at(9, 5)
    assert env.buy(3).ok
    env.at(9, 6)
    r = env.engine.request_sell(STOCK, 1, "LIMIT", 10500, "sell1")
    assert r.ok, r.message
    s = env.state
    assert active(s).quantity == 2
    env.step(9, 9)
    assert not env.incidents("unprotected")


def test_a_refused_sell_restores_the_protection(env):
    env.at(9, 5)
    assert env.buy(3).ok
    env.at(9, 6)
    r = env.engine.request_sell(STOCK, 1, "LIMIT", 10505, "sell1")   # off tick
    assert not r.ok
    s = env.state
    assert active(s).quantity == 3 and s.positions[STOCK].status == "protected"


def test_emergency_stop_cancels_buys_and_keeps_protective_sells(env):
    env.at(9, 5)
    assert env.buy(2).ok
    env.at(9, 6)
    r = env.buy(1, "LIMIT", 9000, symbol=ETF)
    assert r.ok
    res = env.engine.emergency_stop("테스트")
    assert res.ok
    s = env.state
    assert s.orders[r.order.id].status == "CANCELED"
    assert active(s).status == "WATCHING"
    assert control.stop_active()
    env.at(9, 7)
    assert not env.buy(1, symbol=ETF).ok


def test_cancel_order(env):
    env.at(9, 5)
    r = env.buy(1, "LIMIT", 9000)
    res = env.engine.cancel_order(r.order.id)
    assert res.ok and env.state.orders[r.order.id].status == "CANCELED"
    assert not env.engine.cancel_order("paper-999").ok


def test_unreadable_warnings_refuse_a_buy(env):
    env.client.broken.add("warnings")
    env.at(9, 5)
    r = env.buy(1)
    assert not r.ok and "유의" in r.message
    assert not env.state.orders


@pytest.mark.parametrize("code", ["VI_STATIC", "OVERHEATED", "INVESTMENT_RISK",
                                  "LIQUIDATION_TRADING", "INVESTMENT_WARNING", "SOMETHING_NEW"])
def test_warnings_refuse_a_buy(env, code):
    env.client.warnings[STOCK] = [code]
    env.at(9, 5)
    r = env.buy(1)
    assert not r.ok
    assert not env.state.orders


def test_limits_refuse_a_buy(env):
    env.at(9, 5)
    r = env.buy(6, "LIMIT", 10000)               # 60,000 > per order 50,000
    assert not r.ok and "1회 매수 한도" in r.message


# --- reconcile and coverage -----------------------------------------------------------------

def test_reconcile_records_a_mismatch(env, monkeypatch):
    env.at(9, 5)
    assert env.buy(2).ok
    from autotrade.app.paper import engine as engine_mod
    monkeypatch.setattr(engine_mod, "mismatches", lambda state: ["테스트 불일치"])
    env.engine.release()
    env.engine = env.new_engine()
    env.step(9, 5, 30)
    env.step(9, 5, 40)
    m = env.incidents("reconcile_mismatch")
    assert len(m) == 1 and "테스트 불일치" in m[0].detail


def test_mismatches_of_a_clean_state_are_empty(env):
    from autotrade.app.paper.engine import mismatches
    env.at(9, 5)
    assert env.buy(2).ok
    assert mismatches(env.state) == []


def test_coverage_and_state_survive_a_restart(env):
    env.hold_limit()
    env.step(10, 0, 30)
    cov = env.engine.coverage(DAY)[STOCK]
    assert cov["bars"] >= 50 and cov["gap_minutes"] == 0
    env.engine.release()
    env.engine = env.new_engine()
    calls = len([c for c in env.client.calls if c[0] == "candles"])
    env.step(10, 1, 30)
    new = [c for c in env.client.calls if c[0] == "candles"][calls:]
    assert new and all(c[2] >= t(10, 1) for c in new)
    assert env.engine.coverage(DAY)[STOCK]["bars"] == cov["bars"] + 1      # 10:01 (10:00 was final at 10:00:30)


def test_status_shows_the_notes(env):
    st = env.engine.status()
    assert st["running"] is True
    assert any("Mac과 앱이 켜져 있을 때만" in n for n in st["notes"])


def test_a_sell_outside_trading_hours_leaves_the_protection_alone(env):
    env.at(9, 5)
    assert env.buy(2).ok
    pid = active(env.state).id
    env.at(15, 25)
    r = env.engine.request_sell(STOCK, 1, "MARKET", None, "late")
    assert not r.ok and r.code == "order-hours-closed"
    assert active(env.state).id == pid


def test_warning_refusals_name_the_warning_in_korean(env):
    env.client.warnings[STOCK] = ["VI_DYNAMIC", "OVERHEATED"]
    env.at(9, 5)
    r = env.buy(1)
    assert "변동성완화장치" in r.message and "단기과열" in r.message
    assert "VI_DYNAMIC" not in r.message


def test_stored_day_limits_are_pruned_after_30_days(env):
    env.engine.file.set_limits(STOCK, date(2026, 10, 1), 7000, 13000)
    env.step(9, 1)
    assert env.engine.file.limits(STOCK, date(2026, 10, 1)) is None


# --- `lab app run` -------------------------------------------------------------------------

def test_app_run_starts_one_engine_and_a_second_reports_busy(monkeypatch):
    from autotrade import cli as cli_mod
    from autotrade import config as config_mod
    from autotrade.data import store

    meta = pd.DataFrame({"product": ["stock"], "delisted": [None]}, index=[STOCK])
    monkeypatch.setattr(store, "load_meta", lambda market: meta)
    monkeypatch.setattr(config_mod, "load_market",
                        lambda m: replace(load_market_raw("kr"), commission_rate=0.00015))
    client = FakeClient(Clock(datetime.now(KST)))
    engine, note, stop, thread = cli_mod._start_paper_engine(client)
    try:
        assert note is None and engine.running and thread.is_alive()
        other, why, stop2, thread2 = cli_mod._start_paper_engine(client)
        assert other is None and why == BUSY_MESSAGE and thread2 is None
    finally:
        stop.set()
        thread.join(timeout=10)
        engine.release()
    assert not thread.is_alive()


def test_app_run_without_market_setup_serves_without_an_engine(monkeypatch):
    from autotrade import cli as cli_mod
    from autotrade.data import store

    def missing(market):
        raise FileNotFoundError("no meta")
    monkeypatch.setattr(store, "load_meta", missing)
    engine, note, stop, thread = cli_mod._start_paper_engine(FakeClient(Clock(t(9, 0))))
    assert engine is None and thread is None and "매매 엔진을 시작하지 못했습니다" in note


# --- fix round 1 (review) ---------------------------------------------------------------

def test_a_late_published_last_bar_is_waited_for_not_skipped(env):
    env.hold_limit()
    env.step(10, 4, 30)
    del env.client.bars[STOCK][t(10, 5)]          # the feed is late with the 10:05 bar
    env.client.price[STOCK] = 9900
    env.step(10, 5, 25)
    assert not env.incidents("monitoring_gap")
    assert env.engine.file.cursor(STOCK) == t(10, 4)
    env.client.bar(STOCK, t(10, 5), 9800, 9800, 9690, 9700)    # published 15 s later
    env.step(10, 5, 40)
    assert STOCK not in env.state.positions       # the stop in that minute filled at 9,650
    assert not env.incidents("monitoring_gap")


def test_live_prices_stay_off_while_the_last_bar_is_late(env):
    env.hold_limit()
    env.step(10, 4, 30)
    del env.client.bars[STOCK][t(10, 5)]
    env.client.price[STOCK] = 9600               # would trigger the stop live
    env.step(10, 5, 25)
    assert active(env.state).status == "WATCHING"


def test_a_last_bar_that_never_comes_becomes_a_gap_after_three_minutes(env):
    env.hold_limit()
    env.step(10, 4, 30)
    for m in range(5, 30):                        # the feed stalls from 10:05
        del env.client.bars[STOCK][t(10, m)]
    env.step(10, 7, 50)
    assert not env.incidents("monitoring_gap")    # 10:05 is not 3 minutes old yet
    env.step(10, 8, 10)
    gaps = env.incidents("monitoring_gap")
    assert len(gaps) == 1 and "10:05" in gaps[0].detail
    assert env.engine.file.cursor(STOCK) == t(10, 7)   # a stalled feed: gapped to the target


def test_a_hole_before_a_later_bar_is_a_gap_at_once(env):
    env.hold_limit()
    env.step(10, 3, 30)                           # no live price inside 10:04:00-10:04:59
    del env.client.bars[STOCK][t(10, 5)]
    env.step(10, 7, 30)                           # 10:06 and 10:07 came, 10:05 never will
    gaps = env.incidents("monitoring_gap")
    assert len(gaps) == 1 and "10:05" in gaps[0].detail


def test_a_halted_symbol_is_one_gap_incident_per_outage(env):
    env.hold_limit()
    env.step(10, 0, 30)
    for k in [k for k in env.client.bars[STOCK] if k > t(10, 0) and k.date() == DAY]:
        del env.client.bars[STOCK][k]
    now = t(10, 0, 40)
    while now < t(10, 20, 40):
        now += timedelta(seconds=10)
        env.clock.now = now
        env.engine.step()
    assert len(env.incidents("monitoring_gap")) == 1
    assert env.engine.coverage(DAY)[STOCK]["gap_minutes"] >= 15


def test_a_fetch_failing_for_30_minutes_is_one_gap_incident(env):
    env.hold_limit()
    env.client.broken.add("candles")
    now = t(9, 8)
    while now < t(9, 38):
        now += timedelta(seconds=10)
        env.clock.now = now
        env.engine.step()
    assert len(env.incidents("monitoring_gap")) == 1
    env.client.broken.clear()
    env.step(9, 40)
    del env.client.bars[STOCK][t(9, 45)]             # a new outage after bars came back
    env.step(9, 50)
    assert len(env.incidents("monitoring_gap")) == 2


def test_a_gap_on_a_new_day_is_a_new_incident(env):
    env.hold_limit()
    env.client.broken.add("candles")
    env.step(9, 30)
    env.step(9, 34)
    env.step(9, 30, day=DAY2)
    env.step(9, 34, day=DAY2)
    days = {i.at.date() for i in env.incidents("monitoring_gap")}
    assert days == {DAY, DAY2}


def test_a_crash_in_the_middle_of_a_replay_resumes_without_skipping(env, monkeypatch):
    env.hold_limit()
    env.client.bar(STOCK, t(10, 31), 9800, 9800, 9690, 9700)
    b = env.engine.broker
    real = b.on_bar

    def boom(sym, bar, kind=None):
        if bar.end == t(10, 20):
            raise RuntimeError("crash mid replay")
        return real(sym, bar, kind)
    monkeypatch.setattr(b, "on_bar", boom)
    env.step(11, 0, 30)
    assert env.engine.file.cursor(STOCK) == t(10, 19)
    env.engine.release()
    env.engine = env.new_engine()
    env.step(11, 0, 40)
    assert STOCK not in env.state.positions
    assert not env.incidents("monitoring_gap")


def test_the_unprotected_clock_starts_when_protection_was_lost(env):
    """Ruling: after an unfilled triggered stop expires, the position counts as unprotected
    from the expiry (nothing protects it then)."""
    env.hold_limit()
    env.step(10, 0, 30)
    env.client.bar(STOCK, t(14, 1), 9500, 9500, 9400, 9450)     # below the stop limit
    env.client.flat(STOCK, t(14, 1), t(15, 31), 9400)
    env.client.flat(STOCK, t(9, 0, day=DAY2), t(15, 31, day=DAY2), 9400)
    env.client.price[STOCK] = 9400
    env.step(9, 0, 30, day=DAY2)
    s = env.state
    assert s.positions[STOCK].status == "out_of_range"
    assert not env.incidents("unprotected")       # 30 s of trading since the expiry
    assert len([i for i in s.incidents if i.kind == "unprotected"]) == 0


def test_the_unprotected_clock_counts_trading_time_after_the_expiry(env):
    env.hold_limit()
    env.step(10, 0, 30)
    env.client.bar(STOCK, t(14, 1), 9500, 9500, 9400, 9450)
    env.client.flat(STOCK, t(14, 1), t(15, 31), 9400)
    env.client.flat(STOCK, t(9, 0, day=DAY2), t(15, 31, day=DAY2), 9400)
    env.client.price[STOCK] = 9400
    env.step(10, 0, 30, day=DAY2)
    u = env.incidents("unprotected")
    assert len(u) == 1 and "12-02 15:30" in u[0].detail and "3630초" in u[0].detail


def test_a_failed_reprotect_after_a_manual_sell_is_an_incident(env, monkeypatch):
    env.hold_limit()
    env.step(10, 0, 30)

    def failing(*a, **k):
        raise BrokerError("invalid-request", "등록 실패")
    monkeypatch.setattr(env.engine.broker, "place_conditional", failing)
    assert env.engine.request_sell(STOCK, 1, "MARKET", None, "tokS").ok
    env.step(10, 1, 20)
    assert not env.incidents("unprotected")
    env.step(10, 1, 40)
    assert len(env.incidents("unprotected")) == 1


def test_a_full_limit_sell_is_not_reported_as_waiting_for_protection(env):
    env.hold_limit()
    env.step(10, 0, 30)
    assert env.engine.request_sell(STOCK, 3, "LIMIT", 10500, "tokS").ok
    alerts = env.engine.status()["alerts"]
    assert not any("다시 겁니다" in a for a in alerts)
    assert any("매도 주문" in a and STOCK in a for a in alerts)
    env.step(10, 5, 30)
    assert not env.incidents("unprotected")


def test_a_market_buy_above_the_take_trigger_says_why(env):
    env.hold_limit()
    env.client.price[STOCK] = 10700
    env.step(10, 0, 30)
    r = env.buy(1, symbol=STOCK)
    assert not r.ok and "익절" in r.message and "지정가" in r.message


def test_a_cycle_error_is_recorded_again_after_a_good_cycle(env, monkeypatch):
    env.hold_limit()
    calls = {"n": 0}
    real = env.engine.file.save

    def save():
        calls["n"] += 1
        if calls["n"] in (1, 4):          # 2 is the save after the failed cycle
            raise OSError("disk full")
        real()
    monkeypatch.setattr(env.engine.file, "save", save)
    env.stop_after = 4
    env.engine.run(env.stop_event)
    assert len(env.incidents("engine_error")) == 2
    assert not any("엔진 오류" in a for a in env.engine.status()["alerts"])


def test_a_failing_sleep_does_not_end_the_loop(env, monkeypatch):
    n = {"calls": 0}

    def bad_interval():
        n["calls"] += 1
        if n["calls"] == 1:
            raise RuntimeError("clock broke")
        return 10
    monkeypatch.setattr(env.engine, "interval", bad_interval)
    env.engine.run(env.stop_event)
    assert len(env.sleeps) == 3
    assert any("clock broke" in i.detail for i in env.incidents("engine_error"))


def test_status_does_not_wait_for_a_running_cycle(env):
    env.hold_limit()
    env.step(10, 0, 30)
    held, done = threading.Event(), threading.Event()

    def hold():
        with env.engine._lock:
            held.set()
            done.wait(5)
    th = threading.Thread(target=hold)
    th.start()
    held.wait(5)
    try:
        box = []
        reader = threading.Thread(target=lambda: box.append(env.engine.status()))
        reader.start()
        reader.join(2)
        assert box, "status() blocked behind the engine lock"
        assert box[0]["coverage_today"][STOCK]["bars"] > 0
    finally:
        done.set()
        th.join()


def test_missing_limits_are_asked_once_per_day_not_per_bar(env):
    env.hold_limit()
    env.client.broken.add("limits")
    env.step(9, 1, 30, day=DAY2)
    env.calls_before = len(env.client.calls)
    env.client.calls.clear()
    env.step(10, 0, 30, day=DAY2)                 # 59 bars of today replayed
    assert len([c for c in env.client.calls if c[0] == "limits"]) <= 2


def test_reconcile_runs_again_after_a_pause(env, monkeypatch):
    from autotrade.app.paper import engine as engine_mod
    env.at(9, 5)
    assert env.buy(2).ok
    env.step(9, 5, 30)
    monkeypatch.setattr(engine_mod, "mismatches", lambda state: ["깨어난 뒤 불일치"])
    env.step(9, 5, 40)
    assert not env.incidents("reconcile_mismatch")
    env.step(9, 30)                               # resumed after a 24-minute pause
    assert len(env.incidents("reconcile_mismatch")) == 1


def test_a_symbol_missing_from_the_price_answer_is_an_alert(env):
    env.hold_limit()
    del env.client.price[STOCK]
    env.step(10, 0, 30)
    assert any(STOCK in a and "현재가" in a for a in env.engine.status()["alerts"])


# --- fix round 2 (re-review) ----------------------------------------------------------------

def run_steps(env, start, end, every=60):
    now = start
    while now <= end:
        env.clock.now = now
        env.engine.step()
        now += timedelta(seconds=every)


def stall(env, after):
    for k in [k for k in env.client.bars[STOCK] if k > after]:
        del env.client.bars[STOCK][k]


def test_a_stalled_feed_falls_back_to_live_prices_so_the_stop_still_triggers(env):
    env.hold_limit()
    env.step(10, 0, 30)
    stall(env, t(10, 0))                       # the feed answers, but nothing new comes
    run_steps(env, t(10, 0, 40), t(10, 9, 50), every=10)
    env.client.price[STOCK] = 9600             # live price under the stop trigger 9,700
    run_steps(env, t(10, 10), t(10, 12), every=10)
    s = env.state
    assert s.positions[STOCK].status == "stop_unfilled"     # 9,600 < limit 9,650
    assert env.engine.coverage(DAY)[STOCK]["live"] > 0
    assert len(env.incidents("monitoring_gap")) == 1


def test_a_manual_sell_works_while_the_feed_is_stalled(env):
    env.hold_limit()
    env.step(10, 0, 30)
    stall(env, t(10, 0))
    run_steps(env, t(10, 0, 40), t(10, 10), every=10)
    r = env.engine.request_sell(STOCK, 3, "MARKET", None, "tokS")
    assert r.ok, r.message
    assert STOCK not in env.state.positions


def test_an_expired_own_sell_does_not_count_its_open_time_as_unprotected(env):
    env.hold_limit()
    env.step(10, 0, 30)
    assert env.engine.request_sell(STOCK, 3, "LIMIT", 10500, "tokS").ok
    run_steps(env, t(10, 1, 30), t(16, 5, 30), every=300)
    s = env.state
    assert s.positions[STOCK].status == "protected"          # re-protected after the close
    assert not env.incidents("unprotected")


def test_the_clock_restarts_when_out_of_range_turns_into_a_refusal(env, monkeypatch):
    env.hold_limit()
    env.step(10, 0, 30)
    env.client.price[STOCK] = 9650
    env.client.flat(STOCK, t(10, 0), t(15, 31), 9650)
    assert env.engine.request_sell(STOCK, 1, "MARKET", None, "tokS").ok
    assert env.state.positions[STOCK].status == "out_of_range"
    run_steps(env, t(10, 1, 30), t(12, 59, 30), every=600)
    env.client.price[STOCK] = 10000
    env.client.flat(STOCK, t(12, 50), t(15, 31), 10000)

    def failing(*a, **k):
        raise BrokerError("invalid-request", "x")
    monkeypatch.setattr(env.engine.broker, "place_conditional", failing)
    env.step(13, 0, 30)
    assert env.state.positions[STOCK].status == "protection_failed"
    assert not env.incidents("unprotected")
    env.step(13, 1, 40)
    assert len(env.incidents("unprotected")) == 1


def test_gap_episodes_of_symbols_no_longer_watched_are_dropped(env):
    env.hold_limit()
    env.step(10, 0, 30)
    stall(env, t(10, 0))
    run_steps(env, t(10, 0, 40), t(10, 5), every=10)
    assert STOCK in env.engine.file.data["gap_open"]
    assert env.engine.request_sell(STOCK, 3, "MARKET", None, "tokS").ok
    env.step(10, 5, 10)
    assert STOCK not in env.engine.file.data["gap_open"]


def test_a_limit_buy_above_the_take_trigger_is_accepted_and_reprotected(env):
    env.hold_limit()
    env.client.price[STOCK] = 10700
    env.step(10, 0, 30)
    r = env.buy(1, "LIMIT", 10700, symbol=STOCK)
    assert r.ok, r.message
    env.client.bar(STOCK, t(10, 2), 10700, 10700, 10650, 10700)   # fills the buy
    env.client.flat(STOCK, t(10, 2), t(10, 5), 10700)
    env.step(10, 2, 30)
    s = env.state
    assert s.orders[r.order.id].status == "FILLED"
    assert s.positions[STOCK].qty == 4 and s.positions[STOCK].status == "protected"
    assert active(s).quantity == 4


def test_an_engine_file_from_before_gap_episodes_still_works(env):
    env.hold_limit()
    env.step(10, 0, 30)
    env.engine.file.data.pop("gap_open")
    env.engine.file.save()
    env.engine.release()
    env.engine = env.new_engine()
    for k in [k for k in env.client.bars[STOCK] if t(10, 1) <= k <= t(10, 8)]:
        del env.client.bars[STOCK][k]
    env.step(10, 10, 30)
    assert env.incidents("monitoring_gap") and not env.incidents("engine_error")


# --- fix round 3 (re-review) ----------------------------------------------------------------

def test_a_late_first_bar_of_the_next_session_is_waited_for(env):
    env.hold_limit()
    run_steps(env, t(10, 0, 30), t(16, 40, 30), every=600)
    n0 = len(env.incidents("monitoring_gap"))
    del env.client.bars[STOCK][t(9, 1, day=DAY2)]          # late, not missing
    env.client.price[STOCK] = 9600                         # would trigger the stop live
    env.step(9, 1, 25, day=DAY2)
    assert len(env.incidents("monitoring_gap")) == n0
    assert active(env.state).status == "WATCHING", "live price applied before a late bar"
    env.client.bar(STOCK, t(9, 1, day=DAY2), 10000, 10000, 10000, 10000)
    env.step(9, 1, 40, day=DAY2)
    assert len(env.incidents("monitoring_gap")) == n0
    assert env.engine.file.cursor(STOCK) == t(9, 1, day=DAY2)


def test_a_late_first_bar_after_a_weekend_is_waited_for(env):
    fri, mon = date(2026, 12, 4), date(2026, 12, 7)
    for day in (fri, mon):
        env.client.flat(STOCK, t(9, 0, day=day), t(15, 31, day=day), 10000)
    env.hold_limit()
    run_steps(env, t(16, 40, 30), t(16, 40, 30))
    for day in (DAY2, fri):
        run_steps(env, t(10, 0, day=day), t(16, 40, day=day), every=1800)
    n0 = len(env.incidents("monitoring_gap"))
    del env.client.bars[STOCK][t(9, 1, day=mon)]
    env.client.price[STOCK] = 9600
    env.step(9, 1, 25, day=mon)
    assert len(env.incidents("monitoring_gap")) == n0
    assert active(env.state).status == "WATCHING"


def test_a_late_bar_is_still_waited_for_within_the_session(env):
    env.hold_limit()
    env.step(10, 4, 30)
    del env.client.bars[STOCK][t(10, 5)]
    env.client.price[STOCK] = 9600
    env.step(10, 5, 25)
    assert not env.incidents("monitoring_gap")
    assert active(env.state).status == "WATCHING"


def test_flapping_between_out_of_range_and_refused_still_counts(env, monkeypatch):
    env.hold_limit()
    env.step(10, 0, 30)
    env.client.price[STOCK] = 9650
    env.client.flat(STOCK, t(10, 0), t(15, 31), 9650)
    assert env.engine.request_sell(STOCK, 1, "MARKET", None, "tokS").ok
    assert env.state.positions[STOCK].status == "out_of_range"

    def failing(*a, **k):
        raise BrokerError("invalid-request", "x")
    monkeypatch.setattr(env.engine.broker, "place_conditional", failing)
    now = t(10, 1)
    seen = set()
    for i in range(60):                     # 10 minutes, the quote toggles every cycle
        env.client.price[STOCK] = 10000 if i % 2 == 0 else 9650
        env.clock.now = now
        env.engine.step()
        seen.add(env.state.positions[STOCK].status)
        now += timedelta(seconds=10)
    assert seen == {"out_of_range", "protection_failed"}
    assert len(env.incidents("unprotected")) == 1


def test_selling_an_out_of_range_position_sells_the_protected_shares_too(env):
    env.at(9, 5)
    assert env.buy(2).ok
    b = env.engine.broker
    env.at(9, 6)
    b.on_price(STOCK, 10000, env.clock())
    b.place(OrderRequest(symbol=STOCK, side="BUY", order_type="MARKET", quantity=1), token="add")
    env.client.price[STOCK] = 9000                 # below the new stop trigger: not re-sized
    env.client.flat(STOCK, t(9, 5), t(9, 10), 10000)
    env.engine._protect(STOCK) if env.engine._fetch_quote(STOCK) else None
    assert env.state.positions[STOCK].status == "out_of_range"
    assert env.state.active_protection(STOCK).quantity == 2
    r = env.engine.answer_out_of_range(STOCK, True, "sell-all")
    assert r.ok, r.message
    assert STOCK not in env.state.positions


# --- what the report reads ---------------------------------------------------------------

def test_coverage_counts_continuous_minutes_once(env):
    env.step(8, 59, 30)
    env.step(9, 0, 5)
    env.step(9, 0, 15)
    env.step(9, 1, 5)
    env.step(15, 20, 5)                         # the auction is not continuous trading
    assert env.engine.coverage(DAY)["_engine"]["session_minutes"] == 2


def test_coverage_marks_every_day_an_error_happens(env, monkeypatch):
    """The ledger records a repeating error once; the day's record marks it on each day."""
    env.hold_limit()

    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(env.engine, "_protect", boom)
    env.step(9, 10)
    env.step(9, 10, day=DAY2)
    assert env.engine.coverage(DAY)["_engine"]["errors"] >= 1
    assert env.engine.coverage(DAY2)["_engine"]["errors"] >= 1
    assert len([i for i in env.incidents("engine_error") if "boom" in i.detail]) == 1


def test_the_error_of_a_failed_cycle_is_saved(env, monkeypatch):
    """The cycle never reaches its own save: the day's error count must still be on disk."""
    def boom():
        raise RuntimeError("boom")
    monkeypatch.setattr(env.engine, "_cycle", boom)
    env.at(9, 5)
    env.stop_after = 1
    env.engine.run(env.stop_event)
    saved = json.loads((env.tmp / "engine.json").read_text())
    assert saved["days"][DAY.isoformat()]["_engine"]["errors"] == 1


# --- a minute without a trade, watched with live prices ---------------------------------

def _hole_at_10_30(env):
    """The 10:30 bar (10:29:00-10:29:59) has no trade: the bars on both sides exist."""
    env.hold_limit()
    del env.client.bars[STOCK][t(10, 30)]


def test_a_minute_without_a_trade_but_with_live_prices_is_not_a_gap(env):
    _hole_at_10_30(env)
    seen = []
    orig = env.engine.broker.on_price
    env.engine.broker.on_price = lambda s, p, at: (seen.append(at), orig(s, p, at))[1]
    run_steps(env, t(9, 8), t(10, 40), every=10)
    assert [a for a in seen if t(10, 29) <= a < t(10, 30)]       # live during the hole
    assert not env.incidents("monitoring_gap")
    cov = env.engine.coverage(DAY)[STOCK]
    assert cov["gap_minutes"] == 0 and cov["no_trade_minutes"] == 1


def test_a_minute_without_a_trade_and_without_live_prices_is_a_gap(env):
    _hole_at_10_30(env)
    run_steps(env, t(9, 8), t(10, 28, 50), every=10)
    del env.client.price[STOCK]                  # no live price during 10:29
    run_steps(env, t(10, 29), t(10, 29, 50), every=10)
    env.client.price[STOCK] = 10000
    run_steps(env, t(10, 30), t(10, 40), every=10)
    gaps = env.incidents("monitoring_gap")
    assert len(gaps) == 1 and "10:30" in gaps[0].detail
    cov = env.engine.coverage(DAY)[STOCK]
    assert cov["gap_minutes"] == 1 and cov.get("no_trade_minutes", 0) == 0


def test_live_minutes_survive_a_restart(env):
    _hole_at_10_30(env)
    run_steps(env, t(9, 8), t(10, 30, 10), every=10)
    env.engine.release()
    env.engine = env.new_engine()                # restarted before the hole is judged
    run_steps(env, t(10, 31, 30), t(10, 40), every=10)
    assert not env.incidents("monitoring_gap")
    assert env.engine.coverage(DAY)[STOCK]["no_trade_minutes"] == 1


def test_a_restart_never_turns_a_gap_into_an_evaluated_minute(env):
    """Without a stored live minute (only the day's live counter), the hole stays a gap."""
    _hole_at_10_30(env)
    run_steps(env, t(9, 8), t(10, 30, 10), every=10)
    env.engine.release()
    saved = json.loads((env.tmp / "engine.json").read_text())
    saved.pop("live_minutes", None)
    (env.tmp / "engine.json").write_text(json.dumps(saved))
    env.engine = env.new_engine()
    run_steps(env, t(10, 31, 30), t(10, 40), every=10)
    assert len(env.incidents("monitoring_gap")) == 1


def test_alerts_name_the_stock(tmp_path):
    env = Env(tmp_path)
    env.engine.release()
    broker = PaperBroker(env.led, env.costs, env.session, clock=env.clock)
    env.engine = Engine(broker, env.led, env.client, env.session, env.clock, env.sleep,
                        state_path=tmp_path / "engine.json", lock_path=tmp_path / "engine.lock",
                        rates=CostRates.from_market(env.mc, lambda s: PRODUCTS[s]),
                        limits_loader=lambda: Limits(),
                        names=lambda s: {STOCK: "삼성전자"}.get(s))
    env.engine.acquire()
    env.hold_limit()
    del env.client.price[STOCK]
    env.step(9, 8)
    alerts = env.engine.status()["alerts"]
    assert any(a.startswith("삼성전자 (005930) 현재가") for a in alerts), alerts
    env.engine.release()


def test_alerts_fall_back_to_the_code(env):
    env.hold_limit()
    del env.client.price[STOCK]
    env.step(9, 8)
    assert any(a.startswith("005930 현재가") for a in env.engine.status()["alerts"])


def test_two_quiet_minutes_in_a_row_with_live_prices_are_not_a_gap(env):
    env.hold_limit()
    del env.client.bars[STOCK][t(10, 30)]
    del env.client.bars[STOCK][t(10, 31)]
    run_steps(env, t(9, 8), t(10, 40), every=10)
    assert not env.incidents("monitoring_gap")
    assert env.engine.coverage(DAY)[STOCK]["no_trade_minutes"] == 2


def test_a_sell_that_cannot_work_leaves_the_protection_alone(env):
    env.hold_limit()
    env.step(10, 0, 30)
    before = env.engine.ledger.state().active_protection(STOCK)
    assert before is not None
    r = env.engine.request_sell(STOCK, 99, "MARKET", None, "tokBig")      # more than it holds
    assert not r.ok
    after = env.engine.ledger.state().active_protection(STOCK)
    assert after is not None and after.id == before.id and after.status == "WATCHING"
