"""PaperBroker: Toss-like order refusals and the pinned paper fill model (never better than
live). One test per bullet of the fill model at least; the ledger is the real one in tmp."""
from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal

import pytest

from autotrade.app.paper import control
from autotrade.app.paper import ledger as ledger_mod
from autotrade.app.paper.broker import Bar, Broker, BrokerError, PaperBroker, StaleBar
from autotrade.app.paper.ledger import KST, Ledger
from autotrade.app.paper.limits import STATUS_LABELS
from autotrade.app.paper.market import KrSession
from autotrade.app.paper.types import ConditionalRequest, Leg, OrderRequest
from autotrade.config import load_market_raw
from autotrade.costs.model import CostModel

DAY = date(2026, 12, 2)      # Wednesday, a KRX session (09:00-15:30, auction from 15:20)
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


class Env:
    def __init__(self, tmp_path, commission=0.00015):
        self.clock = Clock(t(9, 0, 5))
        self.led = Ledger(tmp_path / "ledger.jsonl", clock=self.clock)
        mc = load_market_raw("kr")
        self.costs = CostModel(replace(mc, commission_rate=commission),
                               lambda s: PRODUCTS[s])
        self.session = KrSession(mc)
        self.broker = self.new_broker()
        self.n = 0

    def new_broker(self):
        b = PaperBroker(self.led, self.costs, self.session, clock=self.clock)
        for day in (DAY, DAY2):
            for sym in (STOCK, ETF):
                b.set_price_limits(sym, day, lower=7000, upper=13000)
        return b

    def at(self, when):
        self.clock.now = when
        return when

    def place(self, side, qty, price=None, symbol=STOCK, when=None, **kw):
        if when is not None:
            self.at(when)
        self.n += 1
        req = OrderRequest(symbol=symbol, side=side, order_type="LIMIT" if price else "MARKET",
                           quantity=qty, price=price)
        return self.broker.place(req, token=f"tok{self.n}", **kw)

    def price(self, price, when, symbol=STOCK):
        return self.broker.on_price(symbol, price, self.at(when))

    def bar(self, end, o, h, low, c, symbol=STOCK, kind=None):
        self.at(max(self.clock.now, end))
        return self.broker.on_bar(symbol, Bar(end, o, h, low, c), kind)

    def hold(self, qty=3, price=10000, symbol=STOCK, protect=True):
        """Limit buy at 09:05, filled by a 09:05:20 price below it; OCO at 09:05:30
        (stock avg 10,000: take 10,600, stop trigger 9,700 / order 9,650)."""
        o = self.place("BUY", qty, price, symbol=symbol, when=t(9, 5))
        self.price(price - 10, t(9, 5, 20), symbol=symbol)
        assert self.state.orders[o.id].status == "FILLED"
        if protect:
            return self.protect(qty, symbol=symbol)
        return o

    def protect(self, qty, symbol=STOCK, take=10600, stop=9700, stop_price=9650, current=10000,
                when=None):
        self.at(when or max(self.clock.now, t(9, 5, 30)))
        self.n += 1
        req = ConditionalRequest(symbol=symbol, quantity=qty, client_order_id=f"oco{self.n}",
                                 expire_date=date(2027, 3, 2),
                                 first=Leg("SELL", take, take),
                                 second=Leg("SELL", stop, stop_price))
        return self.broker.place_conditional(req, current=current)

    @property
    def state(self):
        return self.led.state()

    def position(self, symbol=STOCK):
        return self.state.positions.get(symbol)

    def protection(self, pid):
        return self.state.protections[pid]


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def fills(state, order_id):
    return [(k, v) for k, v in state.fill_ids.items() if v[0] == order_id]


# --- interface -------------------------------------------------------------------------

def test_paper_broker_is_a_broker(env):
    assert isinstance(env.broker, Broker)


# --- market orders: fill at once at current ± slippage ticks --------------------------

def test_market_buy_fills_at_once_at_quote_plus_one_tick_across_the_band(env):
    env.broker.set_price_limits(STOCK, DAY, lower=14000, upper=26000)
    env.price(19990, t(9, 4, 50))
    o = env.place("BUY", 2, when=t(9, 5))
    s = env.state
    assert s.orders[o.id].status == "FILLED"
    (fid, key), = fills(s, o.id)
    assert key[2] == 20000              # 19,990 + one tick (10) = 20,000
    assert key[5] == t(9, 5)
    assert s.positions[STOCK].qty == 2


def test_market_sell_fills_at_quote_minus_one_tick(env):
    env.hold(qty=2, protect=False)
    env.price(20000, t(9, 6))
    o = env.place("SELL", 2, when=t(9, 6, 10))
    (fid, key), = fills(env.state, o.id)
    assert key[2] == 19990              # one tick below 20,000 is 19,990 (tick of 19,999)


def test_market_order_needs_a_fresh_quote(env):
    with pytest.raises(BrokerError) as e:
        env.place("BUY", 1, when=t(9, 5))
    assert e.value.code == "invalid-request"
    env.price(10000, t(9, 5, 10))
    with pytest.raises(BrokerError):
        env.place("BUY", 1, when=t(9, 6, 30))          # quote older than 60 s
    assert not env.state.orders


# --- limit orders: strictly through the limit ------------------------------------------

def test_limit_buy_fills_only_strictly_below_its_limit(env):
    o = env.place("BUY", 1, 10000, when=t(9, 5))
    env.price(10000, t(9, 5, 10))                       # touching is not enough
    env.bar(t(9, 7), 10050, 10100, 10000, 10050)        # low == limit
    assert env.state.orders[o.id].status == "PENDING"
    env.bar(t(9, 8), 10050, 10100, 9990, 10050)         # low below the limit
    s = env.state
    assert s.orders[o.id].status == "FILLED"
    (fid, key), = fills(s, o.id)
    assert key[2] == 10000 and key[5] == t(9, 8)        # at the limit, at the bar end
    assert fid == f"{o.id}@bar{t(9, 8).isoformat()}"


def test_limit_buy_ignores_the_bar_it_was_placed_in(env):
    o = env.place("BUY", 1, 10000, when=t(9, 5, 30))
    env.bar(t(9, 6), 10050, 10100, 9900, 10050)          # started before the order
    assert env.state.orders[o.id].status == "PENDING"


def test_limit_sell_fills_only_strictly_above_its_limit(env):
    env.hold(qty=2, protect=False)
    o = env.place("SELL", 2, 10500, when=t(9, 6))
    env.price(10500, t(9, 6, 10))
    env.bar(t(9, 8), 10400, 10500, 10300, 10400)        # high == limit
    assert env.state.orders[o.id].status == "PENDING"
    env.price(10510, t(9, 8, 10))
    s = env.state
    (fid, key), = fills(s, o.id)
    assert key[2] == 10500 and STOCK not in s.positions


# --- take-profit -------------------------------------------------------------------------

def test_take_profit_fills_when_high_is_above_the_limit(env):
    p = env.hold()
    env.bar(t(9, 7), 10500, 10650, 10450, 10600)
    s = env.state
    assert s.protections[p.id].status == "COMPLETED"
    assert s.protections[p.id].triggered_leg == "first"
    oid = s.protections[p.id].order_id
    (fid, key), = fills(s, oid)
    assert key[2] == 10600 and STOCK not in s.positions


def test_take_profit_touch_triggers_but_stays_an_open_limit_sell(env):
    p = env.hold()
    env.bar(t(9, 7), 10500, 10600, 10450, 10550)        # high == trigger == limit
    s = env.state
    pr = s.protections[p.id]
    assert pr.status == "ORDERED" and pr.triggered_leg == "first"
    assert s.orders[pr.order_id].status == "PENDING"
    assert s.positions[STOCK].status == "exiting"
    env.bar(t(9, 8), 10550, 10600, 10500, 10600)        # still only touching
    assert env.state.orders[pr.order_id].status == "PENDING"
    env.bar(t(9, 9), 10550, 10610, 10500, 10600)
    assert env.state.protections[p.id].status == "COMPLETED"


@pytest.mark.parametrize("end", [t(15, 30), t(15, 31)])
def test_take_profit_is_not_evaluated_on_auction_bars(env, end):
    p = env.hold()
    env.bar(end, 10700, 10800, 10700, 10800, kind="auction")
    assert env.protection(p.id).status == "WATCHING"


# --- stop ----------------------------------------------------------------------------------

def test_stop_fills_at_its_limit_when_the_bar_stays_above_it(env):
    p = env.hold()
    env.bar(t(9, 7), 9800, 9800, 9680, 9700)            # low 9,680 <= 9,700; >= 9,650
    s = env.state
    pr = s.protections[p.id]
    assert pr.status == "COMPLETED" and pr.triggered_leg == "second"
    (fid, key), = fills(s, pr.order_id)
    assert key[2] == 9650 and key[5] == t(9, 7)


def test_stop_fills_when_low_breaks_the_limit_but_close_recovers(env):
    p = env.hold()
    env.bar(t(9, 7), 9800, 9800, 9600, 9660)            # open >= L, close >= L
    assert env.protection(p.id).status == "COMPLETED"


def test_stop_stays_open_when_open_above_but_low_and_close_below(env):
    p = env.hold()
    env.bar(t(9, 7), 9800, 9800, 9600, 9640)
    s = env.state
    assert s.protections[p.id].status == "ORDERED"
    assert s.positions[STOCK].status == "stop_unfilled"


@pytest.mark.parametrize("end", [t(15, 30), t(15, 31)])
def test_stop_is_evaluated_on_auction_bars(env, end):
    p = env.hold()
    env.bar(end, 9690, 9690, 9690, 9690, kind="auction")
    pr = env.protection(p.id)
    assert pr.status == "COMPLETED" and pr.triggered_leg == "second"


def test_gap_open_below_stop_limit_stays_unfilled_then_fills_on_recovery(env):
    p = env.hold()
    env.bar(t(9, 7), 9500, 9700, 9400, 9690)            # opened below 9,650
    s = env.state
    pr = s.protections[p.id]
    assert pr.status == "ORDERED" and s.orders[pr.order_id].status == "PENDING"
    assert s.positions[STOCK].status == "stop_unfilled"
    assert STATUS_LABELS[s.positions[STOCK].status] == "손절 주문 미체결"
    assert not any(o.order_type == "MARKET" for o in s.orders.values())   # no auto market sell
    env.bar(t(9, 8), 9600, 9650, 9550, 9640)            # high == limit: still no fill
    assert env.state.orders[pr.order_id].status == "PENDING"
    env.bar(t(9, 9), 9600, 9660, 9550, 9640)            # high > limit
    s = env.state
    (fid, key), = fills(s, pr.order_id)
    assert key[2] == 9650 and key[5] == t(9, 9)
    assert s.protections[p.id].status == "COMPLETED" and STOCK not in s.positions


def test_both_legs_touched_in_one_bar_the_stop_wins(env):
    p = env.hold()
    env.bar(t(9, 7), 10000, 10700, 9690, 10000)
    pr = env.protection(p.id)
    assert pr.triggered_leg == "second" and pr.status == "COMPLETED"


def test_a_trigger_cancels_the_sibling_leg(env):
    p = env.hold()
    env.bar(t(9, 7), 9500, 9600, 9400, 9500)            # stop triggers, unfilled (gap)
    env.bar(t(9, 8), 10600, 10700, 10600, 10700)        # take level: sibling is gone
    s = env.state
    pr = s.protections[p.id]
    assert pr.triggered_leg == "second"
    stop_order = s.orders[pr.order_id]
    assert stop_order.status == "FILLED" and stop_order.price == 9650   # it was the stop
    assert sum(1 for o in s.orders.values() if o.side == "SELL") == 1


def test_unfilled_triggered_order_expires_at_the_close_leaving_no_protection(env):
    p = env.hold()
    env.bar(t(9, 7), 9500, 9600, 9400, 9500)
    env.at(t(15, 31))
    env.broker.end_of_day(DAY)
    s = env.state
    pr = s.protections[p.id]
    assert pr.status == "EXPIRED"
    assert s.orders[pr.order_id].status == "CANCELED"
    assert s.orders[pr.order_id].reason == "expired"
    assert STATUS_LABELS[s.positions[STOCK].status] == "보호 없음"


def test_bar_containing_the_buy_fill_never_triggers_the_exit(env):
    p = env.hold()                                      # buy filled at 09:05:20
    env.bar(t(9, 6), 10000, 10700, 9000, 9500)          # (09:05, 09:06] holds the fill
    assert env.protection(p.id).status == "WATCHING"
    env.bar(t(9, 7), 9690, 9690, 9690, 9690)
    assert env.protection(p.id).status == "COMPLETED"


def test_price_at_or_before_the_buy_fill_never_triggers(env):
    p = env.hold()
    env.price(9000, t(9, 5, 20))                       # same instant as the fill
    assert env.protection(p.id).status == "WATCHING"


def test_price_events_trigger_and_fill_like_one_price_bars(env):
    p = env.hold()
    env.price(10600, t(9, 6))                           # take touched: open limit sell
    pr = env.protection(p.id)
    assert pr.status == "ORDERED" and pr.triggered_leg == "first"
    env.price(10610, t(9, 6, 10))
    assert env.protection(p.id).status == "COMPLETED"


def test_price_stop_fills_at_the_limit(env):
    p = env.hold()
    env.price(9690, t(9, 6))
    s = env.state
    (fid, key), = fills(s, s.protections[p.id].order_id)
    assert key[2] == 9650 and fid.endswith(t(9, 6).isoformat())


def test_prices_outside_continuous_trading_do_nothing(env):
    p = env.hold()
    assert env.price(9000, t(15, 25)) == []             # closing auction: bars only
    assert env.protection(p.id).status == "WATCHING"


# --- replay safety ----------------------------------------------------------------------

def test_replaying_the_same_bar_from_a_fresh_broker_never_fills_twice(env):
    p = env.hold()
    o = env.place("BUY", 1, 9000, symbol=ETF, when=t(9, 6))
    bar = (t(9, 8), 9800, 9800, 9600, 9640)            # stop triggers unfilled
    env.bar(*bar)
    env.bar(t(9, 8), 9000, 9000, 8990, 9000, symbol=ETF)
    before = env.state.seq
    env.broker = env.new_broker()                       # restart: no in-memory guard
    assert env.bar(*bar) == []
    assert env.bar(t(9, 8), 9000, 9000, 8990, 9000, symbol=ETF) == []
    assert env.state.seq == before
    assert len(fills(env.state, o.id)) == 1


def test_bar_not_yet_complete_is_ignored(env):
    p = env.hold()
    env.at(t(9, 6, 30))
    assert env.broker.on_bar(STOCK, Bar(t(9, 7), 9600, 9600, 9600, 9600)) == []
    assert env.protection(p.id).status == "WATCHING"


def test_unused_bars_are_ignored_and_kind_must_match(env):
    p = env.hold()
    assert env.bar(t(15, 25), 9000, 9000, 9000, 9000) == []     # auction filler bar
    with pytest.raises(ValueError):
        env.bar(t(9, 7), 9600, 9600, 9600, 9600, kind="auction")
    with pytest.raises(TypeError):
        env.bar(t(9, 7), 9600.0, 9600, 9600, 9600)
    with pytest.raises(ValueError):
        env.bar(t(9, 7), 9600, 9500, 9600, 9600)                 # high below open
    assert env.protection(p.id).status == "WATCHING"


def test_missed_close_expires_old_orders_before_the_next_day(env):
    o = env.place("BUY", 1, 9000, when=t(9, 5))
    env.bar(t(9, 6, day=DAY2), 9000, 9000, 8000, 9000)     # end_of_day(DAY) never ran
    s = env.state
    assert s.orders[o.id].status == "CANCELED" and s.orders[o.id].reason == "expired"
    assert not s.fill_ids


# --- per-day stop order price -------------------------------------------------------------

def test_stop_order_price_uses_the_trigger_days_lower_limit(env):
    p = env.hold()
    env.broker.set_price_limits(STOCK, DAY2, lower=9680, upper=13000)
    env.bar(t(9, 6, day=DAY2), 9700, 9700, 9690, 9690)
    pr = env.protection(p.id)
    s = env.state
    assert s.orders[pr.order_id].price == 9680
    (fid, key), = fills(s, pr.order_id)
    assert key[2] == 9680


def test_stop_order_price_recomputes_five_ticks_when_the_day_limit_is_lower(env):

    env.hold(protect=False)
    p = env.protect(3, stop_price=9690)                 # registered with a high day limit
    env.bar(t(9, 6, day=DAY2), 9700, 9700, 9690, 9690)  # DAY2 lower limit 7,000
    s = env.state
    assert s.orders[s.protections[p.id].order_id].price == 9650


# --- costs ------------------------------------------------------------------------------

def test_stock_costs_round_up_and_include_sell_tax(env):
    env.hold(qty=3, protect=False)                      # 30,000 x 0.015% = 4.5 -> 5
    s = env.state
    assert s.cash == Decimal(100000 - 30000 - 5)
    o = env.place("SELL", 3, 10600, when=t(9, 6))
    env.price(10610, t(9, 6, 10))
    s = env.state
    o = s.orders[o.id]
    # 31,800 x 0.015% = 4.77 -> 5; tax 0.20% = 63.6 -> 64
    assert (o.commission, o.tax) == (5, 64)
    assert s.cash == Decimal(100000 - 30005 + 31800 - 5 - 64)


def test_etf_has_no_sell_tax(env):
    env.hold(qty=3, symbol=ETF, protect=False)
    o = env.place("SELL", 3, 10600, symbol=ETF, when=t(9, 6))
    env.price(10610, t(9, 6, 10), symbol=ETF)
    o = env.state.orders[o.id]
    assert (o.commission, o.tax) == (5, 0)


def test_unknown_product_is_taxed_as_a_stock(tmp_path):
    e = Env(tmp_path)
    e.costs.product_of = lambda s: (_ for _ in ()).throw(KeyError(s))
    e.broker = e.new_broker()
    e.hold(qty=3, protect=False)
    o = e.place("SELL", 3, 10600, when=t(9, 6))
    e.price(10610, t(9, 6, 10))
    assert e.state.orders[o.id].tax == 64


# --- refusals ----------------------------------------------------------------------------

def test_insufficient_cash_counts_pending_buys(env):
    env.place("BUY", 6, 10000, when=t(9, 5))             # 60,009 reserved
    with pytest.raises(BrokerError) as e:
        env.place("BUY", 4, 10000, symbol=ETF)           # 40,006 > 39,991 left
    assert e.value.code == "insufficient-buying-power"
    assert any("가" <= ch <= "힣" for ch in e.value.message)
    env.place("BUY", 3, 10000, symbol=ETF)


def test_selling_more_than_held_is_refused(env):
    env.hold(qty=2, protect=False)
    with pytest.raises(BrokerError) as e:
        env.place("SELL", 3, 10000, when=t(9, 6))
    assert e.value.code == "invalid-request"
    with pytest.raises(BrokerError):
        env.place("SELL", 1, 10000, symbol=ETF)


def test_selling_shares_held_by_a_protection_is_refused(env):
    env.hold(qty=2)
    with pytest.raises(BrokerError) as e:
        env.place("SELL", 1, 10000, when=t(9, 6))
    assert e.value.code == "invalid-request" and "보호" in e.value.message


def test_selling_shares_under_a_triggered_protective_sell_hints_at_it(env):
    env.hold(qty=2)
    env.bar(t(9, 7), 9800, 9800, 9500, 9500)        # stop triggered, unfilled (close < 9,650)
    assert env.position().status == "stop_unfilled"
    with pytest.raises(BrokerError) as e:
        env.place("SELL", 1, 10000, when=t(9, 8))
    assert "보호" in e.value.message and "취소" in e.value.message


def test_protection_without_a_quote_does_not_talk_about_market_orders(env):
    env.hold(qty=1, protect=False)
    env.at(t(9, 20))
    req = ConditionalRequest(symbol=STOCK, quantity=1, client_order_id="c1",
                             expire_date=date(2027, 3, 2), first=Leg("SELL", 10600, 10600),
                             second=Leg("SELL", 9700, 9650))
    with pytest.raises(BrokerError) as e:
        env.broker.place_conditional(req)
    assert "시장가" not in e.value.message and "보호 매도" in e.value.message


def test_buy_refused_with_stop_active_but_sell_allowed(env):
    env.hold(qty=2, protect=False)
    control.engage_stop("test", now=t(9, 5, 40))
    with pytest.raises(BrokerError) as e:
        env.place("BUY", 1, 10000, when=t(9, 6))
    assert e.value.code == "account-restricted"
    env.place("SELL", 1, 10000)
    assert sum(1 for o in env.state.orders.values() if o.side == "BUY") == 1


def test_stop_is_rechecked_under_the_ledger_lock_last(env, monkeypatch):
    calls = []

    def probe():
        calls.append(bool(ledger_mod._held_keys()))
        return True
    monkeypatch.setattr(control, "stop_active", probe)
    with pytest.raises(BrokerError):
        env.place("BUY", 1, 10000, when=t(9, 5))
    assert calls and calls[-1] is True


def test_caller_check_runs_atomically_and_refuses(env):
    seen = []

    def check(state):
        seen.append(state.seq)
        return ["1회 매수 한도를 넘습니다"]
    with pytest.raises(BrokerError) as e:
        env.place("BUY", 1, 10000, when=t(9, 5), check=check)
    assert e.value.code == "account-restricted" and "한도" in e.value.message
    assert seen and not env.state.orders


@pytest.mark.parametrize("when", [t(8, 59), t(15, 20), t(15, 25), t(15, 40)])
def test_orders_only_during_continuous_trading(env, when):
    with pytest.raises(BrokerError) as e:
        env.place("BUY", 1, 10000, when=when)
    assert e.value.code == "order-hours-closed"


def test_price_outside_the_days_limits_or_unknown_limits_refuse_a_buy(env):
    with pytest.raises(BrokerError) as e:
        env.place("BUY", 1, 13010, when=t(9, 5))
    assert e.value.code == "price-out-of-range"
    with pytest.raises(BrokerError) as e:
        env.place("BUY", 1, 10000, symbol="000660")      # no limits known for the day
    assert e.value.code == "price-out-of-range"


def test_off_tick_price_is_invalid(env):
    with pytest.raises(BrokerError) as e:
        env.place("BUY", 1, 10005, when=t(9, 5))
    assert e.value.code == "invalid-request"


def test_opposite_pending_order_is_refused(env):
    env.hold(qty=2, protect=False)
    env.place("SELL", 1, 11000, when=t(9, 6))
    with pytest.raises(BrokerError) as e:
        env.place("BUY", 1, 9000)
    assert e.value.code == "opposite-pending-order-exists"


def test_restricted_symbol_is_refused(tmp_path):
    e = Env(tmp_path)
    e.broker = PaperBroker(e.led, e.costs, e.session, clock=e.clock,
                           restricted=lambda s: "투자위험 종목입니다" if s == STOCK else None)
    e.broker.set_price_limits(STOCK, DAY, lower=7000, upper=13000)
    with pytest.raises(BrokerError) as err:
        e.place("BUY", 1, 10000, when=t(9, 5))
    assert err.value.code == "stock-restricted"


def test_same_token_returns_the_same_order(env):
    env.at(t(9, 5))
    req = OrderRequest(symbol=STOCK, side="BUY", order_type="LIMIT", quantity=1, price=10000)
    a = env.broker.place(req, token="same")
    b = env.broker.place(req, token="same")
    assert a.id == b.id and len(env.state.orders) == 1


# --- conditional orders and cancels ---------------------------------------------------------

def test_conditional_needs_take_above_current_above_stop(env):
    env.hold(protect=False)
    for current in (10600, 9700, 11000):
        with pytest.raises(BrokerError) as e:
            env.protect(3, current=current)
        assert e.value.code == "invalid-request" and e.value.field == "price_range"
    assert not env.state.protections


def test_conditional_is_idempotent_by_client_order_id(env):
    env.hold(protect=False)
    env.at(t(9, 5, 30))
    req = ConditionalRequest(symbol=STOCK, quantity=3, client_order_id="oco-x",
                             expire_date=date(2027, 3, 2), first=Leg("SELL", 10600, 10600),
                             second=Leg("SELL", 9700, 9650))
    a = env.broker.place_conditional(req, current=10000)
    b = env.broker.place_conditional(req, current=10000)
    assert a.id == b.id and len(env.state.protections) == 1


def test_cancel_conditional_and_orders(env):
    p = env.hold()
    env.at(t(9, 6))
    env.broker.cancel_conditional(p.id)
    assert env.protection(p.id).status == "CANCELED"
    with pytest.raises(BrokerError) as e:
        env.broker.cancel_conditional(p.id)
    assert e.value.code == "cancel-restricted"
    with pytest.raises(BrokerError) as e:
        env.broker.cancel_conditional("nope")
    assert e.value.code == "conditional-order-not-found"
    o = env.place("SELL", 3, 11000)
    env.broker.cancel(o.id)
    assert env.state.orders[o.id].status == "CANCELED"
    with pytest.raises(BrokerError) as e:
        env.broker.cancel(o.id)
    assert e.value.code == "cancel-restricted"
    with pytest.raises(BrokerError) as e:
        env.broker.cancel("paper-999")
    assert e.value.code == "order-not-found"


def test_end_of_day_expires_open_orders_and_due_protections(env):
    p = env.hold(qty=2)
    o = env.place("BUY", 1, 9000, symbol=ETF, when=t(9, 6))
    env.at(t(15, 31))
    env.broker.end_of_day(DAY)
    s = env.state
    assert s.orders[o.id].status == "CANCELED" and s.orders[o.id].reason == "expired"
    assert s.protections[p.id].status == "WATCHING"     # expires 2027-03-02
    env.at(t(15, 32))
    assert env.broker.end_of_day(DAY) == []             # idempotent


def test_end_of_day_before_the_close_is_refused(env):
    env.at(t(15, 0))
    with pytest.raises(ValueError):
        env.broker.end_of_day(DAY)


def test_money_inputs_refuse_floats(env):
    with pytest.raises(TypeError):
        env.price(10000.0, t(9, 5))
    with pytest.raises(TypeError):
        env.broker.set_price_limits(STOCK, DAY, lower=7000.0, upper=13000)


# --- fix round 1 (review probes) ------------------------------------------------------------

def test_market_sell_uses_a_bar_close_newer_than_the_quote(env):
    env.hold(qty=2, protect=False)
    env.price(10000, t(10, 0, 5))
    env.bar(t(10, 1), 10000, 10000, 9000, 9000)          # the crash is in the bar only
    o = env.place("SELL", 2, when=t(10, 1, 0))
    (fid, key), = fills(env.state, o.id)
    assert key[2] == 8990                                 # 9,000 − 1 tick, not 9,990


@pytest.mark.parametrize("side,expected", [("SELL", 9890), ("BUY", 10010)])
def test_market_takes_the_worse_of_fresh_quote_and_bar_close(env, side, expected):
    env.hold(qty=2, protect=False)
    env.bar(t(10, 1), 10000, 10000, 10000, 10000)
    env.price(9900, t(10, 1, 5))
    o = env.place(side, 1, when=t(10, 1, 8))
    (fid, key), = fills(env.state, o.id)
    assert key[2] == expected


def test_quote_older_than_15_seconds_is_refused(env):
    env.price(10000, t(10, 0, 0))
    with pytest.raises(BrokerError) as e:
        env.place("BUY", 1, when=t(10, 0, 16))
    assert e.value.code == "invalid-request"
    env.price(10000, t(10, 0, 20))
    env.place("BUY", 1, when=t(10, 0, 30))


def test_pre_open_quote_is_not_used_for_a_market_order(env):
    env.at(t(8, 59, 55))
    env.broker.on_price(STOCK, 10000, t(8, 59, 55))
    with pytest.raises(BrokerError) as e:
        env.place("BUY", 1, when=t(9, 0, 5))
    assert e.value.code == "invalid-request"
    assert not env.state.orders


def test_market_fills_are_capped_to_the_days_limits(env):
    env.price(13000, t(10, 0))
    o = env.place("BUY", 1, when=t(10, 0, 5))
    assert fills(env.state, o.id)[0][1][2] == 13000      # not 13,050 above the upper limit
    env.price(7000, t(10, 0, 10))
    o = env.place("SELL", 1, when=t(10, 0, 15))
    assert fills(env.state, o.id)[0][1][2] == 7000       # not 6,990 below the lower limit


def _expired_at_once(env, p):
    s = env.state
    pr = s.protections[p.id]
    assert pr.status == "EXPIRED" and s.orders[pr.order_id].reason == "expired"
    assert not s.open_orders("SELL")
    assert STATUS_LABELS[s.positions[STOCK].status] == "보호 없음"


def test_auction_stop_unfilled_after_end_of_day_expires_at_once(env):
    p = env.hold()
    env.at(t(15, 31))
    env.broker.end_of_day(DAY)
    env.bar(t(15, 31), 9600, 9640, 9500, 9600, kind="auction")   # gap below 9,650
    _expired_at_once(env, p)
    env.at(t(16, 0))
    assert env.broker.end_of_day(DAY) == []


def test_auction_stop_unfilled_before_end_of_day_expires_at_once(env):
    p = env.hold()
    env.bar(t(15, 30), 9600, 9640, 9500, 9600, kind="auction")
    _expired_at_once(env, p)
    env.at(t(15, 31))
    assert env.broker.end_of_day(DAY) == []


def test_end_of_day_needs_the_minute_after_the_close(env):
    env.at(t(15, 30, 30))
    with pytest.raises(ValueError):
        env.broker.end_of_day(DAY)


def test_a_bar_older_than_the_last_applied_raises_stale_bar(env):
    p = env.hold()
    env.bar(t(10, 6), 10000, 10010, 9990, 10000)
    with pytest.raises(StaleBar):
        env.bar(t(10, 5), 10000, 10000, 9600, 9690)
    assert env.protection(p.id).status == "WATCHING"
    assert env.bar(t(10, 6), 10000, 10010, 9990, 10000) == []    # same bar again: no-op


def test_stop_does_not_fill_while_the_days_limits_are_unknown(env):
    p = env.hold()
    env.broker = PaperBroker(env.led, env.costs, env.session, clock=env.clock)  # no DAY2 limits
    env.bar(t(9, 6, day=DAY2), 9700, 9700, 9690, 9690)           # would fill at 9,650
    s = env.state
    pr = s.protections[p.id]
    assert pr.status == "ORDERED" and s.orders[pr.order_id].status == "PENDING"
    assert s.positions[STOCK].status == "stop_unfilled"
    env.bar(t(9, 7, day=DAY2), 9700, 9800, 9690, 9700)           # high > limit, still unknown
    assert env.state.orders[pr.order_id].status == "PENDING"
    env.broker.set_price_limits(STOCK, DAY2, lower=7000, upper=13000)
    env.bar(t(9, 8, day=DAY2), 9700, 9800, 9690, 9700)
    assert env.state.protections[p.id].status == "COMPLETED"
