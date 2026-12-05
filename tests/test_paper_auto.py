"""Auto-sell rules on the paper account: all off by default, one order per rule and day,
only through the engine's own sell. The real engine, broker and ledger with a fake client."""
from __future__ import annotations

import json
import os
import stat
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal

import pandas as pd
import pytest

from autotrade.app.paper import auto, control
from autotrade.app.paper.engine import Result

from tests.test_paper_engine import DAY, DAY2, STOCK, Env, t

BEFORE = date(2026, 12, 1)      # the session before DAY


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path)
    e.at(9, 5)
    yield e
    e.engine.release()


def closes(values, last=BEFORE):
    days = pd.bdate_range(end=pd.Timestamp(last), periods=len(values))
    return pd.Series([float(v) for v in values], index=days)


FLAT = [100] * 30
CROSSED = [100] * 29 + [80]          # the 5-day line drops under the 20-day one on `last`


def seller(env, bars=None):
    return auto.AutoSeller(env.engine, path=env.tmp / "auto.json",
                           log_path=env.tmp / "auto-log.jsonl",
                           closes=lambda s: closes(FLAT) if bars is None else bars)


def on(rule, **kw):
    lot_of = kw.pop("lot")
    return auto.Settings(master=True, symbols={STOCK: lot_of}, **{rule: True}, **kw)


def lot(env):
    return auto.lots(env.led.state())[STOCK][0]


# --- settings and conditions --------------------------------------------------

def test_without_a_file_everything_is_off(tmp_path):
    got, error = auto.load(tmp_path / "auto.json")
    assert error is None and got == auto.Settings()
    assert not (got.master or got.trailing or got.dead_cross or got.holding or got.symbols)


@pytest.mark.parametrize("text", ["{", "[1]", '{"master": true}',
                                  '{"master": "yes"}'])
def test_a_broken_file_turns_everything_off(tmp_path, text):
    (tmp_path / "auto.json").write_text(text, encoding="utf-8")
    got, error = auto.load(tmp_path / "auto.json")
    assert got == auto.Settings() and error


def test_out_of_range_values_turn_everything_off(tmp_path):
    path = tmp_path / "auto.json"
    auto.save(path, auto.Settings(master=True, trailing=True))
    body = json.loads(path.read_text())
    body["trail_percent"] = "40"
    path.write_text(json.dumps(body))
    got, error = auto.load(path)
    assert got == auto.Settings() and error


def test_saved_settings_come_back_and_are_private(tmp_path):
    path = tmp_path / "auto.json"
    want = auto.Settings(master=True, holding=True, hold_days=7,
                         trail_percent=Decimal("3.5"), symbols={STOCK: "f|x"},
                         marks={f"{STOCK}:holding": {"since": "2026-12-01", "peak": None}})
    auto.save(path, want)
    assert auto.load(path) == (want, None)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


@pytest.mark.parametrize("change", [{"trail_percent": Decimal("1.9")},
                                    {"trail_percent": Decimal("15.1")},
                                    {"hold_days": 0}, {"hold_days": 61}])
def test_ranges(change):
    with pytest.raises(ValueError):
        auto.check(replace(auto.Settings(), **change))


def test_selling_all_and_buying_again_is_a_new_lot(env):
    env.buy(2)
    first = lot(env)
    assert env.engine.request_sell(STOCK, 2, "MARKET", None, "tok-sell").ok
    assert STOCK not in auto.lots(env.led.state())
    env.at(9, 10)
    env.buy(1)
    assert lot(env) != first
    assert auto.lots(env.led.state())[STOCK][1] == DAY


def test_holding_counts_sessions_after_the_buy_day(env):
    assert not auto.holding_due(env.session, DAY, DAY, 1)
    assert auto.holding_due(env.session, DAY, DAY2, 1)
    assert not auto.holding_due(env.session, DAY, DAY2, 2)
    assert auto.previous_session(env.session, date(2026, 12, 7)) == date(2026, 12, 4)


def test_trailing_due():
    assert auto.trailing_due(9500, 10000, Decimal("5"))
    assert not auto.trailing_due(9501, 10000, Decimal("5"))


def test_dead_cross_due():
    assert auto.dead_cross_due(closes(CROSSED), BEFORE, BEFORE) is True
    assert auto.dead_cross_due(closes(FLAT), BEFORE, BEFORE) is False
    # crossed two sessions before the rule was switched on: not a signal
    old = closes([100] * 28 + [80, 80])
    assert auto.dead_cross_due(old, BEFORE, BEFORE) is False
    assert auto.dead_cross_due(old, BEFORE, BEFORE - timedelta(days=1)) is True
    assert auto.dead_cross_due(closes(CROSSED, date(2026, 11, 30)), BEFORE, BEFORE) is None
    assert auto.dead_cross_due(closes([100] * 20), BEFORE, BEFORE) is None
    assert auto.dead_cross_due(None, BEFORE, BEFORE) is None


# --- the runner ---------------------------------------------------------------

def user_sells(env):
    """SELL orders that are not the engine's protective ones."""
    return [o for o in env.led.state().orders.values()
            if o.side == "SELL" and not o.client_order_id.startswith("t-")]


def test_nothing_happens_by_default(env):
    env.buy(2)
    s = seller(env, closes(CROSSED))
    env.client.price[STOCK] = 8000
    s.step()
    assert user_sells(env) == [] and s.records(10) == []


def test_trailing_sells_everything_once(env):
    env.buy(2)
    s = seller(env)
    assert s.apply(on("trailing", lot=lot(env))) == (True, [])
    env.client.price[STOCK] = 10500
    s.step()
    assert user_sells(env) == []
    env.at(9, 6)
    env.client.price[STOCK] = 9970          # 5.05% under 10500
    s.step()
    s.step()
    [order] = user_sells(env)
    assert order.quantity == 2 and order.order_type == "MARKET"
    assert STOCK not in env.led.state().positions
    [record] = s.records(10)
    assert record["rule"] == "trailing" and record["symbol"] == STOCK


def test_holding_sells_the_day_it_is_due_after_the_user_agreed(env):
    env.buy(2)
    env.at(9, 5, day=DAY2)
    env.engine.step()
    s = seller(env)
    new = on("holding", hold_days=1, lot=lot(env))
    ok, pairs = s.apply(new)
    assert not ok and pairs == [(STOCK, "holding")] and s.settings()[0] == auto.Settings()
    assert s.apply(new, agreed="something else")[0] is False
    assert s.apply(new, agreed=s.signature(pairs))[0] is True
    s.step()
    assert STOCK not in env.led.state().positions


def test_dead_cross_sells(env):
    env.buy(2)
    s = seller(env, closes(CROSSED))
    new = on("dead_cross", lot=lot(env))
    ok, pairs = s.apply(new)
    assert not ok and pairs == [(STOCK, "dead_cross")]
    s.apply(new, agreed=s.signature(pairs))
    s.step()
    assert STOCK not in env.led.state().positions


def test_master_switch_off_sells_nothing(env):
    env.buy(2)
    s = seller(env)
    s.apply(replace(on("trailing", lot=lot(env)), master=False))
    env.client.price[STOCK] = 9000
    s.step()
    assert user_sells(env) == [] and s.settings()[0].marks == {}


def test_outside_the_regular_session_nothing_is_sent(env):
    env.buy(2)
    s = seller(env)
    s.apply(on("trailing", lot=lot(env)))
    env.at(15, 25)
    env.client.price[STOCK] = 9000
    s.step()
    assert user_sells(env) == [] and s.records(10) == []     # not even asked


def test_a_rebought_stock_is_not_switched_on(env):
    env.buy(2)
    s = seller(env)
    s.apply(on("trailing", lot=lot(env)))
    env.engine.request_sell(STOCK, 2, "MARKET", None, "tok-sell")
    env.at(9, 10)
    env.buy(1)
    env.client.price[STOCK] = 9000
    s.step()
    assert len(user_sells(env)) == 1 and env.led.state().held(STOCK) == 1
    assert s.settings()[0].symbols == {} and s.settings()[0].marks == {}


def test_stale_daily_bars_are_recorded_once_and_not_acted_on(env):
    env.buy(2)
    bars = {"now": closes(FLAT)}
    s = auto.AutoSeller(env.engine, path=env.tmp / "auto.json",
                        log_path=env.tmp / "auto-log.jsonl", closes=lambda x: bars["now"])
    s.apply(on("dead_cross", lot=lot(env)))
    bars["now"] = closes(CROSSED, date(2026, 11, 27))      # the daily job fell behind
    for _ in range(3):
        s.step()
    assert user_sells(env) == []
    [record] = s.records(10)
    assert "일봉" in record["text"]


def test_a_refused_sell_is_retried_only_after_a_while(env, monkeypatch):
    env.buy(2)
    s = seller(env)
    s.apply(on("trailing", lot=lot(env)))
    calls = []
    monkeypatch.setattr(env.engine, "request_sell",
                        lambda *a: calls.append(a) or Result(False, "거절"))
    env.client.price[STOCK] = 9000
    s.step()
    env.at(9, 9, 59)
    s.step()
    assert len(calls) == 1
    env.at(9, 10, 1)
    s.step()
    assert len(calls) == 2


def test_shares_already_on_a_sell_order_are_left_alone(env):
    env.buy(2)
    s = seller(env)
    s.apply(on("trailing", lot=lot(env)))
    assert env.engine.request_sell(STOCK, 2, "LIMIT", 11000, "tok-limit").ok
    env.client.price[STOCK] = 9000
    s.step()
    assert len(user_sells(env)) == 1
    assert "매도 주문" in s.records(1)[0]["text"]


def test_only_the_paper_broker(env):
    env.engine.broker = object()
    with pytest.raises(TypeError):
        seller(env)


def test_the_emergency_stop_leaves_selling_on(env):
    env.buy(2)
    s = seller(env)
    s.apply(on("trailing", lot=lot(env)))
    control.engage_stop("test", now=t(9, 6))
    env.client.price[STOCK] = 9000
    s.step()
    assert STOCK not in env.led.state().positions


def test_an_error_is_one_incident(env):
    env.buy(2)

    def broken(symbol):
        raise RuntimeError("boom")

    s = auto.AutoSeller(env.engine, path=env.tmp / "auto.json",
                        log_path=env.tmp / "auto-log.jsonl", closes=broken)
    auto.save(s.path, on("dead_cross", lot=lot(env),
                         marks={f"{STOCK}:dead_cross": {"since": "2026-12-01",
                                                        "peak": None}}))
    s.step()
    s.step()
    got = [i for i in env.led.state().incidents if "자동 매도" in i.detail]
    assert len(got) == 1 and got[0].kind == "engine_error"


# --- review findings ------------------------------------------------------------

def test_changing_the_trailing_percent_without_a_price_is_not_saved(env):
    env.buy(2)
    s = seller(env)
    s.apply(on("trailing", trail_percent=Decimal("15"), lot=lot(env)))
    env.client.broken.add("prices")
    new = on("trailing", trail_percent=Decimal("5"), lot=lot(env))
    with pytest.raises(ValueError, match="확인할 수 없"):
        s.apply(new)
    assert s.settings()[0].trail_percent == Decimal("15")


def test_dead_cross_is_not_switched_on_over_stale_bars(env):
    env.buy(2)
    s = seller(env, closes(CROSSED, date(2026, 11, 30)))
    with pytest.raises(ValueError, match="확인할 수 없"):
        s.apply(on("dead_cross", lot=lot(env)))
    assert s.settings()[0] == auto.Settings()


def test_stale_bars_do_not_block_switching_off(env):
    env.buy(2)
    bars = {"now": closes(FLAT)}
    s = auto.AutoSeller(env.engine, path=env.tmp / "auto.json",
                        log_path=env.tmp / "auto-log.jsonl", closes=lambda x: bars["now"])
    s.apply(on("dead_cross", lot=lot(env)))
    bars["now"] = closes(FLAT, date(2026, 11, 30))
    assert s.apply(replace(on("dead_cross", lot=lot(env)), hold_days=7))[0]
    assert s.apply(auto.Settings())[0] and s.settings()[0] == auto.Settings()


def test_a_failed_price_read_is_a_record_not_an_incident(env):
    env.buy(2)
    s = seller(env)
    s.apply(on("trailing", lot=lot(env)))
    before = len(env.led.state().incidents)
    env.client.broken.add("prices")
    s.step()
    s.step()
    assert len(env.led.state().incidents) == before and user_sells(env) == []
    [record] = s.records(10)
    assert "현재가" in record["text"]


def test_an_open_buy_order_leaves_the_protection_alone(env, monkeypatch):
    env.buy(2)
    s = seller(env)
    s.apply(on("trailing", lot=lot(env)))
    assert env.buy(1, "LIMIT", 9000).ok
    calls = []
    monkeypatch.setattr(env.engine, "request_sell", lambda *a: calls.append(a))
    env.client.price[STOCK] = 9400
    s.step()
    assert calls == [] and "미체결 매수" in s.records(1)[0]["text"]
