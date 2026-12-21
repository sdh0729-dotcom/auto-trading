"""Paper limits (computed from the ledger, costs included) and the emergency stop flag."""
from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from autotrade.app.paper import control
from autotrade.app.paper.ledger import Ledger, LedgerError
from autotrade.app.paper.limits import CostRates, Limits, check_buy, load_limits
from autotrade.app.paper.types import OrderRequest
from autotrade.config import load_market_raw

KST = ZoneInfo("Asia/Seoul")
D = Decimal
YESTERDAY = datetime(2026, 12, 1, 10, 0, tzinfo=KST)
TODAY = datetime(2026, 12, 2, 9, 30, tzinfo=KST)
NOW = datetime(2026, 12, 2, 10, 0, tzinfo=KST)
OPENED = datetime(2026, 11, 30, 9, 0, tzinfo=KST)
HANGUL = re.compile(r"[가-힣]")

ZERO = CostRates(commission=D(0), sell_tax={"stock": D(0), "etf": D(0)}, slippage_ticks=0)
SLIP1 = CostRates(commission=D(0), sell_tax={"stock": D(0), "etf": D(0)}, slippage_ticks=1)


class Book:
    """Builds ledger states through the real ledger, one token per order."""

    def __init__(self, tmp_path):
        # the ledger starts before every event the tests date (events before start are refused)
        self.led = Ledger(tmp_path / "ledger.jsonl", clock=lambda: OPENED)
        self.led.append({"type": "incident", "kind": "engine_error", "detail": "opened"})
        self.led.clock = lambda: NOW
        self.n = 0

    def order(self, symbol, side, qty, price=None, order_type="LIMIT", at=TODAY):
        self.n += 1
        o, _ = self.led.create_order(f"t{self.n}", OrderRequest(
            symbol=symbol, side=side, order_type=order_type, quantity=qty,
            price=price if order_type == "LIMIT" else None), at=at)
        return o

    def fill(self, o, qty, price, commission="0", tax="0", at=TODAY):
        self.n += 1
        self.led.append({"type": "order_fill", "order_id": o.id, "quantity": qty,
                         "price": price, "commission": commission, "tax": tax, "at": at,
                         "fill_id": f"f{self.n}"})

    def protect(self, symbol, qty, at=TODAY):
        self.n += 1
        self.led.append({
            "type": "protection_registered", "protection_id": f"pr-{self.n}", "symbol": symbol,
            "quantity": qty, "client_order_id": f"c-{self.n}", "expire_date": "2027-03-02",
            "first": {"order_side": "SELL", "trigger_price": 99000, "order_price": 99000},
            "second": {"order_side": "SELL", "trigger_price": 1000, "order_price": 995},
            "at": at})

    def hold(self, symbol, qty, price, at=YESTERDAY, protect=True, commission="0"):
        o = self.order(symbol, "BUY", qty, price, at=at)
        self.fill(o, qty, price, commission=commission, at=at)
        if protect:
            self.protect(symbol, qty, at=at)

    def round_trip(self, symbol, qty, buy_price, sell_price, buy_at, sell_at, tax="0"):
        self.hold(symbol, qty, buy_price, at=buy_at, protect=False)
        s = self.order(symbol, "SELL", qty, sell_price, at=sell_at)
        self.fill(s, qty, sell_price, tax=tax, at=sell_at)

    @property
    def state(self):
        return self.led.state()


@pytest.fixture
def book(tmp_path):
    return Book(tmp_path)


def check(state, symbol="005930", qty=1, price=D(10000), quotes=None, limits=None, now=NOW,
          costs=ZERO):
    return check_buy(state, symbol, qty, price, quotes or {}, limits or Limits(), now,
                     costs=costs)


def assert_korean(reasons):
    assert reasons and all(HANGUL.search(r) for r in reasons), reasons


# --- defaults ------------------------------------------------------------------

def test_default_limits_match_the_plan():
    lim = Limits()
    assert (lim.total_invested, lim.per_order, lim.daily_buys, lim.max_positions,
            lim.daily_loss) == (100_000, 50_000, 100_000, 2, 3_000)
    assert lim.error is None


def test_cost_rates_from_market_config_are_exact_decimals():
    mc = replace(load_market_raw("kr"), commission_rate=0.00015)
    rates = CostRates.from_market(mc)
    assert rates.commission == D("0.00015")
    assert rates.sell_tax == {"stock": D("0.002"), "etf": D("0")}
    assert rates.slippage_ticks == 1
    assert rates.buy_amount("005930", 2, D(10000)) == D("20003.00")
    assert rates.buy_amount("005930", 1, D(10000)) == D(10002)    # 1.5 won rounds up


def test_empty_ledger_small_buy_is_allowed(book):
    assert check(book.state) == []


# --- per order -------------------------------------------------------------------

def test_per_order_boundary(book):
    assert check(book.state, price=D(50000)) == []
    r = check(book.state, price=D(50001))
    assert_korean(r)
    assert check(book.state, qty=5, price=D(10000)) == []
    assert check(book.state, qty=5, price=D("10000.2")) != []


def test_per_order_counts_commission(book):
    rates = replace(ZERO, commission=D("0.00015"))
    assert check(book.state, price=D(49992), costs=rates) == []   # 49999.4988
    assert check(book.state, price=D(50000), costs=rates) != []   # 50007.5


# --- total invested ------------------------------------------------------------------

def test_total_invested_boundary_with_positions_and_pending_buys(book):
    book.hold("000660", 3, 10000)                      # cost 30,000, bought yesterday
    book.order("035720", "BUY", 3, 10000)              # pending 30,000 today
    limits = Limits(daily_buys=10**9)
    quotes = {"000660": D(10000)}
    assert check(book.state, symbol="000660", qty=4, quotes=quotes, limits=limits) == []  # 100,000
    r = check(book.state, symbol="000660", qty=4, price=D("10000.25"), quotes=quotes,
              limits=limits)
    assert_korean(r)                                                          # 100,001


def test_total_invested_counts_buy_commission_in_position_cost(book):
    book.hold("000660", 5, 10000, commission="10")      # cost 50,010
    limits = Limits(daily_buys=10**9)
    q = {"000660": D(10000)}
    assert check(book.state, qty=4, price=D("12497.5"), quotes=q, limits=limits) == []  # 100,000
    assert check(book.state, qty=4, price=D(12500), quotes=q, limits=limits) != []      # 100,010


def test_partial_fill_counts_filled_cost_and_remaining_at_limit(book):
    o = book.order("000660", "BUY", 4, 10000)
    book.fill(o, 1, 10000)
    book.protect("000660", 1)
    s = book.state
    q = {"000660": D(10000)}
    # filled 10,000 + remaining 30,000 + new 50,000 = 90,000 today
    assert check(s, qty=5, quotes=q, limits=Limits(daily_buys=90_000)) == []
    assert check(s, qty=5, quotes=q, limits=Limits(daily_buys=89_999)) != []
    assert check(s, qty=5, quotes=q, limits=Limits(total_invested=89_999)) != []


def test_pending_market_buy_counts_at_quote_plus_slippage(book):
    book.order("000660", "BUY", 1, order_type="MARKET")
    s = book.state
    lim = Limits(total_invested=60_010, daily_buys=10**9)
    assert check(s, price=D(50000), quotes={"000660": D(10000)}, limits=lim, costs=SLIP1) == []
    assert check(s, price=D(50000), quotes={"000660": D(10005)}, limits=lim, costs=SLIP1) != []
    r = check(s, price=D(50000), quotes={}, limits=lim, costs=SLIP1)
    assert_korean(r)


def test_finished_orders_do_not_count_as_pending(book):
    o = book.order("000660", "BUY", 5, 10000)
    book.led.append({"type": "order_canceled", "order_id": o.id, "at": TODAY})
    assert check(book.state, price=D(50000), limits=Limits(daily_buys=50_000)) == []


# --- daily buys --------------------------------------------------------------------

def test_daily_buys_boundary_counts_today_fills_even_when_sold(book):
    book.round_trip("000660", 6, 10000, 10000, buy_at=TODAY, sell_at=TODAY)   # 60,000 bought
    assert check(book.state, qty=4) == []                                       # 100,000
    assert check(book.state, qty=4, price=D("10000.25")) != []                  # 100,001


def test_daily_buys_use_the_kst_day(book):
    # 2026-12-01 23:59:59 KST (14:59:59Z) is yesterday; 15:00:00Z is today in KST.
    book.round_trip("000660", 6, 10000, 10000,
                    buy_at=datetime(2026, 12, 1, 14, 59, 59, tzinfo=timezone.utc),
                    sell_at=datetime(2026, 12, 1, 14, 59, 59, tzinfo=timezone.utc))
    assert check(book.state, qty=5, limits=Limits(daily_buys=50_000)) == []
    book.round_trip("035720", 1, 10000, 10000,
                    buy_at=datetime(2026, 12, 1, 15, 0, 0, tzinfo=timezone.utc),
                    sell_at=datetime(2026, 12, 1, 15, 0, 0, tzinfo=timezone.utc))
    assert check(book.state, qty=5, limits=Limits(daily_buys=50_000)) != []
    assert check(book.state, qty=4, limits=Limits(daily_buys=50_000)) == []


# --- positions ----------------------------------------------------------------------

def test_at_most_two_positions_including_pending_buys(book):
    book.hold("000660", 1, 10000)
    q = {"000660": D(10000), "035720": D(10000)}
    assert check(book.state, quotes=q) == []
    book.order("035720", "BUY", 1, 10000)
    r = check(book.state, symbol="005930", quotes=q)
    assert_korean(r)
    assert check(book.state, symbol="000660", quotes=q) == []   # adding to a held symbol
    assert check(book.state, symbol="035720", quotes=q) == []


# --- daily loss -------------------------------------------------------------------

def _loss_book(book, quote_a):
    book.hold("000660", 1, 10000)                                  # unrealized vs quote_a
    book.round_trip("035720", 1, 10000, 9000, buy_at=YESTERDAY, sell_at=TODAY)  # -1,000 today
    return book.state, {"000660": D(quote_a)}


def test_daily_loss_minus_3000_blocks(book):
    s, q = _loss_book(book, 8000)
    r = check(s, quotes=q)
    assert_korean(r)


def test_daily_loss_minus_2999_does_not_block(tmp_path):
    s, q = _loss_book(Book(tmp_path), 8001)
    assert check(s, quotes=q) == []


def test_unrealized_loss_is_net_of_sell_costs_and_slippage(book):
    book.hold("000660", 1, 10000)
    book.round_trip("035720", 1, 10000, 7030, buy_at=YESTERDAY, sell_at=TODAY)   # -2,970
    s = book.state
    q = {"000660": D(10000)}
    assert check(s, quotes=q) == []
    taxed = replace(ZERO, sell_tax={"stock": D("0.003"), "etf": D(0)})  # 10000*0.003 = 30
    assert check(s, quotes=q, costs=taxed) != []
    # 0.21% tax alone is 21 won (allowed); with one tick of slippage it is 9990*0.0021+10 > 30
    tax21 = replace(ZERO, sell_tax={"stock": D("0.0021"), "etf": D(0)})
    assert check(s, quotes=q, costs=tax21) == []
    slip_tax = replace(SLIP1, sell_tax={"stock": D("0.0021"), "etf": D(0)})
    assert check(s, quotes=q, costs=slip_tax) != []


def test_realized_loss_uses_the_kst_day(tmp_path):
    def loss_at(at):
        b = Book(tmp_path / at.isoformat().replace(":", "-"))
        b.round_trip("035720", 1, 10000, 7000, buy_at=YESTERDAY, sell_at=at)
        return check(b.state)
    assert loss_at(datetime(2026, 12, 1, 14, 59, 59, tzinfo=timezone.utc)) == []
    assert loss_at(datetime(2026, 12, 1, 15, 0, 0, tzinfo=timezone.utc)) != []


def test_realized_loss_includes_buy_commission_and_sell_tax(book):
    book.hold("035720", 1, 10000, protect=False, commission="5")
    s_order = book.order("035720", "SELL", 1, 7000)
    book.fill(s_order, 1, 7000, tax="0", commission="0")
    assert check(book.state) != []                               # -3,005
    assert book.state.realized[TODAY.date()] == D(-3005)


# --- refusals for anything that cannot be evaluated ----------------------------------

def test_missing_quote_for_held_symbol_refuses(book):
    book.hold("000660", 1, 10000)
    r = check(book.state, quotes={})
    assert_korean(r)


def test_float_or_invalid_inputs_refuse(book):
    assert check(book.state, price=10000.0) != []
    assert check(book.state, qty=0) != []
    assert check(book.state, qty=True) != []
    assert check(book.state, symbol="abc") != []
    book.hold("000660", 1, 10000)
    assert check(book.state, quotes={"000660": 10000.0}) != []
    assert check(book.state, quotes={"000660": D("NaN")}) != []


def test_naive_now_refuses(book):
    assert_korean(check(book.state, now=datetime(2026, 12, 2, 10, 0)))


def test_unprotected_position_refuses(book):
    book.hold("000660", 1, 10000, protect=False)
    q = {"000660": D(10000)}
    assert_korean(check(book.state, quotes=q))
    book.protect("000660", 1)
    assert check(book.state, quotes=q) == []


def test_flagged_position_refuses_even_with_an_old_protection(book):
    book.hold("000660", 1, 10000)
    book.led.append({"type": "position_status", "symbol": "000660", "status": "out_of_range",
                     "at": TODAY})
    # an explicit flag wins over a WATCHING protection until a new registration
    assert book.state.positions["000660"].status == "out_of_range"
    assert check(book.state, quotes={"000660": D(10000)}) != []
    pid = book.state.positions["000660"].protection
    book.led.append({"type": "protection_canceled", "protection_id": pid, "at": TODAY})
    assert book.state.positions["000660"].status == "out_of_range"
    assert check(book.state, quotes={"000660": D(10000)}) != []


def test_ledger_error_refuses(book, tmp_path):
    assert_korean(check(None))
    assert_korean(check(LedgerError("broken line 3")))


def test_stop_flag_refuses(book):
    control.engage_stop("테스트")
    assert_korean(check(book.state))
    control.release_stop()
    assert check(book.state) == []


def test_invalid_limits_refuse(book):
    assert_korean(check(book.state, limits=Limits.invalid("한도 파일 오류")))


def test_all_reasons_are_reported_together(book):
    control.engage_stop("x")
    book.hold("000660", 1, 10000, protect=False)
    r = check(book.state, price=D(60000), quotes={})
    assert len(r) >= 4
    assert_korean(r)


# --- limits file ----------------------------------------------------------------------

def limits_path():
    from autotrade.data.store import data_root
    return data_root() / "app" / "limits.json"


def test_load_limits_missing_file_gives_defaults():
    assert load_limits() == Limits()


def test_load_limits_overrides_given_keys():
    p = limits_path()
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"per_order": 30000, "max_positions": 1}))
    lim = load_limits()
    assert lim.per_order == 30000 and lim.max_positions == 1 and lim.total_invested == 100_000
    assert lim.error is None


@pytest.mark.parametrize("content", [
    "{not json", "[]", '{"per_order": 30000.0}', '{"per_order": true}', '{"per_order": -1}',
    '{"per_order": 0}', '{"per_order": "30000"}', '{"per_oder": 30000}', '{"per_order": NaN}',
    "",
])
def test_load_limits_invalid_file_blocks_buys(content, tmp_path):
    p = limits_path()
    p.parent.mkdir(parents=True)
    p.write_text(content)
    lim = load_limits()
    assert lim.error and HANGUL.search(lim.error)
    assert check(Ledger(tmp_path / "l.jsonl").state(), limits=lim) != []


def test_load_limits_unreadable_file_blocks_buys():
    p = limits_path()
    p.mkdir(parents=True)  # a directory where the file should be
    assert load_limits().error


# --- stop flag --------------------------------------------------------------------

def test_stop_flag_lifecycle():
    assert control.stop_active() is False
    control.engage_stop("급락 대응", now=NOW)
    assert control.stop_active() is True
    info = control.stop_info()
    assert info["reason"] == "급락 대응"
    p = control.stop_path()
    assert (p.stat().st_mode & 0o777) == 0o600
    control.release_stop()
    assert control.stop_active() is False and not p.exists()
    control.release_stop()  # releasing twice is harmless


def test_stop_flag_with_garbage_content_is_active():
    p = control.stop_path()
    p.parent.mkdir(parents=True)
    p.write_text("\x00garbage")
    assert control.stop_active() is True


def test_unreadable_stop_flag_is_active():
    p = control.stop_path()
    p.mkdir(parents=True)  # a directory: cannot be read as a flag file
    assert control.stop_active() is True


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read anything")
def test_stop_flag_in_unreadable_directory_is_active():
    p = control.stop_path()
    p.parent.mkdir(parents=True)
    os.chmod(p.parent, 0)
    try:
        assert control.stop_active() is True
    finally:
        os.chmod(p.parent, 0o700)


def test_stop_flag_when_the_app_folder_fails_is_active(monkeypatch):
    def boom():
        raise RuntimeError("no app folder")
    monkeypatch.setattr(control, "app_dir", boom)
    assert control.stop_active() is True


# --- review fix round 1 ---------------------------------------------------------------

def test_partially_protected_position_refuses(book):
    book.hold("000660", 4, 10000, protect=False)
    book.protect("000660", 1)
    assert book.state.positions["000660"].status == "partially_protected"
    assert_korean(check(book.state, quotes={"000660": D(10000)}))


@pytest.mark.parametrize("flag", ["protection_failed", "stop_unfilled", "unprotected"])
def test_failure_flag_on_watched_position_refuses(book, flag):
    book.hold("000660", 1, 10000)
    book.led.append({"type": "position_status", "symbol": "000660", "status": flag, "at": TODAY})
    r = check(book.state, symbol="035720", quotes={"000660": D(10000)})
    assert_korean(r)


def test_engage_stop_temp_names_are_unique(monkeypatch):
    seen = []
    real = os.replace
    monkeypatch.setattr(control.os, "replace", lambda a, b: (seen.append(str(a)), real(a, b))[1])
    control.engage_stop("a")
    control.engage_stop("b")
    assert len(seen) == 2 and seen[0] != seen[1]
    assert control.stop_info()["reason"] == "b"
    assert [p.name for p in control.stop_path().parent.iterdir()] == ["stop.json"]
