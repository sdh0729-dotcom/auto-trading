"""Pure KR market rules for paper trading: ticks, protection prices, session clock."""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from autotrade.app.paper.market import (KrSession, Protection, can_register, protection_prices,
                                        round_to_tick, ticks_below)
from autotrade.config import load_market_raw

KST = ZoneInfo("Asia/Seoul")
D = Decimal
STOP, TAKE = D("0.03"), D("0.06")


def kst(day: str, hhmm: str, sec: int = 0) -> datetime:
    y, m, d = map(int, day.split("-"))
    h, mi = map(int, hhmm.split(":"))
    return datetime(y, m, d, h, mi, sec, tzinfo=KST)


# --- ticks -------------------------------------------------------------------

@pytest.mark.parametrize("price,direction,want", [
    ("10000", "down", 10000), ("10000", "up", 10000),
    ("10003", "down", 10000), ("10003", "up", 10010),
    ("19995", "down", 19990), ("19995", "up", 20000),
    ("20025", "down", 20000), ("20025", "up", 20050),
    ("1999.5", "down", 1999), ("1999.5", "up", 2000),
    ("2003", "down", 2000), ("2003", "up", 2005),
    ("9748.5", "up", 9750), ("10653", "down", 10650),
])
def test_round_to_tick_stock(price, direction, want):
    assert round_to_tick(D(price), "stock", direction) == want


@pytest.mark.parametrize("price,direction,want", [
    ("20025", "down", 20025), ("20027", "down", 20025), ("20027", "up", 20030),
    ("1999.5", "up", 2000), ("2001", "up", 2005), ("2001", "down", 2000),
])
def test_round_to_tick_etf(price, direction, want):
    assert round_to_tick(D(price), "etf", direction) == want


def test_unknown_product_uses_stock_ticks():
    assert round_to_tick(D("10003"), "bond", "up") == 10010
    assert ticks_below(10000, 1, "bond") == 9990


def test_round_to_tick_rejects_bad_input():
    with pytest.raises(ValueError):
        round_to_tick(D("0"), "stock", "down")
    with pytest.raises(ValueError):
        round_to_tick(D("100"), "stock", "sideways")


def test_ticks_below_walks_across_bands():
    assert ticks_below(9700, 5, "stock") == 9650
    assert ticks_below(20050, 5, "stock") == 19960          # 20000, 19990, ... 19960
    assert ticks_below(20000, 1, "stock") == 19990          # tick of the price below
    assert ticks_below(2010, 5, "stock") == 1997            # 2005, 2000, 1999, 1998, 1997
    assert ticks_below(2005, 3, "etf") == 1998              # 2000, 1999, 1998
    assert ticks_below(10000, 5, "etf") == 9975
    assert ticks_below(10000, 0, "stock") == 10000


def test_ticks_below_refuses_invalid_prices():
    with pytest.raises(ValueError):
        ticks_below(10003, 1, "stock")                       # not on a tick
    with pytest.raises(ValueError):
        ticks_below(3, 5, "stock")                           # below the minimum price
    with pytest.raises(ValueError):
        ticks_below(10000, -1, "stock")


# --- protection prices -------------------------------------------------------

def test_protection_pinned_example():
    p = protection_prices(D("10000"), "stock", STOP, TAKE, None)
    assert p == Protection(take_trigger=10600, take_price=10600,
                           stop_trigger=9700, stop_price=9650)


def test_protection_rounds_toward_entry():
    # 10,050 × 1.06 = 10,653 → down 10,650; × 0.97 = 9,748.5 → up 9,750
    p = protection_prices(D("10050"), "stock", STOP, TAKE, None)
    assert (p.take_trigger, p.take_price, p.stop_trigger, p.stop_price) == \
        (10650, 10650, 9750, 9700)


def test_protection_stop_crosses_20000_band():
    # 20,700 × 0.97 = 20,079 → up 20,100; 5 ticks: 20,050, 20,000, 19,990, 19,980, 19,970
    p = protection_prices(D("20700"), "stock", STOP, TAKE, None)
    assert (p.stop_trigger, p.stop_price) == (20100, 19970)
    assert p.take_trigger == 21900                            # 21,942 → down 21,900


def test_protection_stop_crosses_2000_band():
    # 2,070 × 0.97 = 2,007.9 → up 2,010; 5 ticks: 2,005, 2,000, 1,999, 1,998, 1,997
    p = protection_prices(D("2070"), "stock", STOP, TAKE, None)
    assert (p.stop_trigger, p.stop_price) == (2010, 1997)
    assert p.take_trigger == 2190                             # 2,194.2 → down 2,190


def test_protection_etf_ticks():
    p = protection_prices(D("10001"), "etf", STOP, TAKE, None)
    # 10,601.06 → down 10,600; 9,700.97 → up 9,705; 5 ticks of 5 → 9,680
    assert p == Protection(10600, 10600, 9705, 9680)


def test_protection_lower_limit_clamp():
    p = protection_prices(D("10000"), "stock", STOP, TAKE, 9680)
    assert (p.stop_trigger, p.stop_price) == (9700, 9680)
    p = protection_prices(D("10000"), "stock", STOP, TAKE, 9500)
    assert p.stop_price == 9650                               # limit below: no change
    p = protection_prices(D("10000"), "stock", STOP, TAKE, 9800)
    assert p.stop_price == 9700                               # never above the trigger


def test_protection_other_percentages():
    p = protection_prices(D("50000"), "stock", D("0.10"), D("0.30"), None)
    assert p == Protection(65000, 65000, 45000, 44750)


@pytest.mark.parametrize("stop,take", [(D("0"), TAKE), (D("1"), TAKE), (STOP, D("0")),
                                       (D("-0.03"), TAKE)])
def test_protection_rejects_bad_percentages(stop, take):
    with pytest.raises(ValueError):
        protection_prices(D("10000"), "stock", stop, take, None)


def test_protection_rejects_bad_average():
    with pytest.raises(ValueError):
        protection_prices(D("0"), "stock", STOP, TAKE, None)


def test_can_register_needs_price_strictly_inside():
    p = Protection(10600, 10600, 9700, 9650)
    assert can_register(p, 10000)
    assert can_register(p, 9710) and can_register(p, 10590)
    assert not can_register(p, 9700) and not can_register(p, 9600)
    assert not can_register(p, 10600) and not can_register(p, 11000)


# --- session clock -----------------------------------------------------------

@pytest.fixture(scope="module")
def session():
    return KrSession(load_market_raw("kr"))


def test_for_day_regular(session):
    d = session.for_day(date(2026, 12, 2))
    assert (d.open, d.continuous_end, d.close) == \
        (kst("2026-12-02", "09:00"), kst("2026-12-02", "15:20"), kst("2026-12-02", "15:30"))
    assert d.open.utcoffset().total_seconds() == 9 * 3600


def test_for_day_holidays(session):
    assert session.for_day(date(2026, 12, 5)) is None       # Saturday
    assert session.for_day(date(2026, 12, 25)) is None      # Christmas
    assert session.for_day(date(2026, 1, 1)) is None        # New Year


def test_for_day_session_override(session):
    d = session.for_day(date(2026, 11, 19))                 # exam day, kr.yaml override
    assert (d.open, d.continuous_end, d.close) == \
        (kst("2026-11-19", "10:00"), kst("2026-11-19", "16:20"), kst("2026-11-19", "16:30"))


@pytest.mark.parametrize("hhmm,sec,want", [
    ("08:59", 59, "closed"), ("09:00", 0, "continuous"), ("12:00", 0, "continuous"),
    ("15:19", 59, "continuous"), ("15:20", 0, "auction"), ("15:29", 59, "auction"),
    ("15:30", 0, "closed"), ("18:00", 0, "closed"),
])
def test_phase_regular_day(session, hhmm, sec, want):
    assert session.phase(kst("2026-12-02", hhmm, sec)) == want


def test_phase_override_and_holiday(session):
    assert session.phase(kst("2026-11-19", "09:30")) == "closed"
    assert session.phase(kst("2026-11-19", "10:00")) == "continuous"
    assert session.phase(kst("2026-11-19", "16:19", 59)) == "continuous"
    assert session.phase(kst("2026-11-19", "16:20")) == "auction"
    assert session.phase(kst("2026-11-19", "16:30")) == "closed"
    assert session.phase(kst("2026-12-25", "10:00")) == "closed"


def test_phase_converts_other_timezones(session):
    # 2026-12-02 01:00 UTC = 10:00 KST; 06:25 UTC = 15:25 KST
    assert session.phase(datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc)) == "continuous"
    assert session.phase(datetime(2026, 12, 2, 6, 25, tzinfo=timezone.utc)) == "auction"


def test_naive_datetimes_refused(session):
    with pytest.raises(ValueError):
        session.phase(datetime(2026, 12, 2, 10, 0))
    with pytest.raises(ValueError):
        session.usable_bar(datetime(2026, 12, 2, 10, 0))


@pytest.mark.parametrize("hhmm,want", [
    ("09:00", None), ("09:01", "continuous"), ("12:00", "continuous"),
    ("15:20", "continuous"), ("15:21", None), ("15:25", None),
    ("15:30", "auction"),          # the bar ending at the close carries the auction price
    ("15:31", "auction"),          # NXT-traded symbols: auction print lands one minute late
    ("15:32", None),
    ("08:59", None), ("16:00", None),
])
def test_usable_bar_regular_day(session, hhmm, want):
    assert session.usable_bar(kst("2026-12-02", hhmm)) == want


def test_usable_bar_override_and_holiday(session):
    day = "2026-11-19"
    assert session.usable_bar(kst(day, "10:00")) is None
    assert session.usable_bar(kst(day, "10:01")) == "continuous"
    assert session.usable_bar(kst(day, "15:30")) == "continuous"
    assert session.usable_bar(kst(day, "16:20")) == "continuous"
    assert session.usable_bar(kst(day, "16:25")) is None
    assert session.usable_bar(kst(day, "16:30")) == "auction"
    assert session.usable_bar(kst(day, "16:31")) == "auction"
    assert session.usable_bar(kst(day, "16:32")) is None
    assert session.usable_bar(kst("2026-12-25", "10:01")) is None


# --- review fixes: input types, tick-valid lower limit, collapsed triggers, whole minutes ----

def test_float_inputs_refused():
    with pytest.raises(TypeError):
        round_to_tick(9700.000000001, "stock", "up")
    with pytest.raises(TypeError):
        protection_prices(D("10000"), "stock", 0.03, 0.06, None)
    with pytest.raises(TypeError):
        protection_prices(10000.0, "stock", STOP, TAKE, None)
    with pytest.raises(TypeError):
        round_to_tick(True, "stock", "up")
    with pytest.raises(TypeError):
        round_to_tick([1], "stock", "up")


def test_str_and_int_inputs_accepted():
    assert round_to_tick("10003", "stock", "up") == 10010
    assert round_to_tick(10003, "stock", "down") == 10000
    assert protection_prices("10000", "stock", "0.03", "0.06", None) == \
        Protection(10600, 10600, 9700, 9650)
    assert protection_prices(10000, "stock", STOP, TAKE, None) == \
        Protection(10600, 10600, 9700, 9650)
    with pytest.raises(ValueError):
        round_to_tick("abc", "stock", "up")


def test_lower_limit_off_tick_rounds_up():
    p = protection_prices(D("10000"), "stock", STOP, TAKE, 9683)   # → 9,690, a valid tick
    assert p.stop_price == 9690
    p = protection_prices(D("10000"), "stock", STOP, TAKE, "9683")
    assert p.stop_price == 9690


def test_lower_limit_string_from_toss():
    assert protection_prices(D("10000"), "stock", STOP, TAKE, "9680").stop_price == 9680
    assert protection_prices(D("10000"), "stock", STOP, TAKE, "9500").stop_price == 9650


@pytest.mark.parametrize("bad", [9680.0, True, D("9680"), "9680.5", "-9680", " 9680", "", [9680]])
def test_lower_limit_bad_types_refused(bad):
    with pytest.raises((TypeError, ValueError)):
        protection_prices(D("10000"), "stock", STOP, TAKE, bad)


def test_lower_limit_zero_refused():
    with pytest.raises(ValueError):
        protection_prices(D("10000"), "stock", STOP, TAKE, 0)


def test_collapsed_triggers_refused():
    with pytest.raises(ValueError):
        protection_prices(D("10"), "stock", STOP, TAKE, None)     # take 10.6 → 10 = avg
    with pytest.raises(ValueError):
        protection_prices(D("10000"), "stock", D("0.0001"), TAKE, None)  # stop 9999 → 10000


def test_usable_bar_needs_whole_minute(session):
    with pytest.raises(ValueError):
        session.usable_bar(kst("2026-12-02", "10:00", 30))
    with pytest.raises(ValueError):
        session.usable_bar(kst("2026-12-02", "10:00").replace(microsecond=1))
