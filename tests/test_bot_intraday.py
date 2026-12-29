from datetime import date, datetime, timedelta
from decimal import Decimal

import pandas as pd
import pytest

from autotrade.app.paper.feed import FeedError
from autotrade.app.paper.ledger import KST
from autotrade.bot import intraday
from autotrade.bot.intraday import Candle
from autotrade.toss.client import CandlePage

DAY = date(2026, 12, 23)


def at(h, m, s=0):
    return datetime(2026, 12, 23, h, m, s, tzinfo=KST)


def page(rows, nb=None):
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    if rows:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return CandlePage(df, nb)


def c(h, m, o, hi, lo, cl, v):
    return Candle(at(h, m), o, hi, lo, cl, v)


def test_candles_skips_off_minute_and_sorts():
    p = page([(at(9, 2), 10, 11, 9, 10, 5), (at(9, 1, 30), 10, 11, 9, 10, 5),
              (at(9, 1), 10, 12, 9, 11, 7)])
    out = intraday.candles(p)
    assert [x.end for x in out] == [at(9, 1), at(9, 2)]
    assert out[0].volume == 7 and out[0].high == 12


def test_candles_bad_bar_raises():
    with pytest.raises(FeedError):
        intraday.candles(page([(at(9, 1), 10, 11, 9, 0, 5)]))


def test_vwap_hand_computed():
    cs = [c(9, 1, 10, 12, 8, 10, 100), c(9, 2, 10, 15, 9, 12, 300)]
    # typical 10 and 12 -> (10*100 + 12*300) / 400
    assert intraday.vwap(cs) == Decimal(4600) / Decimal(400)
    assert intraday.vwap([c(9, 1, 10, 10, 10, 10, 0)]) is None


def test_opening_high_waits_for_the_window_but_not_for_every_minute():
    cs = [c(9, m, 10, 10 + m, 9, 10, 1) for m in range(1, 16)]
    assert intraday.opening_high(cs) == 25
    assert intraday.opening_high(cs[:14]) is None           # window not over yet
    assert intraday.opening_high(cs[:5] + cs[6:]) == 25      # a minute without a trade
    assert intraday.opening_high([c(10, m, 10, 10 + m, 9, 10, 1) for m in range(1, 16)],
                                 15, __import__("datetime").time(10, 0)) == 25   # 수능일 open
    cs.append(c(9, 16, 10, 99, 9, 10, 1))
    assert intraday.opening_high(cs) == 25


def test_simple_helpers():
    cs = [c(9, 1, 100, 105, 99, 101, 10), c(9, 2, 101, 103, 95, 96, 20)]
    assert intraday.day_open(cs) == 100
    assert intraday.low_since_open(cs) == 95
    assert intraday.cum_volume(cs) == 30
    assert intraday.day_open([]) is None and intraday.low_since_open([]) is None


class Fake:
    def __init__(self):
        self.calls = []
        base = at(9, 0)
        rows = [(base + timedelta(minutes=i + 1), 10, 11, 9, 10, 1) for i in range(250)]
        self.p1 = page(rows[50:], nb=at(9, 50))      # newest 200
        self.p2 = page(rows[:50], nb=None)

    def get_candles(self, symbol, interval, before=None, count=200, adjusted=True):
        self.calls.append(before)
        return self.p1 if before is None else self.p2


def test_day_candles_joins_pages_and_keeps_only_today():
    f = Fake()
    out = intraday.day_candles(f, "005930", DAY)
    assert len(out) == 250 and out[0].end == at(9, 1)
    assert f.calls == [None, at(9, 50)]
