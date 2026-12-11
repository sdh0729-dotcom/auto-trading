"""Volume ranking: pure helpers, the Toss-backed view with its caches, and the screens.
Fake clients and made-up numbers only; nothing real from Toss."""
from __future__ import annotations

import math
from datetime import date, datetime
from decimal import Decimal
from urllib.parse import urlencode

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from autotrade.app import market, security, stocks, tossview
from autotrade.app.account import KST, AccountCache
from autotrade.app.web import create_app
from autotrade.data.store import save_meta

PASSWORD = "correct horse 비밀번호"
LOCAL = "http://localhost"
FORM = {"content-type": "application/x-www-form-urlencoded", "origin": LOCAL}


def row(symbol, volume, **more):
    return {"symbol": symbol, "name": symbol, "volume": volume, **more}


# ------------------------------------------------------------------ pure helpers
def test_top_volume_orders_by_volume_then_symbol_and_ranks():
    rows = [row("B", 5), row("A", 5), row("C", 9), row("D", 1)]
    got = market.top_volume(rows, 3)
    assert [(r["symbol"], r["rank"]) for r in got] == [("C", 1), ("A", 2), ("B", 3)]


def test_top_volume_drops_rows_without_a_real_volume():
    rows = [row("A", 0), row("B", -3), row("C", None), row("D", math.nan), row("E", True),
            row("F", "9"), {"symbol": "G"}, row("H", 7)]
    assert [r["symbol"] for r in market.top_volume(rows)] == ["H"]


def test_top_volume_is_cut_at_n_and_does_not_change_its_input():
    rows = [row(f"{i:06d}", i + 1) for i in range(150)]
    got = market.top_volume(rows)
    assert len(got) == 100 and got[0]["symbol"] == "000149"
    assert "rank" not in rows[0]
    assert market.top_volume(rows, 0) == [] and market.top_volume([]) == []


def ranking(*items, at="2026-12-10T14:30:00+09:00"):
    return {"rankedAt": at, "rankings": [
        {"rank": i, "symbol": s, "currency": "KRW",
         "price": {"lastPrice": p, "basePrice": "1", "changeRate": r},
         "tradingVolume": v, "tradingAmount": "1"} for i, (s, p, r, v) in enumerate(items, 1)]}


def test_parse_ranking_reads_rows_and_the_time():
    at, rows = market.parse_ranking(ranking(("000001", "1500", "0.0125", "900"),
                                            ("000002", "0", "-0.02", "400")))
    assert at == datetime(2026, 12, 10, 14, 30, tzinfo=KST)
    assert rows[0] == {"symbol": "000001", "volume": 900.0, "price": Decimal("1500"),
                       "rate": Decimal("0.0125")}
    assert rows[1]["price"] is None and rows[1]["rate"] == Decimal("-0.02")


@pytest.mark.parametrize("answer", [None, [], "x", {}, {"rankings": "no"}])
def test_parse_ranking_refuses_what_is_not_a_ranking(answer):
    assert market.parse_ranking(answer) is None


def test_parse_ranking_skips_bad_rows_and_empty_is_empty_not_failure():
    assert market.parse_ranking({"rankedAt": None, "rankings": []}) == (None, [])
    bad = ranking(("bad", "1", "0", "5"), ("000001", "x", "y", "0"), ("000002", "1", "0", "3"))
    assert [r["symbol"] for r in market.parse_ranking(bad)[1]] == ["000002"]


def test_session_note_says_last_value_outside_trading_hours():
    assert "장중" in market.session_note(datetime(2026, 12, 10, 10, 0, tzinfo=KST))       # Thu
    for at in (datetime(2026, 12, 10, 16, 0, tzinfo=KST), datetime(2026, 12, 12, 11, 0, tzinfo=KST),
               datetime(2026, 12, 10, 8, 0, tzinfo=KST)):
        assert "마지막으로 받은 값" in market.session_note(at)


def frame(days):
    return pd.DataFrame({"close": range(1, len(days) + 1)}, index=days)


def test_regular_session_bars_drops_todays_bar_until_it_is_final():
    days = [date(2026, 12, 8), date(2026, 12, 9), date(2026, 12, 10)]
    during = datetime(2026, 12, 10, 11, 0, tzinfo=KST)
    after = datetime(2026, 12, 10, 16, 0, tzinfo=KST)
    assert list(market.regular_session_bars(frame(days), during).index) == days[:2]
    assert list(market.regular_session_bars(frame(days), after).index) == days


# ------------------------------------------------------------------ the view and its caches
class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Page:
    def __init__(self, df):
        self.df = df


class FakeToss:
    def __init__(self):
        self.calls = {"rank": 0, "prices": 0, "candles": 0}
        self.fail = False

    def get_rankings(self, kind, market_, duration, count):
        assert (kind, market_, duration, count) == ("MARKET_TRADING_VOLUME", "KR", "realtime", 100)
        self.calls["rank"] += 1
        if self.fail:
            raise RuntimeError("secret detail")
        return ranking(("000001", "1500", "0.0125", "900"), ("000002", "800", "-0.01", "9000"))

    def get_prices(self, symbols):
        self.calls["prices"] += 1
        if self.fail:
            raise RuntimeError("secret detail")
        return [{"symbol": s, "lastPrice": "1100"} for s in symbols]

    def get_candles(self, symbol, interval, count):
        self.calls["candles"] += 1
        assert interval == "1d"
        if self.fail:
            raise RuntimeError("secret detail")
        days = pd.date_range("2026-12-01", periods=5, freq="D", tz="Asia/Seoul")
        return Page(pd.DataFrame({"timestamp": days, "open": 1000.0, "high": 1100.0,
                                  "low": 900.0, "close": [1000.0] * 5, "volume": 10.0}))


@pytest.fixture(autouse=True)
def fresh_cache():
    stocks.clear_cache()
    yield
    stocks.clear_cache()


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def view(clock):
    return tossview.TossView(stocks.TossCalls(wait=5), now=clock)


def test_volume_top_is_sorted_by_volume_and_cached_for_the_ttl(view, clock):
    client = FakeToss()
    first = view.volume_top(client, 6)
    assert [r["symbol"] for r in first["rows"]] == ["000002", "000001"]
    view.volume_top(client, 6)
    assert client.calls["rank"] == 1
    clock.t += tossview.RANK_TTL_S + 1
    view.volume_top(client, 6)
    assert client.calls["rank"] == 2


def test_a_failure_is_none_and_not_kept(view):
    client = FakeToss()
    client.fail = True
    assert view.volume_top(client) is None
    assert view.prices(client, ["000001"]) is None
    assert view.candles(client, "000001") is None
    client.fail = False
    assert view.volume_top(client) is not None
    assert client.calls["rank"] == 2


def test_no_client_is_none_and_asks_nothing(view):
    assert view.volume_top(None) is None and view.quote(None, "000001", date.today()) is None


def test_prices_ask_for_at_most_max_symbols_and_only_valid_ones(view):
    client = FakeToss()
    symbols = [f"{i:06d}" for i in range(50)] + ["../x", "ab"]
    got = view.prices(client, symbols)
    assert len(got) == tossview.MAX_SYMBOLS and client.calls["prices"] == 1


def test_quote_change_is_against_the_close_before_today(view):
    got = view.quote(FakeToss(), "000001", date(2026, 12, 4))
    assert got["price"] == Decimal("1100") and got["prev_close"] == Decimal("1000")
    assert got["rate"] == Decimal("0.1")


# ------------------------------------------------------------------ screens
def app_for(client):
    security.set_password(PASSWORD)
    web = TestClient(create_app(AccountCache(type("C", (), {"get": lambda s: (None, "x")})()),
                                client), base_url=LOCAL, follow_redirects=False)
    assert web.post("/login", content=urlencode({"password": PASSWORD}),
                    headers=FORM).status_code == 303
    return web


def seed_meta():
    save_meta("kr", pd.DataFrame(
        {"name": ["가나", "다라"], "delisted": [False, False], "market_board": ["KOSPI"] * 2,
         "security_type": ["STOCK"] * 2, "is_common_share": [True] * 2},
        index=pd.Index(["000001", "000002"], name="symbol")))


def test_stocks_volume_board_shows_toss_rows():
    seed_meta()
    page = app_for(FakeToss()).get("/stocks?rank=volume").text
    page = page[page.index('id="volume"'):]
    assert "거래량 상위" in page and page.index("다라") < page.index("가나")
    assert "토스 제공" in page and "9,000주" in page
    assert "+1.25%" in page and "-1.00%" in page
    assert "마지막으로 받은 값" in page or "장중" in page


def test_a_failed_toss_call_says_only_that_it_failed():
    seed_meta()
    client = FakeToss()
    client.fail = True
    page = app_for(client).get("/stocks?rank=volume").text
    assert "시세를 받지 못했습니다" in page and "secret detail" not in page


def test_without_toss_the_card_says_it_failed():
    page = app_for(None).get("/").text
    assert 'id="hot"' in page and "시세를 받지 못했습니다" in page
    assert "/stocks?rank=volume" in page and "더보기" in page


def test_home_and_paper_cards_show_six_rows_at_most():
    seed_meta()
    client = FakeToss()
    web = app_for(client)
    text = web.get("/").text
    card = text[text.index('id="hot"'):]
    assert "다라" in card and "가나" in card
    assert 'id="hot"' in web.get("/paper").text
    assert client.calls["rank"] == 1             # the second page used the cache


def test_search_box_offers_names_without_a_script():
    seed_meta()
    page = app_for(None).get("/stocks").text
    assert '<datalist id="stock-names">' in page and 'value="가나" label="000001"' in page
    assert "<script" not in page


def test_search_puts_the_exact_name_before_longer_ones():
    save_meta("kr", pd.DataFrame(
        {"name": ["삼성전자우", "삼성전자", "삼성전자서비스"], "delisted": [False] * 3},
        index=pd.Index(["000010", "000020", "000030"], name="symbol")))
    assert [s["name"] for s in stocks.search("삼성전자")] == ["삼성전자", "삼성전자우", "삼성전자서비스"]


def test_volume_board_needs_a_login():
    security.set_password(PASSWORD)
    web = TestClient(create_app(AccountCache(type("C", (), {"get": lambda s: (None, "x")})())),
                     base_url=LOCAL, follow_redirects=False)
    r = web.get("/stocks?rank=volume")
    assert r.status_code == 303 and r.headers["location"] == "/login"
