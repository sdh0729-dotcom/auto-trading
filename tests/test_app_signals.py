"""The seven readings and the JSON that shows them (stock detail, signal board).
Made-up bars only; the signal is shown as a reference and reaches no order path."""
from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from autotrade.app import market, security, signals, stocks
from autotrade.app.account import KST, AccountCache
from autotrade.app.web import create_app
from autotrade.data.store import save_meta

PASSWORD = "correct horse 비밀번호"
LOCAL = "http://localhost"
FORM = {"content-type": "application/x-www-form-urlencoded", "origin": LOCAL}


def bars(closes, volume=100.0, spread=1.0):
    closes = np.asarray(closes, dtype=float)
    index = pd.date_range("2026-01-01", periods=len(closes), freq="B").date
    return pd.DataFrame({"open": closes, "high": closes + spread, "low": closes - spread,
                         "close": closes, "volume": volume}, index=index)


def rising(n=80):
    return bars(100 + np.arange(n) * 1.0, volume=np.linspace(100, 300, n))


def falling(n=80):
    return bars(300 - np.arange(n) * 1.0, volume=np.linspace(300, 100, n))


# ------------------------------------------------------------------ signals
def test_needs_sixty_bars():
    assert signals.compute(None) is None and signals.compute(bars([])) is None
    assert signals.compute(bars([100] * 59)) == {"status": "insufficient", "have": 59}
    assert signals.compute(bars(100 + np.arange(60.0)))["status"] == "ok"


def test_unusable_bars_do_not_count():
    df = bars(100 + np.arange(65.0))
    df.iloc[:10, df.columns.get_loc("close")] = 0.0
    assert signals.compute(df) == {"status": "insufficient", "have": 55}


def test_a_steady_rise_is_not_a_bear_reading_on_the_trend_lines():
    got = signals.compute(rising())
    kinds = {it["label"]: it["kind"] for it in got["items"]}
    assert kinds["5일 평균이 20일 평균 위"] == "bull"
    assert kinds["20일 평균이 60일 평균 위"] == "bull"
    assert len(got["items"]) == 7


def test_a_steady_fall_reads_bear_on_trend_and_macd_but_oversold_counts_as_bull():
    got = signals.compute(falling())
    kinds = {it["label"].split(" (")[0]: it["kind"] for it in got["items"]}
    assert kinds["5일 평균이 20일 평균 아래"] == "bear" and kinds["20일 평균이 60일 평균 아래"] == "bear"
    assert kinds["MACD 히스토그램 음(-)"] == "bear" and kinds["RSI 과매도"] == "bull"


def test_verdict_thresholds():
    assert [signals.verdict(s) for s in (3, 2, 1, 0, -1, -2, -3)] == [
        "강세", "강세", "중립", "중립", "중립", "약세", "약세"]


def test_each_reading_follows_the_documented_rule():
    base = {"ma5": 10, "ma20": 9, "ma60": 8, "rsi": 50, "macd_hist": 1.0, "bb_pos": 0.5,
            "stoch_k": 50, "vol_ratio": 1.0}
    items, score = signals.readings(base)
    assert [i["kind"] for i in items] == ["bull", "bull", "neu", "bull", "neu", "neu", "neu"]
    assert score == 3
    low = {**base, "ma5": 8, "ma20": 9, "ma60": 10, "rsi": 25, "macd_hist": -1, "bb_pos": 0.1,
           "stoch_k": 10, "vol_ratio": 1.5}
    assert [i["kind"] for i in signals.readings(low)[0]] == [
        "bear", "bear", "bull", "bear", "bull", "bull", "bull"]
    high = {**base, "rsi": 75, "bb_pos": 0.9, "stoch_k": 90, "vol_ratio": 0.5}
    assert [i["kind"] for i in signals.readings(high)[0]][2:] == [
        "bear", "bull", "bear", "bear", "bear"]


def test_a_flat_market_does_not_divide_by_zero():
    got = signals.compute(bars([100.0] * 70, spread=0.0))
    assert got["status"] == "ok"
    series = signals.indicator_series(bars([100.0] * 70, spread=0.0)).iloc[-1]
    assert series["rsi"] == 50 and series["stoch_k"] == 50 and series["bb_pos"] == 0.5


def test_a_reading_never_uses_later_bars():
    """The values of day t are the same whether or not the days after t exist."""
    rng = np.random.default_rng(7)
    df = bars(100 + np.cumsum(rng.normal(0, 2, 150)), volume=rng.uniform(50, 150, 150))
    full = signals.indicator_series(df)
    for cut in (65, 90, 120):
        part = signals.indicator_series(df.iloc[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut])
    # and the verdict at a cut does not move when later bars are rewritten
    changed = df.copy()
    changed.iloc[100:, :] = changed.iloc[100:, :] * 5
    assert signals.compute(df.iloc[:100]) == signals.compute(changed.iloc[:100])


def test_the_warning_text_is_the_required_one():
    assert "비용을 빼면 수익을 내지 못했고" in signals.WARNING
    assert "점수와 이후 수익이 반대로 움직였습니다" in signals.WARNING
    assert "매수·매도 판단에 쓰지 마세요" in signals.WARNING


def test_no_order_path_imports_the_signal():
    app = Path(__file__).parents[1] / "src" / "autotrade"
    users = [p.relative_to(app).as_posix() for p in app.rglob("*.py")
             if re.search(r"from autotrade\.app import \(?[^)]*?\bsignals\b|autotrade\.app\.signals",
                          p.read_text("utf-8"))]
    # only the stock JSON (stocks_api): a view, no engine, rule or account
    assert users == ["app/stocks_api.py"]


# ------------------------------------------------------------------ the stock page
class Page:
    def __init__(self, df):
        self.df = df


class FakeToss:
    def __init__(self, days=80, fail=False):
        self.days, self.fail = days, fail

    def get_prices(self, symbols):
        if self.fail:
            raise RuntimeError("secret detail")
        return [{"symbol": s, "lastPrice": "181", "timestamp": "2026-12-10T10:00:00+09:00",
                 "currency": "KRW"} for s in symbols]

    def get_warnings(self, symbol):
        return []

    def get_candles(self, symbol, interval, count):
        if self.fail:
            raise RuntimeError("secret detail")
        end = pd.Timestamp("2026-12-09", tz="Asia/Seoul")
        stamps = pd.date_range(end=end, periods=self.days, freq="B")
        closes = 100 + np.arange(self.days, dtype=float)
        return Page(pd.DataFrame({"timestamp": stamps, "open": closes, "high": closes + 1,
                                  "low": closes - 1, "close": closes, "volume": 100.0}))


@pytest.fixture(autouse=True)
def fresh():
    stocks.clear_cache()
    yield
    stocks.clear_cache()


def page_for(client, path="/api/stocks/000001"):
    save_meta("kr", pd.DataFrame({"name": ["가나전자"], "delisted": [False]},
                                 index=pd.Index(["000001"], name="symbol")))
    security.set_password(PASSWORD)
    web = TestClient(create_app(AccountCache(type("C", (), {"get": lambda s: (None, "x")})()),
                                client, clock=lambda: datetime(2026, 12, 10, 16, 0,
                                                               tzinfo=KST).timestamp()),
                     base_url=LOCAL, follow_redirects=False)
    assert web.post("/login", content=urlencode({"password": PASSWORD}),
                    headers=FORM).status_code == 303
    return web.get(path)


def test_stock_api_gives_the_signal_with_the_warning():
    r = page_for(FakeToss())
    body = r.json()
    reading = body["signal"]
    assert reading["status"] == "ok" and len(reading["items"]) == 7
    assert reading["date"] == "2026-12-09" and reading["verdict"] in ("강세", "중립", "약세")
    assert reading["comment"] and signals.COMMENT_NOTE
    assert body["signal_warning"] == signals.WARNING
    assert body["quote"]["change"] == 2 and body["price"] == 181      # against the 179 close
    assert "마지막으로 받은 값" in body["session_note"]               # 16:00 on a Thursday
    assert body["toss_failed"] is False


def test_stock_api_says_data_is_short_under_sixty_bars():
    body = page_for(FakeToss(days=30)).json()
    assert body["signal"] == {"status": "insufficient", "have": 30}
    assert body["signal_warning"] == signals.WARNING


def test_stock_api_when_toss_fails_says_only_that():
    r = page_for(FakeToss(fail=True))
    body = r.json()
    assert body["toss_failed"] is True and body["signal"] is None and body["quote"] is None
    assert body["signal_warning"] == signals.WARNING
    assert "secret detail" not in r.text


def test_stock_api_without_a_client_does_not_use_stored_prices_instead():
    body = page_for(None).json()
    assert body["toss_failed"] is True and body["signal"] is None


def test_the_signal_ignores_a_running_days_bar():
    during = market.regular_session_bars(
        pd.DataFrame({"close": [1, 2, 3]}, index=[date(2026, 12, 8), date(2026, 12, 9),
                                                  date(2026, 12, 10)]),
        datetime(2026, 12, 10, 11, 0, tzinfo=KST))
    assert list(during["close"]) == [1, 2]


# ------------------------------------------------------------ the rule-made comment (no AI)
BASE = {"ma5": 110.0, "ma20": 100.0, "ma60": 90.0, "rsi": 50.0, "macd_hist": 1.0,
        "bb_pos": 0.5, "stoch_k": 50.0, "vol_ratio": 1.0}


def comment_of(**changes):
    items, _ = signals.readings({**BASE, **changes})
    return signals.comment(items)


def test_comment_is_two_sentences_and_says_it_is_not_ai_or_advice():
    text = comment_of()
    assert text.count(".") == 2 and "AI" not in text   # two sentences, no pretending
    assert signals.COMMENT_NOTE == "규칙으로 만든 설명입니다. AI의 판단이나 투자 권유가 아닙니다"


def test_comment_trend_sentence_follows_the_two_average_readings():
    both_up = comment_of()
    short_up_only = comment_of(ma60=120.0)
    long_up_only = comment_of(ma5=95.0)
    both_down = comment_of(ma5=95.0, ma60=120.0)
    assert len({both_up, short_up_only, long_up_only, both_down}) == 4
    assert "상승" in both_up and "하락" in both_down


def test_comment_names_how_many_heat_readings_are_hot():
    hot = comment_of(rsi=75.0, stoch_k=90.0, bb_pos=0.9)
    assert "3개" in hot and "과열" in hot
    cold = comment_of(rsi=25.0)
    assert "과매도" in cold
    calm = comment_of()
    assert "과열" in calm and "없" in calm


def test_comment_is_the_same_for_the_same_readings_and_has_no_numbers_from_prices():
    assert comment_of() == comment_of()
    assert not any(ch.isdigit() for ch in comment_of(rsi=75.0, ma5=123456.0)
                   .replace("3개", "").replace("2개", "").replace("1개", ""))


def test_compute_carries_the_comment_for_an_ok_reading():
    got = signals.compute(rising())
    assert got["status"] == "ok" and got["comment"] == signals.comment(got["items"])


# ------------------------------------------------------------ the signal board (/signals)
from autotrade.app import basket, watchlist  # noqa: E402


def board_page(client, in_basket=(), in_watch=(), path="/api/signals"):
    names = {"000001": "가나전자", "000002": "다라화학", "000003": "마바식품"}
    save_meta("kr", pd.DataFrame({"name": list(names.values()), "delisted": [False] * 3},
                                 index=pd.Index(list(names), name="symbol")))
    for code in in_basket:
        assert basket.add(code) is None
    for code in in_watch:
        assert watchlist.add(code) is None
    security.set_password(PASSWORD)
    web = TestClient(create_app(AccountCache(type("C", (), {"get": lambda s: (None, "x")})()),
                                client, clock=lambda: datetime(2026, 12, 10, 16, 0,
                                                               tzinfo=KST).timestamp()),
                     base_url=LOCAL, follow_redirects=False)
    assert web.post("/login", content=urlencode({"password": PASSWORD}),
                    headers=FORM).status_code == 303
    return web, web.get(path)


def test_board_lists_basket_then_watchlist_without_repeats_and_gives_the_warning():
    _, r = board_page(FakeToss(), ["000001"], ["000002", "000001"])
    body = r.json()
    assert body["warning"] == signals.WARNING
    assert [(x["symbol"], x["source"], x["name"]) for x in body["rows"]] == [
        ("000001", "바구니", "가나전자"), ("000002", "관심", "다라화학")]
    assert body["rows"][0]["reading"]["date"] == "2026-12-09"


def expected_reading():
    """What the board must show for FakeToss's bars (the same bars, the same function)."""
    days = FakeToss().get_candles("000001", "1d", 120).df.copy()
    days.index = pd.DatetimeIndex(days["timestamp"].dt.tz_convert(KST)).date
    days = days[["open", "high", "low", "close", "volume"]].astype(float)
    return signals.compute(market.regular_session_bars(
        days, datetime(2026, 12, 10, 16, 0, tzinfo=KST)))


def test_board_rows_carry_verdict_and_score():
    want = expected_reading()
    [row] = board_page(FakeToss(), ["000001"])[1].json()["rows"]
    assert row["reading"]["verdict"] == want["verdict"] and row["reading"]["score"] == want["score"]
    assert row["failed"] is False
    assert not any(w in str(row) for w in ("매수 신호", "매도 신호"))   # never called buy/sell


def test_board_counts_the_verdicts():
    want = expected_reading()["verdict"]
    counts = board_page(FakeToss(), ["000001", "000002"])[1].json()["counts"]
    assert counts == {v: (2 if v == want else 0) for v in ("강세", "중립", "약세")}


def test_board_says_when_nothing_is_picked():
    body = board_page(FakeToss())[1].json()
    assert body["rows"] == [] and body["warning"] == signals.WARNING


def test_board_shows_a_failure_per_row_without_the_reason():
    r = board_page(FakeToss(fail=True), ["000001"])[1]
    [row] = r.json()["rows"]
    assert row["failed"] is True and row["reading"] is None
    assert r.json()["failed"] and "secret detail" not in r.text


def test_board_shows_too_few_bars_per_row():
    [row] = board_page(FakeToss(days=30), ["000001"])[1].json()["rows"]
    assert row["reading"] == {"status": "insufficient", "have": 30}


def test_board_is_read_only_and_the_old_page_only_redirects():
    web, _ = board_page(FakeToss())
    token = web.get("/api/session").json()["csrf"]
    assert web.post("/api/signals", content=urlencode({"csrf": token}),
                    headers=FORM).status_code in (403, 404, 405)
    old = web.get("/signals")
    assert old.status_code == 303 and old.headers["location"] == "/app/signals"
