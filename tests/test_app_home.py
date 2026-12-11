"""The home dashboard and its graph. Fakes and tmp paths only: no server, no network."""
from __future__ import annotations

import re
import threading
from datetime import date, datetime, timedelta
from decimal import Decimal
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from autotrade.app import history, security
from autotrade.app.account import AccountCache, Fill, Holding, Snapshot
from autotrade.app.charts import line_svg
from autotrade.app.web import create_app, real_cards
from autotrade.toss.auth import TossApiError

KST = ZoneInfo("Asia/Seoul")
D = Decimal
PASSWORD = "correct horse 비밀번호"
LOCAL = "http://localhost"
UNKNOWN = "확인 불가"
LOADING = "아직 계좌 정보를 불러오는 중입니다"
NO_HOLDINGS = "보유 종목이 없습니다"
NO_FILLS = "체결된 내역이 없습니다"
R403 = "토스 연결 거부(403): 집 IP가 바뀌었을 수 있습니다"
AT = datetime(2026, 12, 1, 10, 20, 30, tzinfo=KST)
ZERO_WON = re.compile(r"(?<![\d,.])0원")

SAMSUNG = Holding("005930", "삼성전자", "KR", "KRW", D("10"), D("65000"), D("72000"),
                  D("720000"), D("70000"), D("0.1077"))
APPLE = Holding("AAPL", "애플", "US", "USD", D("1.5"), D("150"), D("140.256"),
                D("294537.6"), D("-20462.4"), D("-0.065"))
KR_FILL = Fill("005930", "삼성전자", "BUY", D("3"), D("70000"),
               datetime(2026, 12, 1, 9, 31, 15, tzinfo=KST), "KRW")
US_FILL = Fill("AAPL", "애플", "SELL", D("0.5"), D("201.5"),
               datetime.fromisoformat("2026-11-30T20:05:00-05:00"), "USD")


def snap(**changes) -> Snapshot:
    fields = dict(total_krw=D("1214537.6"), day_pnl_krw=D("-3500"), cash_krw=D("200000"),
                  holdings=(SAMSUNG, APPLE), fills=(KR_FILL, US_FILL), usd_krw=D("1400"),
                  taken_at=AT, problems=())
    return Snapshot(**{**fields, **changes})


class Clock:
    def __init__(self, now: float):
        self.now = now

    def __call__(self) -> float:
        return self.now


class Fetch:
    def __init__(self, *results):
        self.results = list(results)

    def __call__(self):
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def open_home(cache, now: float = AT.timestamp() + 1) -> TestClient:
    security.set_password(PASSWORD)
    client = TestClient(create_app(cache, clock=Clock(now)), base_url=LOCAL,
                        follow_redirects=False)
    done = client.post("/login", content=urlencode({"password": PASSWORD}),
                       headers={"content-type": "application/x-www-form-urlencoded",
                                "origin": LOCAL})
    assert done.status_code == 303
    return client


def home(snapshot: Snapshot) -> str:
    response = open_home(AccountCache(Fetch(snapshot))).get("/")
    assert response.status_code == 200
    return response.text


def section(text: str, name: str) -> str:
    found = re.search(rf'<section class="card" id="{name}">(.*?)</section>', text, re.S)
    assert found, name
    return found.group(1)


def num(kind: str, text: str) -> str:
    return f'<span class="num {kind}">{text}</span>'


# ------------------------------------------------------------------ values
def test_values_and_signs_for_a_rising_and_a_falling_holding():
    text = home(snap())
    summary = section(text, "summary")
    assert "1,214,538원" in summary
    assert num("down", "-3,500원") in summary
    holdings = section(text, "holdings")
    rising, falling = holdings.split("애플")
    assert "삼성전자" in rising and "005930" in rising
    assert num("up", "+70,000원") in rising and num("up", "+10.77%") in rising
    for part in ("72,000원", "65,000원", "720,000원"):
        assert part in rising
    assert num("down", "-20,462원") in falling and num("down", "-6.50%") in falling
    for part in ("$150.00", "$140.256", "294,538원", "1.5주"):
        assert part in falling
    assert "200,000원" in holdings and "1,400.00원" in holdings
    assert NO_HOLDINGS not in text and UNKNOWN not in text


@pytest.mark.parametrize("value,kind,shown", [
    (D("5000"), "up", "+5,000원"), (D("0"), "flat", "±0원"),
    (D("0.4"), "flat", "±0원"), (D("-0.4"), "flat", "±0원"), (D("-0.5"), "down", "-1원")])
def test_day_pnl_always_has_a_sign(value, kind, shown):
    assert num(kind, shown) in section(home(snap(day_pnl_krw=value)), "summary")


def test_page_order_follows_the_spec():
    text = home(snap())
    places = [text.index(f'id="{name}"')
              for name in ("summary", "holdings", "fills", "auto", "trend")]
    assert places == sorted(places)
    assert "다음 단계에서 열립니다" in section(text, "auto")
    assert "자동 매도" in section(text, "auto")
    assert "평가금액 추이 (입출금 포함)" in section(text, "trend")


def test_footer_refresh_and_data_time():
    text = home(snap())
    assert '<meta http-equiv="refresh" content="60">' in text
    assert "갱신 10:20:30" in text and "2026-12-01 10:20:30" in text
    assert "수익을 보장하지 않는 도구입니다" in text
    assert "<script" not in text and "보기 전용" in text


def test_data_time_is_shown_in_korean_time():
    utc = AT.astimezone(ZoneInfo("UTC"))
    assert "갱신 10:20:30" in home(snap(taken_at=utc))


def test_unknown_amounts_are_never_zero():
    holding = Holding("AAPL", "애플", "US", "USD", None, None, None, None, None, None)
    fill = Fill("AAPL", "애플", "BUY", None, None, None, "USD")
    text = home(snap(total_krw=None, day_pnl_krw=None, cash_krw=None, usd_krw=None,
                     holdings=(holding,), fills=(fill,)))
    assert UNKNOWN in section(text, "summary")
    assert UNKNOWN in section(text, "holdings")
    assert UNKNOWN in section(text, "fills")
    assert not ZERO_WON.search(text)
    assert "$0" not in text and "0주" not in text and "0.00%" not in text


def test_unknown_total_with_known_cash():
    summary = section(home(snap(total_krw=None)), "summary")
    assert UNKNOWN in summary and not ZERO_WON.search(summary)


def test_no_holdings():
    text = home(snap(holdings=(), fills=()))
    assert NO_HOLDINGS in section(text, "holdings")


def test_fills_say_order_date_side_currency_and_korean_time():
    fills = section(home(snap()), "fills")
    assert "주문일" in fills and "2026-12-01" in fills
    assert "매수" in fills and "매도" in fills
    assert "70,000원" in fills and "$201.50" in fills and "201.50원" not in fills
    assert "12-01 09:31" in fills and "12-01 10:05" in fills     # 20:05 New York
    assert "0.5주" in fills and "3주" in fills
    assert NO_FILLS not in fills


def test_no_fills_and_unknown_fills_differ():
    none = section(home(snap(fills=())), "fills")
    assert NO_FILLS in none and UNKNOWN not in none
    unknown = section(home(snap(fills=None)), "fills")
    assert UNKNOWN in unknown and NO_FILLS not in unknown


def test_problems_are_listed():
    problems = ("환율: 요청이 너무 잦습니다", "체결 내역: 토스 오류(500)")
    text = home(snap(problems=problems, fills=None))
    for line in problems:
        assert line in text


def test_names_are_escaped():
    evil = "<script>alert(1)</script>"
    holding = Holding(evil, evil, "KR", "KRW", D("1"), D("1"), D("1"), D("1"), D("0"), D("0"))
    fill = Fill(evil, evil, evil, D("1"), D("1"), None, evil)
    text = home(snap(holdings=(holding,), fills=(fill,)))
    assert "<script" not in text and "&lt;script&gt;" in text


# ------------------------------------------------------------------ stale and missing data
def test_stale_data_shows_the_reason_and_its_time():
    ticks = Clock(0.0)
    cache = AccountCache(Fetch(snap(), TossApiError(403, "x", "rid")), clock=ticks)
    client = open_home(cache)
    assert R403 not in client.get("/").text
    ticks.now += 31
    response = client.get("/")
    assert response.status_code == 200
    assert R403 in response.text
    assert "2026-12-01 10:20:30 기준" in response.text
    assert "1,214,538원" in response.text


@pytest.mark.parametrize("age,shown", [(60, False), (600, True)])
def test_old_data_without_an_error_says_it_is_being_refreshed(age, shown):
    client = open_home(AccountCache(Fetch(snap())), now=AT.timestamp() + age)
    assert ("새 데이터를 불러오는 중입니다" in client.get("/").text) is shown


def test_no_data_at_all_is_still_a_page():
    response = open_home(AccountCache(Fetch(TossApiError(403, "x", "rid")))).get("/")
    assert response.status_code == 200
    text = response.text
    assert R403 in text and LOADING not in text
    for name in ("summary", "holdings", "fills"):
        assert UNKNOWN in section(text, name)
    assert NO_HOLDINGS not in text and NO_FILLS not in text
    assert not ZERO_WON.search(text)
    assert f"갱신 {UNKNOWN}" in text
    assert '<meta http-equiv="refresh" content="60">' in text


def test_a_slow_first_load_renders_a_loading_page():
    release, calls = threading.Event(), []

    def fetch():
        calls.append(1)
        release.wait(5)
        return snap()

    cache = AccountCache(fetch, first_wait=0.05)
    client = open_home(cache)
    try:
        for _ in range(2):
            response = client.get("/")
            assert response.status_code == 200
            assert LOADING in response.text and UNKNOWN in response.text
            assert "가져오지 못했습니다" not in response.text
        assert calls == [1]
    finally:
        release.set()
        with cache._changed:
            assert cache._changed.wait_for(lambda: not cache._refreshing, 5)
    assert "1,214,538원" in client.get("/").text
    # the background refresh recorded it, not the page that happened to show it
    assert history.load() == [(date(2026, 12, 1), 1214538)]


# ------------------------------------------------------------------ history and graph
def test_each_fresh_snapshot_is_recorded_once(monkeypatch):
    recorded = []
    monkeypatch.setattr(history, "record", recorded.append)
    ticks = Clock(0.0)
    first, second = snap(), snap(taken_at=AT + timedelta(minutes=1))
    client = open_home(AccountCache(
        Fetch(first, TossApiError(500, "x", "rid"), second), clock=ticks))
    client.get("/")
    client.get("/")
    assert recorded == [first]
    ticks.now += 31
    client.get("/")                      # failed: nothing new to record
    assert recorded == [first]
    ticks.now += 31
    client.get("/")
    assert recorded == [first, second]


def test_history_write_failure_does_not_break_the_page(monkeypatch, caplog):
    def broken(snapshot):
        raise OSError("/secret/path 123-45-678901")

    monkeypatch.setattr(history, "record", broken)
    response = open_home(AccountCache(Fetch(snap()))).get("/")
    assert response.status_code == 200
    assert "1,214,538원" in response.text and "/secret" not in response.text
    assert "가져오지 못했습니다" not in response.text
    assert "OSError" in caplog.text
    assert "/secret" not in caplog.text and "123-45" not in caplog.text


def test_graph_needs_two_days():
    trend = section(home(snap()), "trend")
    assert "<svg" not in trend and "이틀 이상" in trend


def test_graph_of_the_stored_history():
    history.record(snap(total_krw=D("1000000"), taken_at=AT - timedelta(days=1)))
    trend = section(home(snap()), "trend")
    assert "<svg" in trend and "<polyline" in trend
    for part in ("2026-11-30", "2026-12-01", "1,000,000", "1,214,538"):
        assert part in trend


def test_wide_screens_use_columns():
    css = open_home(AccountCache(Fetch())).get("/static/app.css").text
    assert "@media (min-width: 900px)" in css
    assert "--up: #f04452" in css and "--down: #4593fc" in css   # light palette
    assert "color-scheme: light" in css and "prefers-color-scheme" not in css


# ------------------------------------------------------------------ line_svg
def test_line_svg_needs_two_points():
    assert line_svg([]) == ""
    assert line_svg([(date(2026, 12, 1), 5.0)]) == ""


def polyline(svg: str) -> list[tuple[float, float]]:
    points = re.search(r'<polyline[^>]* points="([^"]+)"', svg).group(1)
    return [tuple(map(float, p.split(","))) for p in points.split()]


def test_line_svg_two_points():
    svg = line_svg([(date(2026, 11, 30), 1000.0), (date(2026, 12, 1), 2500.0)],
                   width=300, height=100)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert 'viewBox="0 0 300 100"' in svg and 'width="100%"' in svg
    for part in ("2026-11-30", "2026-12-01", "최저 1,000", "최고 2,500"):
        assert part in svg
    (x0, y0), (x1, y1) = polyline(svg)
    assert 0 <= x0 < x1 <= 300
    assert 0 <= y1 < y0 <= 100                        # the higher value is higher up


def test_line_svg_flat_series():
    svg = line_svg([(date(2026, 12, d), 7.5) for d in (1, 2, 3)], height=180)
    points = polyline(svg)
    assert len(points) == 3 and len({y for _, y in points}) == 1
    assert 0 < points[0][1] < 180
    assert "최저 7.50" in svg and "nan" not in svg


def test_line_svg_skips_values_that_are_not_numbers():
    day = date(2026, 12, 1)
    assert line_svg([(day, float("nan")), (day, 1.0)]) == ""
    svg = line_svg([(day, 1.0), (day, float("inf")), (day, 2.0)])
    assert len(polyline(svg)) == 2 and "inf" not in svg


def test_line_svg_has_a_readout_for_every_point_without_script():
    svg = line_svg([(date(2026, 12, 1), 70000.0), (date(2026, 12, 2), 71500.0)])
    assert svg.count('class="pt"') == 2
    assert ">2026-12-01 · 70,000원</text>" in svg and ">2026-12-02 · 71,500원</text>" in svg
    assert "<script" not in svg and " on" not in svg.replace(" on-", "")


# ------------------------------------------------------------------ cards
def test_real_cards_sum_holdings():
    cards = real_cards(snap())
    assert cards["pnl"] == D("70000") + D("-20462.4")
    assert cards["bought"] == D("720000") + D("294537.6") - cards["pnl"]
    assert cards["pnl_rate"] == cards["pnl"] / cards["bought"]
    assert cards["value"] == D("1214537.6") and cards["cash"] == D("200000")


def test_real_cards_unknown_when_any_holding_is_unknown():
    unknown = Holding("AAPL", "애플", "US", "USD", D("1"), None, None, D("100"), None, None)
    cards = real_cards(snap(holdings=(SAMSUNG, unknown)))
    assert cards["pnl"] is None and cards["bought"] is None and cards["pnl_rate"] is None
    assert cards["value"] == D("1214537.6") and cards["cash"] == D("200000")
    empty = real_cards(snap(holdings=()))
    assert empty["pnl"] == 0 and empty["bought"] == 0 and empty["pnl_rate"] is None
    assert real_cards(None) is None


def test_real_home_has_a_table_and_no_trade_buttons():
    text = home(snap())
    assert "<table" in section(text, "holdings")
    for title in ("총 평가금액", "총 매입금액", "평가손익", "예수금"):
        assert f'<span class="label">{title}</span>' in section(text, "summary")
    assert "side=SELL" not in text and "/orders/review" not in text
