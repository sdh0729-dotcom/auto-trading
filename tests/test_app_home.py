"""The real account home (/api/home JSON) and its history. Fakes and tmp paths only: no server,
no network. test_app_home_api.py imports the helpers at the top of this file."""
from __future__ import annotations

import threading
from datetime import date, datetime, timedelta
from decimal import Decimal
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from autotrade.app import history, security
from autotrade.app.account import LOADING, AccountCache, Fill, Holding, Snapshot
from autotrade.app.web import create_app, real_cards
from autotrade.toss.auth import TossApiError

KST = ZoneInfo("Asia/Seoul")
D = Decimal
PASSWORD = "correct horse 비밀번호"
LOCAL = "http://localhost"
R403 = "토스 연결 거부(403): 집 IP가 바뀌었을 수 있습니다"
AT = datetime(2026, 12, 1, 10, 20, 30, tzinfo=KST)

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


def api(client_or_cache, now: float = AT.timestamp() + 1):
    """GET /api/home as (response, JSON body)."""
    client = (client_or_cache if isinstance(client_or_cache, TestClient)
              else open_home(client_or_cache, now))
    response = client.get("/api/home")
    assert response.status_code == 200
    return response.json()


def home(snapshot: Snapshot) -> dict:
    return api(AccountCache(Fetch(snapshot)))


# ------------------------------------------------------------------ values
def test_values_and_signs_for_a_rising_and_a_falling_holding():
    body = home(snap())
    s = body["snapshot"]
    assert body["reason"] is None and body["loading"] is False and body["old"] is False
    assert s["total_krw"] == 1214537.6 and s["day_pnl_krw"] == -3500
    assert s["cash_krw"] == 200000 and s["usd_krw"] == 1400
    rising, falling = s["holdings"]
    assert (rising["symbol"], rising["name"], rising["market"]) == ("005930", "삼성전자", "KR")
    assert rising["pnl_krw"] == 70000 and rising["pnl_rate"] == 0.1077
    assert (rising["last_price"], rising["avg_price"], rising["value_krw"]) == (72000, 65000, 720000)
    assert falling["pnl_krw"] == -20462.4 and falling["pnl_rate"] == -0.065
    assert (falling["currency"], falling["avg_price"], falling["last_price"]) == ("USD", 150, 140.256)
    assert falling["value_krw"] == 294537.6 and falling["quantity"] == 1.5


def test_data_time_keeps_its_zone():
    s = home(snap())["snapshot"]
    assert datetime.fromisoformat(s["taken_at"]) == AT
    utc = AT.astimezone(ZoneInfo("UTC"))
    assert datetime.fromisoformat(home(snap(taken_at=utc))["snapshot"]["taken_at"]) == AT


def test_unknown_amounts_are_null_never_zero():
    holding = Holding("AAPL", "애플", "US", "USD", None, None, None, None, None, None)
    fill = Fill("AAPL", "애플", "BUY", None, None, None, "USD")
    body = home(snap(total_krw=None, day_pnl_krw=None, cash_krw=None, usd_krw=None,
                     holdings=(holding,), fills=(fill,)))
    s = body["snapshot"]
    for key in ("total_krw", "day_pnl_krw", "cash_krw", "usd_krw"):
        assert s[key] is None
    for key in ("quantity", "avg_price", "last_price", "value_krw", "pnl_krw", "pnl_rate"):
        assert s["holdings"][0][key] is None
    for key in ("quantity", "avg_price", "filled_at"):
        assert s["fills"][0][key] is None
    assert body["cards"] == {"value": None, "cash": None, "pnl": None, "bought": None,
                             "pnl_rate": None}


def test_unknown_total_with_known_cash():
    body = home(snap(total_krw=None))
    assert body["snapshot"]["total_krw"] is None and body["cards"]["value"] is None
    assert body["cards"]["cash"] == 200000


def test_no_holdings():
    s = home(snap(holdings=(), fills=()))["snapshot"]
    assert s["holdings"] == [] and s["fills"] == []


def test_fills_say_side_currency_quantity_and_the_time():
    kr, us = home(snap())["snapshot"]["fills"]
    assert (kr["side"], kr["currency"], kr["quantity"], kr["avg_price"]) == ("BUY", "KRW", 3, 70000)
    assert (us["side"], us["currency"], us["quantity"], us["avg_price"]) == ("SELL", "USD", 0.5, 201.5)
    assert datetime.fromisoformat(kr["filled_at"]) == KR_FILL.filled_at
    assert datetime.fromisoformat(us["filled_at"]) == US_FILL.filled_at


def test_no_fills_and_unknown_fills_differ():
    assert home(snap(fills=()))["snapshot"]["fills"] == []
    assert home(snap(fills=None))["snapshot"]["fills"] is None


def test_problems_are_listed():
    problems = ("환율: 요청이 너무 잦습니다", "체결 내역: 토스 오류(500)")
    assert home(snap(problems=problems, fills=None))["snapshot"]["problems"] == list(problems)


# ------------------------------------------------------------------ stale and missing data
def test_stale_data_shows_the_reason_and_keeps_the_old_snapshot():
    ticks = Clock(0.0)
    cache = AccountCache(Fetch(snap(), TossApiError(403, "x", "rid")), clock=ticks)
    client = open_home(cache)
    first = api(client)
    assert first["reason"] is None
    ticks.now += 31
    body = api(client)
    assert R403 in body["reason"]
    assert datetime.fromisoformat(body["snapshot"]["taken_at"]) == AT
    assert body["snapshot"]["total_krw"] == 1214537.6 and body["loading"] is False


@pytest.mark.parametrize("age,old", [(60, False), (600, True)])
def test_old_data_without_an_error_is_marked_old(age, old):
    body = api(AccountCache(Fetch(snap())), now=AT.timestamp() + age)
    assert body["old"] is old and body["reason"] is None


def test_no_data_at_all_is_still_an_answer():
    body = api(AccountCache(Fetch(TossApiError(403, "x", "rid"))))
    assert R403 in body["reason"] and body["loading"] is False
    assert body["snapshot"] is None and body["cards"] is None and body["old"] is False


def test_a_slow_first_load_says_loading():
    release, calls = threading.Event(), []

    def fetch():
        calls.append(1)
        release.wait(5)
        return snap()

    cache = AccountCache(fetch, first_wait=0.05)
    client = open_home(cache)
    try:
        for _ in range(2):
            body = api(client)
            assert body["loading"] is True and body["snapshot"] is None
            assert LOADING in body["reason"] and "가져오지 못했습니다" not in body["reason"]
        assert calls == [1]
    finally:
        release.set()
        with cache._changed:
            assert cache._changed.wait_for(lambda: not cache._refreshing, 5)
    assert api(client)["snapshot"]["total_krw"] == 1214537.6
    # the background refresh recorded it, not the call that happened to show the wait
    assert history.load() == [(date(2026, 12, 1), 1214538)]


# ------------------------------------------------------------------ history
def test_each_fresh_snapshot_is_recorded_once(monkeypatch):
    recorded = []
    monkeypatch.setattr(history, "record", recorded.append)
    ticks = Clock(0.0)
    first, second = snap(), snap(taken_at=AT + timedelta(minutes=1))
    client = open_home(AccountCache(
        Fetch(first, TossApiError(500, "x", "rid"), second), clock=ticks))
    api(client)
    api(client)
    assert recorded == [first]
    ticks.now += 31
    api(client)                          # failed: nothing new to record
    assert recorded == [first]
    ticks.now += 31
    api(client)
    assert recorded == [first, second]


def test_history_write_failure_does_not_break_the_answer(monkeypatch, caplog):
    def broken(snapshot):
        raise OSError("/secret/path 123-45-678901")

    monkeypatch.setattr(history, "record", broken)
    response = open_home(AccountCache(Fetch(snap()))).get("/api/home")
    assert response.status_code == 200
    body = response.json()
    assert body["snapshot"]["total_krw"] == 1214537.6 and body["reason"] is None
    assert "/secret" not in response.text
    assert "OSError" in caplog.text
    assert "/secret" not in caplog.text and "123-45" not in caplog.text


def test_history_has_one_point_per_stored_day():
    assert home(snap())["history"] == [{"d": "2026-12-01", "v": 1214538}]
    history.record(snap(total_krw=D("1000000"), taken_at=AT - timedelta(days=1)))
    assert home(snap())["history"] == [{"d": "2026-11-30", "v": 1000000},
                                       {"d": "2026-12-01", "v": 1214538}]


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


def test_the_old_home_page_redirects_to_the_new_app():
    client = open_home(AccountCache(Fetch()))
    r = client.get("/")
    assert r.status_code == 303 and r.headers["location"] == "/app"
