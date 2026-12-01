"""Account snapshot, cache and value history. No network: a fake client and a tmp data root."""
from __future__ import annotations

import dataclasses
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pytest

from autotrade.app import history
from autotrade.app.account import (LOADING, AccountCache, AccountError, Fill, Holding,
                                   Snapshot, fetch_snapshot, resolve_account_seq)
from autotrade.data.store import data_root, save_meta
from autotrade.toss.auth import TossApiError

KST = ZoneInfo("Asia/Seoul")
TODAY = date(2026, 12, 1)
ACCOUNT_NO = "98765432109"   # fake; must never leave get_accounts()
D = Decimal


@pytest.fixture(autouse=True)
def no_env_seq(monkeypatch):
    monkeypatch.delenv("TOSS_ACCOUNT_SEQ", raising=False)


def item(symbol="005930", name="삼성전자", country="KR", currency="KRW", qty="10",
         avg="65000", last="72000", value="720000", pnl="70000", rate="0.1077"):
    return {"symbol": symbol, "name": name, "marketCountry": country, "currency": currency,
            "quantity": qty, "lastPrice": last, "averagePurchasePrice": avg,
            "marketValue": {"amount": value}, "profitLoss": {"amount": pnl, "rate": rate},
            "dailyProfitLoss": {"amount": "0", "rate": "0"}}


def overview(items=(), mv=("0", None), day=("0", None)):
    return {"items": list(items), "marketValue": {"amount": {"krw": mv[0], "usd": mv[1]}},
            "dailyProfitLoss": {"amount": {"krw": day[0], "usd": day[1]}, "rate": "0"}}


US_ITEM = item("AAPL", "애플", "US", "USD", qty="2", avg="150", last="200.5", value="401",
               pnl="101", rate="0.3367")


def mixed():
    return overview([item(), US_ITEM], mv=("720000", "401"), day=("5000", "-3.5"))


def order(symbol="005930", side="BUY", currency="KRW", filled="3", price="70000",
          at="2026-12-01T09:31:15.000+09:00", status="FILLED"):
    return {"symbol": symbol, "side": side, "currency": currency, "status": status,
            "execution": {"filledQuantity": filled, "averageFilledPrice": price,
                          "filledAt": at}}


class FakeClient:
    """Any attribute set to an exception instance is raised by the matching call."""

    def __init__(self, holdings=None, krw="100000", usd="0", rate="1400", orders=(),
                 accounts=None, account_seq=7, mid=None):
        self.holdings = overview() if holdings is None else holdings
        self.krw, self.usd, self.rate, self.orders = krw, usd, rate, orders
        self.accounts, self.mid = accounts, mid
        self.account_seq = account_seq
        self.calls: list = []

    def _out(self, call, value):
        self.calls.append(call)
        if isinstance(value, Exception):
            raise value
        return value

    def get_accounts(self):
        return self._out("accounts", self.accounts)

    def get_holdings(self):
        return self._out("holdings", self.holdings)

    def get_buying_power(self, currency):
        return self._out(f"cash-{currency}", self.krw if currency == "KRW" else self.usd)

    def get_exchange_rate(self):
        value = self.rate if isinstance(self.rate, Exception) else {"rate": self.rate}
        if self.mid is not None:
            value["midRate"] = self.mid
        return self._out("rate", value)

    def list_closed_orders(self, day):
        return self._out(("orders", day), self.orders)


def boom(status=500):
    return TossApiError(status, "x", "rid")


# --- snapshot -----------------------------------------------------------------

def test_totals_with_kr_and_us_holdings():
    client = FakeClient(mixed(), krw="100000", usd="10.5")
    snap = fetch_snapshot(client, TODAY)
    assert snap.usd_krw == D("1400")
    assert snap.cash_krw == D("100000") + D("10.5") * 1400
    assert snap.total_krw == D("720000") + D("401") * 1400 + D("100000") + D("10.5") * 1400
    assert snap.day_pnl_krw == D("5000") + D("-3.5") * 1400
    kr, us = snap.holdings
    assert kr == Holding("005930", "삼성전자", "KR", "KRW", D("10"), D("65000"), D("72000"),
                         D("720000"), D("70000"), D("0.1077"))
    # prices stay in the trade currency; value and profit are converted to KRW
    assert (us.name, us.market, us.currency) == ("애플", "US", "USD")
    assert (us.quantity, us.avg_price, us.last_price) == (D("2"), D("150"), D("200.5"))
    assert (us.value_krw, us.pnl_krw, us.pnl_rate) == (D("561400"), D("141400"), D("0.3367"))
    assert client.calls.count("rate") == 1
    assert ("orders", TODAY) in client.calls
    assert snap.fills == ()
    assert snap.taken_at.utcoffset() == timedelta(hours=9)


def test_empty_holdings_and_null_usd_needs_no_rate():
    client = FakeClient(overview(), krw="100000", usd="0")
    snap = fetch_snapshot(client, TODAY)
    assert snap.holdings == () and snap.fills == ()
    assert snap.total_krw == snap.cash_krw == D("100000")
    assert snap.day_pnl_krw == 0
    assert snap.usd_krw is None
    assert "rate" not in client.calls


def test_zero_usd_strings_need_no_rate():
    client = FakeClient(overview(mv=("0", "0.00"), day=("0", "0")), usd="0.00",
                        rate=boom())
    assert fetch_snapshot(client, TODAY).total_krw == D("100000")
    assert "rate" not in client.calls


def test_usd_cash_alone_fetches_the_rate():
    client = FakeClient(overview(), krw="1000", usd="2")
    assert fetch_snapshot(client, TODAY).total_krw == D("3800")
    assert client.calls.count("rate") == 1


@pytest.mark.parametrize("part", ["krw", "usd"])
def test_buying_power_failure_keeps_holdings(part):
    client = FakeClient(mixed(), **{part: boom()})
    snap = fetch_snapshot(client, TODAY)
    assert snap.total_krw is None and snap.cash_krw is None
    assert len(snap.holdings) == 2
    assert snap.holdings[1].value_krw == D("561400")
    assert snap.day_pnl_krw == D("100")


@pytest.mark.parametrize("rate", [boom(), "0", None, "abc"])
def test_rate_failure_only_blanks_what_needs_it(rate):
    snap = fetch_snapshot(FakeClient(mixed(), usd="0", rate=rate), TODAY)
    assert snap.usd_krw is None
    assert snap.total_krw is None and snap.day_pnl_krw is None
    assert snap.cash_krw == D("100000")          # no USD cash, so no rate needed
    kr, us = snap.holdings
    assert kr.value_krw == D("720000")
    assert us.value_krw is None and us.pnl_krw is None
    assert us.last_price == D("200.5")


def test_mid_rate_is_used_for_valuation_when_present():
    snap = fetch_snapshot(FakeClient(mixed(), usd="10", rate="1400", mid="1390"), TODAY)
    assert snap.usd_krw == D("1390")
    assert snap.cash_krw == D("100000") + 10 * 1390
    assert snap.total_krw == D("720000") + 401 * 1390 + D("100000") + 10 * 1390
    assert snap.day_pnl_krw == D("5000") + D("-3.5") * 1390
    assert snap.holdings[1].value_krw == D("401") * 1390
    assert snap.holdings[1].pnl_krw == D("101") * 1390


@pytest.mark.parametrize("response", [{"rate": "1400"}, {"rate": "1400", "midRate": None}])
def test_rate_is_used_without_a_mid_rate(response):
    client = FakeClient(overview(), usd="1")
    client.get_exchange_rate = lambda: response
    assert fetch_snapshot(client, TODAY).usd_krw == D("1400")


@pytest.mark.parametrize("mid", ["0", "abc"])
def test_an_unreadable_mid_rate_is_not_replaced(mid):
    snap = fetch_snapshot(FakeClient(overview(), usd="1", mid=mid), TODAY)
    assert snap.usd_krw is None and snap.total_krw is None
    assert snap.problems == ("환율: 토스 응답을 처리하지 못했습니다",)


def test_missing_amounts_are_none_not_zero():
    broken = item()
    broken["marketValue"] = {}
    broken["lastPrice"] = "NaN"
    data = {"items": [broken], "marketValue": {"amount": {"usd": None}}}
    snap = fetch_snapshot(FakeClient(data), TODAY)
    assert snap.total_krw is None and snap.day_pnl_krw is None
    assert snap.holdings[0].value_krw is None and snap.holdings[0].last_price is None


def test_null_usd_total_with_a_us_holding_is_unknown():
    data = overview([US_ITEM], mv=("0", None), day=("0", None))
    snap = fetch_snapshot(FakeClient(data), TODAY)
    assert snap.total_krw is None and snap.day_pnl_krw is None


def test_unknown_currency_holding_blanks_totals():
    odd = item("X", "기타", "JP", "JPY")
    snap = fetch_snapshot(FakeClient(overview([odd], mv=("0", None))), TODAY)
    assert snap.total_krw is None and snap.day_pnl_krw is None
    assert snap.holdings[0].value_krw is None


@pytest.mark.parametrize("error", [boom(403), httpx.ConnectError("down")])
def test_holdings_failure_fails_the_whole_fetch(error):
    with pytest.raises(type(error)):
        fetch_snapshot(FakeClient(error), TODAY)


def test_fills_names_and_filtering():
    save_meta("kr", pd.DataFrame({"name": ["카카오", None]},
                                 index=pd.Index(["035720", "000001"], name="symbol")))
    orders = [
        order("005930"),                                          # name from holdings
        order("035720", "SELL", status="CANCELED", filled="1"),   # name from stored meta
        order("000001", price=None, at=None),                     # empty meta name
        order("TSLA", currency="USD", price="250.5"),             # no US meta file
        order("005930", status="CANCELED", filled="0", price=None, at=None),
    ]
    snap = fetch_snapshot(FakeClient(overview([item()], mv=("720000", None)),
                                     orders=orders), TODAY)
    assert [f.name for f in snap.fills] == ["삼성전자", "카카오", "000001", "TSLA"]
    assert snap.fills[0] == Fill("005930", "삼성전자", "BUY", D("3"), D("70000"),
                                 datetime(2026, 12, 1, 9, 31, 15, tzinfo=KST), "KRW")
    assert [f.currency for f in snap.fills] == ["KRW", "KRW", "KRW", "USD"]
    assert snap.fills[1].side == "SELL" and snap.fills[1].quantity == D("1")
    assert snap.fills[2].avg_price is None and snap.fills[2].filled_at is None
    assert snap.fills[3].avg_price == D("250.5")


def test_orders_failure_is_unknown_not_empty():
    snap = fetch_snapshot(FakeClient(orders=boom()), TODAY)
    assert snap.fills is None
    assert snap.total_krw == D("100000")


def test_fetch_resolves_a_missing_account_seq():
    client = FakeClient(accounts=[account(3)], account_seq=None)
    snap = fetch_snapshot(client, TODAY)
    assert client.account_seq == 3
    assert client.calls[:2] == ["accounts", "holdings"]
    assert ACCOUNT_NO not in repr(snap)


def test_dataclasses_are_frozen_and_have_no_account_number():
    snap = fetch_snapshot(FakeClient(), TODAY)
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.total_krw = D("1")
    for cls in (Holding, Fill, Snapshot):
        assert not any("account" in f.name for f in dataclasses.fields(cls))


# --- partial failures are named ------------------------------------------------

BUSY = "요청이 너무 잦습니다"
UNREADABLE = "토스 응답을 처리하지 못했습니다"


def test_a_complete_snapshot_has_no_problems():
    snap = fetch_snapshot(FakeClient(mixed(), usd="1"), TODAY)
    assert snap.problems == ()


@pytest.mark.parametrize("error,reason", [
    (boom(403), "토스 연결 거부(403): 집 IP가 바뀌었을 수 있습니다"),
    (boom(429), BUSY),
    (boom(500), "토스 오류(500)"),
    (httpx.ReadTimeout("slow"), "토스에 연결하지 못했습니다"),
    (KeyError("cashBuyingPower"), UNREADABLE),
])
@pytest.mark.parametrize("part,label", [
    ("krw", "매수 가능 금액"), ("usd", "매수 가능 금액"), ("rate", "환율"),
    ("orders", "체결 내역")])
def test_each_failed_part_is_named_with_its_reason(part, label, error, reason):
    snap = fetch_snapshot(FakeClient(mixed(), **{part: error}), TODAY)
    assert snap.problems == (f"{label}: {reason}",)
    assert len(snap.holdings) == 2


def test_all_failed_parts_are_listed_once_each():
    client = FakeClient(mixed(), krw=boom(429), usd=boom(429), rate=boom(500),
                        orders=httpx.ConnectError("down"))
    assert fetch_snapshot(client, TODAY).problems == (
        f"매수 가능 금액: {BUSY}", "환율: 토스 오류(500)",
        "체결 내역: 토스에 연결하지 못했습니다")


@pytest.mark.parametrize("part,value,label", [
    ("krw", "abc", "매수 가능 금액"), ("usd", None, "매수 가능 금액"),
    ("rate", "0", "환율"), ("rate", None, "환율"),
    ("orders", [{"symbol": "005930"}], "체결 내역")])
def test_unreadable_values_are_named_too(part, value, label):
    snap = fetch_snapshot(FakeClient(mixed(), **{part: value}), TODAY)
    assert snap.problems == (f"{label}: {UNREADABLE}",)


def test_problems_never_repeat_error_text():
    secret = TossApiError(500, f"body-{ACCOUNT_NO}", "token-secret")
    client = FakeClient(mixed(), krw=secret, usd=ValueError(ACCOUNT_NO), rate=secret,
                        orders=RuntimeError("Bearer token-secret"))
    text = " ".join(fetch_snapshot(client, TODAY).problems)
    assert ACCOUNT_NO not in text and "secret" not in text and "body" not in text


def test_cache_gives_no_reason_for_a_partial_failure():
    client = FakeClient(krw=boom(429))
    cache = AccountCache(lambda: fetch_snapshot(client, TODAY))
    got, reason = cache.get()
    assert reason is None
    assert got.total_krw is None and got.problems == (f"매수 가능 금액: {BUSY}",)


# --- account sequence ---------------------------------------------------------

def account(seq, kind="BROKERAGE"):
    return {"accountNo": ACCOUNT_NO, "accountSeq": seq, "accountType": kind}


def test_env_account_seq_wins_without_a_request(monkeypatch):
    monkeypatch.setenv("TOSS_ACCOUNT_SEQ", "5")
    client = FakeClient(accounts=boom())
    assert resolve_account_seq(client) == 5
    assert client.calls == []


def test_invalid_env_account_seq_is_not_echoed(monkeypatch):
    monkeypatch.setenv("TOSS_ACCOUNT_SEQ", "123-45-secret")
    with pytest.raises(AccountError) as e:
        resolve_account_seq(FakeClient())
    assert "TOSS_ACCOUNT_SEQ" in str(e.value)
    assert "secret" not in str(e.value)
    assert e.value.__cause__ is None and e.value.__suppress_context__


def test_single_brokerage_account_is_used():
    client = FakeClient(accounts=[account(1, "PENSION_SAVINGS"), account(2)])
    assert resolve_account_seq(client) == 2


@pytest.mark.parametrize("accounts", [
    [], [account(1, "PENSION_SAVINGS")], [account(1), account(2)]])
def test_zero_or_several_brokerage_accounts_name_the_variable(accounts):
    with pytest.raises(AccountError) as e:
        resolve_account_seq(FakeClient(accounts=accounts))
    assert "TOSS_ACCOUNT_SEQ" in str(e.value)
    assert ACCOUNT_NO not in str(e.value)


# --- cache --------------------------------------------------------------------

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Fetch:
    def __init__(self, *results):
        self.results, self.calls = list(results), 0

    def __call__(self):
        self.calls += 1
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def snap(total=D("100"), at=datetime(2026, 12, 1, 10, 0, tzinfo=KST)):
    return Snapshot(total, D("0"), D("100"), (), (), None, at)


R403 = "토스 연결 거부(403): 집 IP가 바뀌었을 수 있습니다"


def test_cache_reuses_a_good_snapshot_within_ttl():
    clock, first, second = Clock(), snap(D("1")), snap(D("2"))
    fetch = Fetch(first, second)
    cache = AccountCache(fetch, clock=clock)
    assert cache.get() == (first, None)
    clock.now += 29.9
    assert cache.get() == (first, None) and fetch.calls == 1
    clock.now += 0.2
    assert cache.get() == (second, None) and fetch.calls == 2


def test_cache_serves_last_good_with_reason_after_403_and_waits_ttl():
    clock, first, third = Clock(), snap(D("1")), snap(D("3"))
    fetch = Fetch(first, boom(403), third)
    cache = AccountCache(fetch, ttl=30.0, clock=clock)
    cache.get()
    clock.now += 31
    assert cache.get() == (first, R403)
    clock.now += 29
    assert cache.get() == (first, R403) and fetch.calls == 2
    clock.now += 2
    assert cache.get() == (third, None) and fetch.calls == 3


@pytest.mark.parametrize("error,reason", [
    (boom(403), R403),
    (boom(429), "요청이 너무 잦습니다"),
    (boom(500), "토스 오류(500)"),
    (boom(401), "토스 오류(401)"),
    (httpx.ReadTimeout("slow"), "토스에 연결하지 못했습니다"),
    (httpx.ConnectError("down"), "토스에 연결하지 못했습니다"),
    (AccountError("TOSS_ACCOUNT_SEQ를 설정해 주십시오"), "TOSS_ACCOUNT_SEQ를 설정해 주십시오"),
    (KeyError(ACCOUNT_NO), "토스 응답을 처리하지 못했습니다"),
])
def test_cache_reasons_with_no_data_yet(error, reason):
    clock = Clock()
    fetch = Fetch(error)
    cache = AccountCache(fetch, clock=clock)
    assert cache.get() == (None, reason)
    assert cache.get() == (None, reason) and fetch.calls == 1


def test_cache_runs_one_fetch_at_a_time():
    calls = []
    release = threading.Event()

    def fetch():
        calls.append(1)
        release.wait(5)
        return snap()

    cache = AccountCache(fetch)
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(cache.get) for _ in range(4)]
        time.sleep(0.1)
        release.set()
        results = [f.result(5) for f in futures]
    assert len(calls) == 1
    assert results == [(snap(), None)] * 4


def test_cache_ttl_counts_from_the_end_of_a_slow_fetch():
    clock, calls = Clock(), []

    def fetch():
        calls.append(1)
        clock.now += 100
        raise boom(500)

    cache = AccountCache(fetch, clock=clock)
    cache.get()
    cache.get()
    assert len(calls) == 1


class Stuck:
    """A fetch whose calls after the first `ready` ones block until `release` is set, then
    return or raise `outcome`."""

    def __init__(self, outcome, ready=()):
        self.outcome, self.ready, self.calls = outcome, list(ready), 0
        self.entered, self.release = threading.Event(), threading.Event()

    def __call__(self):
        self.calls += 1
        if self.ready:
            r = self.ready.pop(0)
        else:
            self.entered.set()
            self.release.wait(5)
            r = self.outcome
        if isinstance(r, BaseException):
            raise r
        return r


@pytest.mark.parametrize("earlier,reason", [((), None), ((boom(403),), R403)])
def test_cache_answers_at_once_while_a_refresh_is_stuck(earlier, reason):
    clock, old, new = Clock(), snap(D("1")), snap(D("2"))
    fetch = Stuck(new, ready=(old, *earlier))
    cache = AccountCache(fetch, clock=clock)
    for _ in range(1 + len(earlier)):
        cache.get()
        clock.now += 31
    with ThreadPoolExecutor(2) as pool:
        try:
            refresher = pool.submit(cache.get)
            assert fetch.entered.wait(2)
            assert pool.submit(cache.get).result(1) == (old, reason)
            assert not refresher.done()
        finally:
            fetch.release.set()
        assert refresher.result(2) == (new, None)
    assert cache.get() == (new, None)
    assert fetch.calls == 2 + len(earlier)


@pytest.mark.parametrize("outcome,expected", [
    (snap(D("4")), (snap(D("4")), None)), (boom(403), (None, R403))])
def test_cache_first_callers_wait_for_the_result(outcome, expected):
    fetch = Stuck(outcome)
    cache = AccountCache(fetch)
    with ThreadPoolExecutor(4) as pool:
        try:
            futures = [pool.submit(cache.get) for _ in range(4)]
            assert fetch.entered.wait(2)
            time.sleep(0.1)
            assert not any(f.done() for f in futures)
        finally:
            fetch.release.set()
        assert [f.result(2) for f in futures] == [expected] * 4
    assert fetch.calls == 1


def test_cache_is_not_stuck_after_a_raising_refresh():
    clock, old, new = Clock(), snap(D("1")), snap(D("2"))
    fetch = Fetch(old, boom(500), new)
    cache = AccountCache(fetch, clock=clock)
    cache.get()
    clock.now += 31
    assert cache.get() == (old, "토스 오류(500)")
    clock.now += 31
    assert cache.get() == (new, None)


class Abort(BaseException):
    pass


def test_cache_recovers_when_the_fetch_is_aborted():
    """Not an Exception: it reaches the caller, and a waiter takes over the refresh."""
    good = snap(D("5"))
    calls, entered, release = [], threading.Event(), threading.Event()

    def fetch():
        calls.append(1)
        if len(calls) == 1:
            entered.set()
            release.wait(5)
            raise Abort
        return good

    cache = AccountCache(fetch)
    with ThreadPoolExecutor(2) as pool:
        try:
            first = pool.submit(cache.get)
            assert entered.wait(2)
            waiter = pool.submit(cache.get)
            time.sleep(0.1)
            assert not waiter.done()
        finally:
            release.set()
        with pytest.raises(Abort):
            first.result(2)
        assert waiter.result(2) == (good, None)
    assert len(calls) == 2


# --- background refresh (first_wait) ------------------------------------------

def idle(cache):
    """Wait for the background refresh to finish, so no test leaves a thread behind."""
    with cache._changed:
        assert cache._changed.wait_for(lambda: not cache._refreshing, 5)


def test_background_first_load_gives_up_waiting_but_keeps_one_fetch():
    new = snap(D("2"))
    fetch = Stuck(new)
    cache = AccountCache(fetch, first_wait=0.05)
    try:
        with ThreadPoolExecutor(4) as pool:
            results = [f.result(2) for f in [pool.submit(cache.get) for _ in range(4)]]
        assert results == [(None, LOADING)] * 4
        assert cache.get() == (None, LOADING)
        assert fetch.calls == 1
    finally:
        fetch.release.set()
    idle(cache)
    assert cache.get() == (new, None) and fetch.calls == 1


@pytest.mark.parametrize("outcome,expected", [
    (snap(D("4")), (snap(D("4")), None)), (boom(403), (None, R403))])
def test_background_first_load_returns_as_soon_as_the_fetch_ends(outcome, expected):
    fetch = Stuck(outcome)
    cache = AccountCache(fetch, first_wait=30)
    with ThreadPoolExecutor(1) as pool:
        try:
            first = pool.submit(cache.get)
            assert fetch.entered.wait(2)
            assert not first.done()
        finally:
            fetch.release.set()
        assert first.result(2) == expected
    assert cache.get() == expected and fetch.calls == 1


@pytest.mark.parametrize("earlier,reason", [((), None), ((boom(403),), R403)])
def test_background_serves_the_snapshot_at_once_while_refreshing(earlier, reason):
    clock, old, new = Clock(), snap(D("1")), snap(D("2"))
    fetch = Stuck(new, ready=(old, *earlier))
    cache = AccountCache(fetch, clock=clock, first_wait=30)
    for _ in range(1 + len(earlier)):
        cache.get()
        idle(cache)
        clock.now += 31
    try:
        # in this very thread: it would not get here before the release if it fetched
        assert cache.get() == (old, reason)
        assert fetch.entered.wait(2) and not fetch.release.is_set()
        clock.now += 100
        assert cache.get() == (old, reason)
        assert fetch.calls == 2 + len(earlier)
    finally:
        fetch.release.set()
    idle(cache)
    assert cache.get() == (new, None)
    assert fetch.calls == 2 + len(earlier)


def test_background_slow_retry_after_a_failure_keeps_its_reason():
    clock, new = Clock(), snap(D("2"))
    fetch = Stuck(new, ready=(boom(403),))
    cache = AccountCache(fetch, clock=clock, first_wait=0.05)
    cache.get()
    idle(cache)
    clock.now += 31
    try:
        assert cache.get() == (None, R403)          # the retry outlasts first_wait
        assert fetch.entered.wait(2)
        assert cache.get() == (None, R403)
        assert fetch.calls == 2
    finally:
        fetch.release.set()
    idle(cache)
    assert cache.get() == (new, None)


def test_background_failure_keeps_the_last_snapshot():
    clock, old = Clock(), snap(D("1"))
    cache = AccountCache(Fetch(old, boom(403)), clock=clock, first_wait=30)
    assert cache.get() == (old, None)
    clock.now += 31
    cache.get()
    idle(cache)
    assert cache.get() == (old, R403)


def test_background_aborted_fetch_is_logged_by_type_and_retried(caplog):
    good = snap(D("5"))
    results = [Abort(ACCOUNT_NO), good]

    def fetch():
        r = results.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r

    cache = AccountCache(fetch, first_wait=30)
    assert cache.get() == (None, LOADING)
    idle(cache)
    assert cache.get() == (good, None)
    idle(cache)
    deadline = time.monotonic() + 2
    while "Abort" not in caplog.text and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "Abort" in caplog.text and ACCOUNT_NO not in caplog.text


def test_background_thread_that_cannot_start_leaves_the_cache_usable(monkeypatch):
    good = snap(D("5"))
    cache = AccountCache(Fetch(good), first_wait=30)

    def refuse(self):
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as m:
        m.setattr(threading.Thread, "start", refuse)
        with pytest.raises(RuntimeError):
            cache.get()
    assert cache.get() == (good, None)


@pytest.mark.parametrize("first_wait", [None, 30])
def test_on_fresh_sees_each_new_snapshot_before_it_is_served(first_wait):
    clock, first, third = Clock(), snap(D("1")), snap(D("3"))
    cache = AccountCache(Fetch(first, boom(500), third), clock=clock, first_wait=first_wait)
    seen = []
    cache.on_fresh = lambda s: seen.append((s, cache._snapshot))
    for _ in range(3):
        cache.get()
        idle(cache)
        clock.now += 31
    assert seen == [(first, None), (third, first)]


def test_a_failing_on_fresh_is_logged_by_type_and_changes_nothing(caplog):
    def broken(snapshot):
        raise OSError("/secret/path")

    good = snap(D("5"))
    cache = AccountCache(Fetch(good), on_fresh=broken)
    assert cache.get() == (good, None)
    assert "OSError" in caplog.text and "/secret" not in caplog.text


# --- history ------------------------------------------------------------------

def history_path():
    return data_root() / "app" / "value-history.json"


def at(day, hour=10):
    return datetime(2026, 12, day, hour, 0, tzinfo=KST)


def test_history_empty_without_a_file():
    assert history.load() == []
    assert not history_path().exists()


def test_history_last_of_day_wins_sorted_and_rounded():
    history.record(snap(D("200"), at(2)))
    history.record(snap(D("100"), at(1)))
    history.record(snap(D("150.5"), at(1, 15)))
    assert history.load() == [(date(2026, 12, 1), 151), (date(2026, 12, 2), 200)]
    assert json.loads(history_path().read_text()) == {"2026-12-01": 151, "2026-12-02": 200}
    assert [p.name for p in history_path().parent.iterdir()] == ["value-history.json"]


def test_history_uses_the_korean_date():
    history.record(snap(D("5"), datetime(2026, 12, 1, 16, 0, tzinfo=timezone.utc)))
    assert history.load() == [(date(2026, 12, 2), 5)]


def test_history_skips_an_unknown_total():
    history.record(snap(None, at(1)))
    assert not history_path().exists()
    history.record(snap(D("7"), at(1)))
    history.record(snap(None, at(1, 15)))
    assert history.load() == [(date(2026, 12, 1), 7)]


BROKEN = [b"{not json", b"[1, 2]", b'{"yesterday": 1}', b'{"2026-12-01": "1"}',
          b'{"2026-12-01": true}', b"\xff\xfe"]


@pytest.mark.parametrize("content", BROKEN)
def test_history_load_leaves_a_broken_file_alone(content):
    history_path().parent.mkdir(parents=True)
    history_path().write_bytes(content)
    assert history.load() == []
    assert history_path().read_bytes() == content
    assert [p.name for p in history_path().parent.iterdir()] == ["value-history.json"]


@pytest.mark.parametrize("content", BROKEN)
def test_history_record_renames_a_broken_file(content):
    history_path().parent.mkdir(parents=True)
    history_path().write_bytes(content)
    history.record(snap(D("9"), at(1)))
    assert history.load() == [(date(2026, 12, 1), 9)]
    backup = history_path().with_name("value-history.json.broken")
    assert backup.read_bytes() == content


def test_history_skipped_total_does_not_touch_a_broken_file():
    history_path().parent.mkdir(parents=True)
    history_path().write_bytes(b"{")
    history.record(snap(None, at(1)))
    assert history_path().read_bytes() == b"{"


def test_history_failed_write_keeps_the_old_file(monkeypatch):
    history.record(snap(D("1"), at(1)))

    def fail(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(history.os, "replace", fail)
    with pytest.raises(OSError):
        history.record(snap(D("2"), at(2)))
    assert history.load() == [(date(2026, 12, 1), 1)]
    assert [p.name for p in history_path().parent.iterdir()] == ["value-history.json"]


def test_history_concurrent_records_lose_nothing():
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda d: history.record(snap(D(d), at(d))), range(1, 29)))
    assert [v for _, v in history.load()] == list(range(1, 29))
