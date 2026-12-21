from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from autotrade.toss.auth import TossAuth
from autotrade.toss.client import BASE, TossApiError, TossClient, make_client_from_env
from autotrade.toss.ratelimit import RateLimiter

OK_EMPTY = {"result": {"candles": [], "nextBefore": None}}


@pytest.fixture
def client(tmp_path, respx_mock):
    respx_mock.post(f"{BASE}/oauth2/token").respond(
        json={"access_token": "tok", "token_type": "Bearer", "expires_in": 86400})
    http = httpx.Client()
    auth = TossAuth("id", "sec", tmp_path / "t.json", http)
    fast = RateLimiter({g: 1e6 for g in
                        ["MARKET_DATA_CHART", "STOCK_ALL", "STOCK", "ORDER_INFO", "MARKET_INFO",
                         "AUTH", "RANKING", "SECTOR"]})
    return TossClient(auth, http, fast, account_seq=7)


def test_token_cached_across_instances(tmp_path, respx_mock):
    route = respx_mock.post(f"{BASE}/oauth2/token").respond(
        json={"access_token": "t1", "token_type": "Bearer", "expires_in": 86400})
    p = tmp_path / "toss.token.json"
    assert TossAuth("id", "sec", p, httpx.Client()).token() == "t1"
    assert TossAuth("id", "sec", p, httpx.Client()).token() == "t1"
    assert route.call_count == 1
    assert oct(p.stat().st_mode & 0o777) == "0o600"
    body = route.calls.last.request.content.decode()
    assert parse_qs(body)["grant_type"] == ["client_credentials"]
    assert set(json.loads(p.read_text())) == {"access_token", "expires_at"}
    assert sorted(f.name for f in tmp_path.iterdir()) == [  # no temp leftovers
        "toss.token.json", "toss.token.json.lock"]


def test_token_refreshed_near_expiry(tmp_path, respx_mock):
    p = tmp_path / "toss.token.json"
    p.write_text(json.dumps({"access_token": "old", "expires_at": time.time() + 200}))
    route = respx_mock.post(f"{BASE}/oauth2/token").respond(
        json={"access_token": "new", "token_type": "Bearer", "expires_in": 86400})
    assert TossAuth("id", "sec", p, httpx.Client()).token() == "new"
    assert route.call_count == 1
    assert json.loads(p.read_text())["access_token"] == "new"


def test_token_reused_when_far_from_expiry(tmp_path, respx_mock):
    p = tmp_path / "toss.token.json"
    p.write_text(json.dumps({"access_token": "old", "expires_at": time.time() + 3600}))
    route = respx_mock.post(f"{BASE}/oauth2/token").respond(json={})
    assert TossAuth("id", "sec", p, httpx.Client()).token() == "old"
    assert route.call_count == 0


def test_token_error_oauth2_format(tmp_path, respx_mock):
    respx_mock.post(f"{BASE}/oauth2/token").respond(
        401, json={"error": "invalid_client", "error_description": "bad"})
    with pytest.raises(TossApiError) as e:
        TossAuth("id", "sec-value", tmp_path / "t.json", httpx.Client()).token()
    assert e.value.status == 401 and e.value.code == "invalid_client"
    assert "sec-value" not in str(e.value)


def test_candles_parsed_and_sorted(respx_mock, client):
    route = respx_mock.get(f"{BASE}/api/v1/candles").respond(json={"result": {"candles": [
        {"timestamp": "2026-03-25T00:00:00+09:00", "openPrice": "71600", "highPrice": "72300", "lowPrice": "71500", "closePrice": "72000", "volume": "3521000", "currency": "KRW"},
        {"timestamp": "2026-03-24T00:00:00+09:00", "openPrice": "71200", "highPrice": "71800", "lowPrice": "71000", "closePrice": "71600", "volume": "2984000", "currency": "KRW"}],
        "nextBefore": "2026-03-24T00:00:00+09:00"}})
    page = client.get_candles("005930", "1d")
    assert list(page.df["close"]) == [71600.0, 72000.0]
    assert list(page.df.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert page.df["timestamp"].is_monotonic_increasing
    assert page.df["timestamp"].dt.tz is not None
    assert page.df["volume"].dtype == float
    assert page.next_before.isoformat() == "2026-03-24T00:00:00+09:00"
    req = route.calls.last.request
    q = parse_qs(urlparse(str(req.url)).query)
    assert q == {"symbol": ["005930"], "interval": ["1d"], "count": ["200"], "adjusted": ["true"]}
    assert req.headers["Authorization"] == "Bearer tok"


def test_candles_empty(respx_mock, client):
    respx_mock.get(f"{BASE}/api/v1/candles").respond(json=OK_EMPTY)
    page = client.get_candles("005930", "1d")
    assert page.df.empty and page.next_before is None
    assert list(page.df.columns) == ["timestamp", "open", "high", "low", "close", "volume"]


def test_before_plus_sign_encoded(respx_mock, client):
    route = respx_mock.get(f"{BASE}/api/v1/candles").respond(json=OK_EMPTY)
    client.get_candles("005930", "1d", before=datetime.fromisoformat("2026-03-25T09:00:00+09:00"))
    url = str(route.calls.last.request.url)
    assert "before=2026-03-25T09%3A00%3A00%2B09%3A00" in url
    assert "+09" not in url


def test_adjusted_false(respx_mock, client):
    route = respx_mock.get(f"{BASE}/api/v1/candles").respond(json=OK_EMPTY)
    client.get_candles("005930", "1d", adjusted=False)
    assert "adjusted=false" in str(route.calls.last.request.url)


def test_429_retry_after(respx_mock, client, monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    respx_mock.get(f"{BASE}/api/v1/candles").mock(side_effect=[
        httpx.Response(429, headers={"Retry-After": "2"}, json={"error": {"requestId": "r", "code": "rate-limited", "message": ""}}),
        httpx.Response(200, json=OK_EMPTY)])
    client.get_candles("005930", "1d")
    assert 2 in sleeps


def test_429_gives_up_after_5(respx_mock, client, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    route = respx_mock.get(f"{BASE}/api/v1/candles").respond(
        429, headers={"Retry-After": "1"}, json={"error": {"requestId": "r", "code": "rate-limited", "message": ""}})
    with pytest.raises(TossApiError) as e:
        client.get_candles("005930", "1d")
    assert e.value.status == 429 and route.call_count == 5


def test_error_has_no_secret(respx_mock, client):
    respx_mock.get(f"{BASE}/api/v1/candles").respond(404, json={"error": {"requestId": "r1", "code": "stock-not-found", "message": ""}})
    with pytest.raises(TossApiError) as e:
        client.get_candles("XXXX", "1d")
    assert e.value.code == "stock-not-found" and e.value.request_id == "r1" and e.value.status == 404
    assert "sec" not in str(e.value) and "tok" not in str(e.value)


def test_list_stocks(respx_mock, client):
    route = respx_mock.get(f"{BASE}/api/v1/stocks/all").respond(json={"result": [
        {"symbol": "005930", "name": "삼성전자", "securityType": "STOCK", "isCommonShare": True, "isinCode": "KR7005930003"},
        {"symbol": "069500", "name": "KODEX 200", "securityType": "ETF", "isCommonShare": True, "isinCode": "KR7069500007"}]})
    df = client.list_stocks("KOSPI", security_type="ETF")
    assert list(df.columns) == ["symbol", "name", "security_type", "is_common_share", "isin"]
    assert list(df["symbol"]) == ["005930", "069500"]
    assert list(df["isin"])[1] == "KR7069500007"
    q = parse_qs(urlparse(str(route.calls.last.request.url)).query)
    assert q == {"market": ["KOSPI"], "status": ["ACTIVE"], "securityType": ["ETF"]}


def test_commissions_and_exchange_rate(respx_mock, client):
    c = respx_mock.get(f"{BASE}/api/v1/commissions").respond(json={"result": [
        {"marketCountry": "KR", "commissionRate": "0.00015", "startDate": "2026-01-01", "endDate": None}]})
    r = respx_mock.get(f"{BASE}/api/v1/exchange-rate").respond(json={"result": {
        "baseCurrency": "USD", "quoteCurrency": "KRW", "rate": "1380.5"}})
    assert client.get_commissions()[0]["commissionRate"] == "0.00015"
    assert c.calls.last.request.headers["X-Tossinvest-Account"] == "7"
    assert client.get_exchange_rate()["rate"] == "1380.5"
    q = parse_qs(urlparse(str(r.calls.last.request.url)).query)
    assert q == {"baseCurrency": ["USD"], "quoteCurrency": ["KRW"]}


def test_commissions_requires_account_seq(tmp_path, respx_mock):
    http = httpx.Client()
    c = TossClient(TossAuth("id", "sec", tmp_path / "t.json", http), http, RateLimiter({"ORDER_INFO": 6}))
    with pytest.raises(ValueError, match="TOSS_ACCOUNT_SEQ"):
        c.get_commissions()


def test_ratelimiter_spaces_calls(monkeypatch):
    now = [100.0]
    sleeps = []
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    monkeypatch.setattr("time.sleep", lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s)))
    rl = RateLimiter({"STOCK_ALL": 1, "MARKET_DATA_CHART": 20})
    rl.acquire("STOCK_ALL")
    rl.acquire("STOCK_ALL")
    assert sleeps == [pytest.approx(1.0)]
    rl.acquire("MARKET_DATA_CHART")  # other group unaffected
    assert len(sleeps) == 1
    with pytest.raises(KeyError):
        rl.acquire("NOPE")


def test_make_client_from_env_missing(monkeypatch, tmp_path):
    monkeypatch.setattr("autotrade.toss.client.load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("TOSS_CLIENT_ID", raising=False)
    monkeypatch.setenv("TOSS_CLIENT_SECRET", "super-secret")
    with pytest.raises(RuntimeError, match="TOSS_CLIENT_ID") as e:
        make_client_from_env(tmp_path / "t.json")
    assert "super-secret" not in str(e.value)
    monkeypatch.setenv("TOSS_CLIENT_ID", "cid")
    monkeypatch.delenv("TOSS_CLIENT_SECRET")
    with pytest.raises(RuntimeError, match="TOSS_CLIENT_SECRET"):
        make_client_from_env(tmp_path / "t.json")


def test_make_client_from_env_ok(monkeypatch, tmp_path):
    monkeypatch.setattr("autotrade.toss.client.load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("TOSS_CLIENT_ID", "cid")
    monkeypatch.setenv("TOSS_CLIENT_SECRET", "csec")
    assert isinstance(make_client_from_env(tmp_path / "t.json"), TossClient)


def test_rate_table_pinned():
    from autotrade.toss.client import RATES
    assert RATES == {"MARKET_DATA_CHART": 20, "MARKET_DATA": 15, "STOCK_ALL": 1, "STOCK": 5,
                     "ORDER_INFO": 6, "MARKET_INFO": 3, "AUTH": 5,
                     "ACCOUNT": 1, "ASSET": 3, "ORDER_HISTORY": 3, "MARKET_INDICATOR": 3,
                     "STOCK_TRADING_TREND": 8, "RANKING": 1, "SECTOR": 1,
                     "ORDER": 1, "CONDITIONAL_ORDER": 1, "CONDITIONAL_ORDER_HISTORY": 1}


def test_5xx_retried_with_exponential_backoff(respx_mock, client, monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    route = respx_mock.get(f"{BASE}/api/v1/candles").mock(side_effect=[
        httpx.Response(500, json={}), httpx.Response(502, json={}),
        httpx.Response(503, json={}), httpx.Response(200, json=OK_EMPTY)])
    assert client.get_candles("005930", "1d").df.empty
    assert route.call_count == 4 and sleeps == [1, 2, 4]


def test_5xx_gives_up_after_5(respx_mock, client, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    route = respx_mock.get(f"{BASE}/api/v1/candles").respond(500, json={})
    with pytest.raises(TossApiError) as e:
        client.get_candles("005930", "1d")
    assert e.value.status == 500 and route.call_count == 5


def test_timeouts_retried_then_raised(respx_mock, client, monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    respx_mock.get(f"{BASE}/api/v1/candles").mock(side_effect=[
        httpx.ReadTimeout("slow"), httpx.Response(200, json=OK_EMPTY)])
    assert client.get_candles("005930", "1d").df.empty and sleeps == [1]
    route = respx_mock.get(f"{BASE}/api/v1/exchange-rate").mock(
        side_effect=httpx.ConnectTimeout("down"))
    with pytest.raises(httpx.TimeoutException):
        client.get_exchange_rate()
    assert route.call_count == 5


def test_401_drops_token_cache_and_refetches_once(tmp_path, respx_mock):
    tokens = respx_mock.post(f"{BASE}/oauth2/token").mock(side_effect=[
        httpx.Response(200, json={"access_token": "t1", "expires_in": 86400}),
        httpx.Response(200, json={"access_token": "t2", "expires_in": 86400})])
    seen = []

    def candles(request):
        seen.append(request.headers["Authorization"])
        if request.headers["Authorization"] == "Bearer t1":
            return httpx.Response(401, json={"error": {"code": "invalid-token"}})
        return httpx.Response(200, json=OK_EMPTY)
    respx_mock.get(f"{BASE}/api/v1/candles").mock(side_effect=candles)
    http = httpx.Client()
    path = tmp_path / "t.json"
    c = TossClient(TossAuth("id", "sec", path, http), http,
                   RateLimiter({"MARKET_DATA_CHART": 1e6}))
    assert c.get_candles("005930", "1d").df.empty
    assert seen == ["Bearer t1", "Bearer t2"] and tokens.call_count == 2
    assert json.loads(path.read_text())["access_token"] == "t2"


def test_401_twice_raises(tmp_path, respx_mock):
    respx_mock.post(f"{BASE}/oauth2/token").respond(
        json={"access_token": "t", "expires_in": 86400})
    route = respx_mock.get(f"{BASE}/api/v1/candles").respond(
        401, json={"error": {"code": "invalid-token"}})
    http = httpx.Client()
    c = TossClient(TossAuth("id", "sec", tmp_path / "t.json", http), http,
                   RateLimiter({"MARKET_DATA_CHART": 1e6}))
    with pytest.raises(TossApiError) as e:
        c.get_candles("005930", "1d")
    assert e.value.status == 401 and route.call_count == 2


def test_401_keeps_a_newer_token_from_another_process(tmp_path, respx_mock):
    path = tmp_path / "t.json"
    auth = TossAuth("id", "sec", path, httpx.Client())
    path.write_text(json.dumps({"access_token": "newer", "expires_at": time.time() + 3600}))
    auth.invalidate("stale")                    # not the cached token -> cache kept
    assert json.loads(path.read_text())["access_token"] == "newer"
    auth.invalidate("newer")
    assert not path.exists()


def test_get_stocks_batches_200_symbols_per_call(respx_mock, client):
    def reply(request):
        syms = parse_qs(urlparse(str(request.url)).query)["symbols"][0].split(",")
        return httpx.Response(200, json={"result": [
            {"symbol": s, "englishName": f"E {s}", "leverageFactor": "-3" if s == "S7" else "1"}
            for s in syms]})
    route = respx_mock.get(f"{BASE}/api/v1/stocks").mock(side_effect=reply)
    rows = client.get_stocks([f"S{i}" for i in range(450)])
    assert route.call_count == 3
    assert len(rows) == 450 and rows[7]["leverageFactor"] == "-3"


def test_get_rankings_sends_the_documented_query(respx_mock, client):
    route = respx_mock.get(f"{BASE}/api/v1/rankings").respond(
        json={"result": {"rankedAt": None, "rankings": []}})
    assert client.get_rankings("MARKET_TRADING_VOLUME", "KR", "realtime", 50) == {
        "rankedAt": None, "rankings": []}
    q = parse_qs(urlparse(str(route.calls.last.request.url)).query)
    assert q == {"type": ["MARKET_TRADING_VOLUME"], "marketCountry": ["KR"],
                 "duration": ["realtime"], "count": ["50"]}


@pytest.mark.parametrize("args", [("NOPE",), ("MARKET_TRADING_VOLUME", "JP"),
                                  ("MARKET_TRADING_VOLUME", "KR", "2d"),
                                  ("MARKET_TRADING_VOLUME", "KR", "1d", 101)])
def test_get_rankings_refuses_unknown_values(client, args):
    with pytest.raises(ValueError):
        client.get_rankings(*args)


def test_ratelimiter_is_thread_safe(monkeypatch):
    """Concurrent callers of one group are spaced one interval apart, and a group that is
    waiting does not hold up another group."""
    clock = threading.Lock()
    now = [100.0]
    real_sleep = time.sleep

    def sleep(s):
        until = now[0] + s
        real_sleep(0.002)                 # lets other threads in while this one waits
        with clock:
            now[0] = max(now[0], until)

    passed = []

    def monotonic():
        value = now[0]
        real_sleep(0.0005)                # widens the read-then-write window
        return value

    monkeypatch.setattr("time.monotonic", monotonic)
    monkeypatch.setattr("time.sleep", sleep)
    rl = RateLimiter({"STOCK_ALL": 1, "MARKET_DATA_CHART": 20})
    barrier = threading.Barrier(8)

    def call():
        barrier.wait()
        rl.acquire("STOCK_ALL")
        passed.append(now[0])

    threads = [threading.Thread(target=call) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(passed) == 8
    assert now[0] >= 100.0 + 7 - 1e-9     # 8 calls at 1/s take at least 7 s


def _app_client(tmp_path, monkeypatch, **kwargs) -> TossClient:
    monkeypatch.setattr("autotrade.toss.client.load_dotenv", lambda *a, **k: None)
    monkeypatch.setenv("TOSS_CLIENT_ID", "cid")
    monkeypatch.setenv("TOSS_CLIENT_SECRET", "csec")
    monkeypatch.delenv("TOSS_ACCOUNT_SEQ", raising=False)
    return make_client_from_env(tmp_path / "t.json", **kwargs)


def test_make_client_defaults_are_unchanged(tmp_path, monkeypatch):
    c = _app_client(tmp_path, monkeypatch)
    assert c._http.timeout == httpx.Timeout(30.0)
    assert (c._max_attempts, c._max_retry_wait) == (5, None)


def test_make_client_with_short_limits(tmp_path, monkeypatch):
    c = _app_client(tmp_path, monkeypatch, timeout=10.0, max_attempts=2,
                    max_retry_wait=10.0)
    assert c._http.timeout == httpx.Timeout(10.0)
    assert c._auth._http is c._http                       # the token request too
    assert (c._max_attempts, c._max_retry_wait) == (2, 10.0)


def _limited_client(tmp_path, respx_mock, monkeypatch, **kwargs):
    respx_mock.post(f"{BASE}/oauth2/token").respond(
        json={"access_token": "tok", "expires_in": 86400})
    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    http = httpx.Client()
    c = TossClient(TossAuth("id", "sec", tmp_path / "t.json", http), http,
                   RateLimiter({"ACCOUNT": 1e9}), **kwargs)
    return c, sleeps


@pytest.mark.parametrize("failure", [httpx.ConnectTimeout("t"), httpx.Response(500),
                                     httpx.Response(429), httpx.Response(401)])
def test_two_attempts_only(tmp_path, respx_mock, monkeypatch, failure):
    c, _ = _limited_client(tmp_path, respx_mock, monkeypatch,
                           max_attempts=2, max_retry_wait=10.0)
    route = respx_mock.get(f"{BASE}/api/v1/accounts").mock(
        side_effect=[failure, failure, failure])
    with pytest.raises((TossApiError, httpx.TimeoutException)):
        c.get_accounts()
    assert route.call_count == 2


@pytest.mark.parametrize("retry_after", ["11", "3600", "inf", "nan"])
def test_long_retry_after_is_not_waited_for(tmp_path, respx_mock, monkeypatch, retry_after):
    c, sleeps = _limited_client(tmp_path, respx_mock, monkeypatch,
                                max_attempts=2, max_retry_wait=10.0)
    route = respx_mock.get(f"{BASE}/api/v1/accounts").respond(
        429, headers={"Retry-After": retry_after})
    with pytest.raises(TossApiError) as e:
        c.get_accounts()
    assert e.value.status == 429
    assert route.call_count == 1 and sleeps == []


def test_default_client_still_waits_the_full_retry_after(tmp_path, respx_mock, monkeypatch):
    c, sleeps = _limited_client(tmp_path, respx_mock, monkeypatch)
    respx_mock.get(f"{BASE}/api/v1/accounts").mock(side_effect=[
        httpx.Response(429, headers={"Retry-After": "60"}),
        httpx.Response(200, json={"result": []})])
    assert c.get_accounts() == []
    assert sleeps == [60]


def test_make_client_bad_account_seq_is_not_echoed(tmp_path, monkeypatch):
    _app_client(tmp_path, monkeypatch)
    monkeypatch.setenv("TOSS_ACCOUNT_SEQ", "123-45-678901")
    with pytest.raises(ValueError, match="TOSS_ACCOUNT_SEQ") as e:
        make_client_from_env(tmp_path / "t.json")
    assert "123-45" not in str(e.value)
    assert e.value.__suppress_context__ and e.value.__cause__ is None
