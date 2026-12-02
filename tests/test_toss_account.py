"""Shared token lock and read-only account methods. No network: respx only."""
from __future__ import annotations

import ast
import fcntl
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from autotrade.toss import client as client_module
from autotrade.toss.auth import TossAuth
from autotrade.toss.client import BASE, RATES, TossClient

ACCOUNT_HEADER = "X-Tossinvest-Account"


class RecordingLimiter:
    def __init__(self):
        self.groups: list[str] = []

    def acquire(self, group: str) -> None:
        assert group in RATES, group
        self.groups.append(group)


def _client(tmp_path, account_seq=7) -> tuple[TossClient, RecordingLimiter]:
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"access_token": "tok", "expires_at": time.time() + 3600}))
    http = httpx.Client()
    limiter = RecordingLimiter()
    return TossClient(TossAuth("id", "sec", path, http), http, limiter, account_seq), limiter


def _query(request) -> dict:
    return parse_qs(urlparse(str(request.url)).query)


def _check(route, limiter, group, path, params, account: bool):
    assert route.call_count == 1
    req = route.calls.last.request
    assert req.method == "GET"
    assert req.url.path == path
    assert _query(req) == params
    if account:
        assert req.headers[ACCOUNT_HEADER] == "7"
    else:
        assert ACCOUNT_HEADER not in req.headers
    assert limiter.groups == [group]


# --- token lock -------------------------------------------------------------

def test_two_auths_one_refresh(tmp_path, respx_mock):
    def issue(request):
        time.sleep(0.2)  # keep the refresh open so the other thread misses the cache too
        return httpx.Response(200, json={"access_token": f"t{route.call_count + 1}",
                                         "expires_in": 86400})
    route = respx_mock.post(f"{BASE}/oauth2/token").mock(side_effect=issue)
    path = tmp_path / "data" / "toss.token.json"  # parent does not exist yet
    auths = [TossAuth("id", "sec", path, httpx.Client()) for _ in range(2)]
    barrier = threading.Barrier(2)

    def run(auth):
        barrier.wait(timeout=5)
        return auth.token()
    with ThreadPoolExecutor(2) as pool:
        tokens = list(pool.map(run, auths, timeout=10))
    assert route.call_count == 1
    assert tokens[0] == tokens[1]
    assert set(json.loads(path.read_text())) == {"access_token", "expires_at"}
    lock = path.with_name(path.name + ".lock")
    assert oct(lock.stat().st_mode & 0o777) == "0o600"


def test_invalidate_keeps_newer_token(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"access_token": "old", "expires_at": time.time() + 3600}))
    auth = TossAuth("id", "sec", path, httpx.Client())
    fd = os.open(f"{path}.lock", os.O_RDWR | os.O_CREAT, 0o600)
    worker = threading.Thread(target=auth.invalidate, args=("old",))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)  # another process is in the middle of a refresh
        worker.start()
        worker.join(timeout=0.2)
        assert worker.is_alive(), "invalidate must wait for the lock"
        assert path.exists()
        path.write_text(json.dumps({"access_token": "newer",
                                    "expires_at": time.time() + 3600}))
    finally:
        os.close(fd)
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert json.loads(path.read_text())["access_token"] == "newer"


def test_token_waits_for_lock_and_rereads_cache(tmp_path, respx_mock):
    route = respx_mock.post(f"{BASE}/oauth2/token").respond(
        json={"access_token": "mine", "expires_in": 86400})
    path = tmp_path / "t.json"
    auth = TossAuth("id", "sec", path, httpx.Client())
    got: list[str] = []
    fd = os.open(f"{path}.lock", os.O_RDWR | os.O_CREAT, 0o600)
    worker = threading.Thread(target=lambda: got.append(auth.token()))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        worker.start()
        worker.join(timeout=0.2)
        assert worker.is_alive(), "token must wait for the lock"
        path.write_text(json.dumps({"access_token": "theirs",
                                    "expires_at": time.time() + 3600}))
    finally:
        os.close(fd)
    worker.join(timeout=5)
    assert got == ["theirs"] and route.call_count == 0


def test_failed_refresh_releases_the_lock(tmp_path, respx_mock):
    respx_mock.post(f"{BASE}/oauth2/token").respond(500, json={})
    path = tmp_path / "t.json"
    with pytest.raises(client_module.TossApiError):
        TossAuth("id", "sec", path, httpx.Client()).token()
    fd = os.open(f"{path}.lock", os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # raises if still held
    finally:
        os.close(fd)


# --- account methods --------------------------------------------------------

def test_get_accounts(tmp_path, respx_mock):
    result = [{"accountNo": "x", "accountSeq": 7, "accountType": "BROKERAGE"}]
    route = respx_mock.get(f"{BASE}/api/v1/accounts").respond(json={"result": result})
    c, limiter = _client(tmp_path, account_seq=None)
    assert c.get_accounts() == result
    _check(route, limiter, "ACCOUNT", "/api/v1/accounts", {}, account=False)


def test_get_holdings(tmp_path, respx_mock):
    result = {"marketValue": {"amount": {"krw": "0", "usd": None}}, "items": []}
    route = respx_mock.get(f"{BASE}/api/v1/holdings").respond(json={"result": result})
    c, limiter = _client(tmp_path)
    assert c.get_holdings() == result
    _check(route, limiter, "ASSET", "/api/v1/holdings", {}, account=True)


def test_get_buying_power(tmp_path, respx_mock):
    route = respx_mock.get(f"{BASE}/api/v1/buying-power").respond(
        json={"result": {"currency": "KRW", "cashBuyingPower": "100000"}})
    c, limiter = _client(tmp_path)
    assert c.get_buying_power("KRW") == "100000"
    _check(route, limiter, "ORDER_INFO", "/api/v1/buying-power", {"currency": ["KRW"]},
           account=True)


def test_get_prices(tmp_path, respx_mock):
    result = [{"symbol": "005930", "lastPrice": "72000", "currency": "KRW"}]
    route = respx_mock.get(f"{BASE}/api/v1/prices").respond(json={"result": result})
    c, limiter = _client(tmp_path)
    assert c.get_prices(["005930", "000660"]) == result
    _check(route, limiter, "MARKET_DATA", "/api/v1/prices",
           {"symbols": ["005930,000660"]}, account=False)


def test_get_prices_batches_200_per_call(tmp_path, respx_mock):
    def reply(request):
        return httpx.Response(200, json={"result": [
            {"symbol": s} for s in _query(request)["symbols"][0].split(",")]})
    route = respx_mock.get(f"{BASE}/api/v1/prices").mock(side_effect=reply)
    c, _ = _client(tmp_path)
    syms = [f"S{i}" for i in range(401)]
    assert [r["symbol"] for r in c.get_prices(syms)] == syms
    assert route.call_count == 3
    assert c.get_prices([]) == [] and route.call_count == 3


def test_list_closed_orders(tmp_path, respx_mock):
    route = respx_mock.get(f"{BASE}/api/v1/orders").respond(json={"result": {
        "orders": [{"orderId": "a"}], "nextCursor": None, "hasNext": False}})
    c, limiter = _client(tmp_path)
    assert c.list_closed_orders(date(2026, 12, 1)) == [{"orderId": "a"}]
    _check(route, limiter, "ORDER_HISTORY", "/api/v1/orders",
           {"status": ["CLOSED"], "from": ["2026-12-01"], "to": ["2026-12-01"],
            "limit": ["100"]}, account=True)


def test_list_closed_orders_follows_cursor(tmp_path, respx_mock):
    route = respx_mock.get(f"{BASE}/api/v1/orders").mock(side_effect=[
        httpx.Response(200, json={"result": {
            "orders": [{"orderId": "a"}], "nextCursor": "c+1=", "hasNext": True}}),
        httpx.Response(200, json={"result": {
            "orders": [{"orderId": "b"}], "nextCursor": None, "hasNext": False}})])
    c, limiter = _client(tmp_path)
    assert c.list_closed_orders(date(2026, 12, 1)) == [{"orderId": "a"}, {"orderId": "b"}]
    first, second = (call.request for call in route.calls)
    assert "cursor" not in _query(first)
    assert _query(second)["cursor"] == ["c+1="]
    assert _query(first)["limit"] == _query(second)["limit"] == ["100"]
    assert second.headers[ACCOUNT_HEADER] == "7"
    assert limiter.groups == ["ORDER_HISTORY"] * 2


def test_list_closed_orders_stops_after_20_pages(tmp_path, respx_mock):
    route = respx_mock.get(f"{BASE}/api/v1/orders").respond(json={"result": {
        "orders": [{"orderId": "a"}], "nextCursor": "again", "hasNext": True}})
    c, _ = _client(tmp_path)
    assert len(c.list_closed_orders(date(2026, 12, 1))) == 20
    assert route.call_count == 20


def test_get_warnings(tmp_path, respx_mock):
    result = [{"warningType": "OVERHEATED"}]
    route = respx_mock.get(f"{BASE}/api/v1/stocks/005930/warnings").respond(
        json={"result": result})
    c, limiter = _client(tmp_path)
    assert c.get_warnings("005930") == result
    _check(route, limiter, "STOCK", "/api/v1/stocks/005930/warnings", {}, account=False)


@pytest.mark.parametrize("symbol", ["", ".", "..", "a/b", "005930?x=1", "<script>", "005930\n"])
def test_get_warnings_rejects_path_characters(tmp_path, respx_mock, symbol):
    c, limiter = _client(tmp_path)
    with pytest.raises(ValueError, match="symbol"):
        c.get_warnings(symbol)
    assert limiter.groups == [] and len(respx_mock.calls) == 0


def test_get_indicator_prices(tmp_path, respx_mock):
    result = [{"symbol": "KOSPI", "lastPrice": "2600.1"}]
    route = respx_mock.get(f"{BASE}/api/v1/market-indicators/prices").respond(
        json={"result": result})
    c, limiter = _client(tmp_path)
    assert c.get_indicator_prices(["KOSPI", "KOSDAQ"]) == result
    _check(route, limiter, "MARKET_INDICATOR", "/api/v1/market-indicators/prices",
           {"symbols": ["KOSPI,KOSDAQ"]}, account=False)


def test_get_price_limits(tmp_path, respx_mock):
    result = {"timestamp": "2026-03-25T09:30:00.123+09:00", "upperLimitPrice": "93000",
              "lowerLimitPrice": "50400", "currency": "KRW"}
    route = respx_mock.get(f"{BASE}/api/v1/price-limits").respond(json={"result": result})
    c, limiter = _client(tmp_path)
    assert c.get_price_limits("005930") == result
    _check(route, limiter, "MARKET_DATA", "/api/v1/price-limits", {"symbol": ["005930"]},
           account=False)


@pytest.mark.parametrize("symbol", ["", "a/b", "005930&x=1", "005930\n"])
def test_get_price_limits_rejects_bad_symbols(tmp_path, respx_mock, symbol):
    c, limiter = _client(tmp_path)
    with pytest.raises(ValueError, match="symbol"):
        c.get_price_limits(symbol)
    assert limiter.groups == [] and len(respx_mock.calls) == 0


def test_account_seq_is_settable(tmp_path, respx_mock):
    route = respx_mock.get(f"{BASE}/api/v1/holdings").respond(json={"result": {"items": []}})
    c, _ = _client(tmp_path, account_seq=None)
    assert c.account_seq is None
    c.account_seq = 7
    assert c.account_seq == 7
    c.get_holdings()
    assert route.calls.last.request.headers[ACCOUNT_HEADER] == "7"


@pytest.mark.parametrize("call", [
    lambda c: c.get_holdings(),
    lambda c: c.get_buying_power("KRW"),
    lambda c: c.list_closed_orders(date(2026, 12, 1)),
])
def test_account_methods_require_account_seq(tmp_path, respx_mock, call):
    c, limiter = _client(tmp_path, account_seq=None)
    with pytest.raises(ValueError, match="TOSS_ACCOUNT_SEQ"):
        call(c)
    assert limiter.groups == [] and len(respx_mock.calls) == 0


def test_new_rate_groups():
    assert {g: RATES.get(g) for g in
            ["ACCOUNT", "ASSET", "ORDER_HISTORY", "MARKET_INDICATOR"]} == {
        "ACCOUNT": 1, "ASSET": 3, "ORDER_HISTORY": 3, "MARKET_INDICATOR": 3}


def test_client_sends_no_mutating_requests():
    source = Path(client_module.__file__).read_text()
    for needle in (".post(", ".put(", ".delete(", ".patch("):
        assert needle not in source
    # also catch generic senders that would take the method as an argument
    called = {n.func.attr for n in ast.walk(ast.parse(source))
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert not called & {"post", "put", "delete", "patch", "request", "send", "stream"}
