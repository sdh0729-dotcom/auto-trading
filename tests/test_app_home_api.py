"""/api/home: the real account as JSON for the React app. View only; fakes and tmp paths."""
from __future__ import annotations

import json

from autotrade.app import history
from autotrade.app.account import AccountCache
from autotrade.toss.auth import TossApiError
from tests.test_app_home import (APPLE, AT, D, Fetch, R403, SAMSUNG, TestClient, create_app,
                                 open_home, snap)  # noqa: F401


def api(cache, now=AT.timestamp() + 1):
    return open_home(cache, now).get("/api/home")


def test_needs_a_login_and_answers_401_json():
    c = open_home(AccountCache(Fetch(snap())))
    c.cookies.clear()
    r = c.get("/api/home")
    assert r.status_code == 401 and r.json() == {"ok": False}


def test_figures_holdings_fills_and_history_are_plain_json():
    history.record(snap())
    r = api(AccountCache(Fetch(snap())))
    body = r.json()
    assert r.status_code == 200 and body["ok"] is True and body["reason"] is None
    json.dumps(body)
    s = body["snapshot"]
    assert s["total_krw"] == 1214537.6 and s["cash_krw"] == 200000 and s["day_pnl_krw"] == -3500
    assert [h["symbol"] for h in s["holdings"]] == ["005930", "AAPL"]
    assert [f["side"] for f in s["fills"]] == ["BUY", "SELL"]
    assert body["cards"]["pnl"] == 70000 - 20462.4
    assert body["history"] == [{"d": "2026-12-01", "v": 1214538}]
    assert body["old"] is False and body["loading"] is False


def test_a_failed_read_says_why_and_has_no_snapshot():
    body = api(AccountCache(Fetch(TossApiError(403, "x", "rid")))).json()
    assert body["snapshot"] is None and body["cards"] is None
    assert R403 in (body["reason"] or "")


def test_an_old_snapshot_is_marked_old():
    body = api(AccountCache(Fetch(snap())), now=AT.timestamp() + 600).json()
    assert body["old"] is True


def test_home_is_read_only():
    c = open_home(AccountCache(Fetch(snap())))
    assert c.post("/api/home").status_code in (400, 403, 404, 405, 415)
