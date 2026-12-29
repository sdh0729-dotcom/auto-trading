# ruff: noqa: F811  (imported pytest fixtures)
"""/api/dashboard: the AI accounts' performance as JSON for the React dashboard. View only."""
from __future__ import annotations

import json

from tests.test_app_ai import (BEFORE, env, meta, score_file, switched_on, web)  # noqa: F401


def get(web, path="/api/dashboard"):
    return web.http.get(path)


def test_dashboard_needs_a_login_and_answers_401_json(env, web):
    web.http.cookies.clear()
    r = get(web)
    assert r.status_code == 401 and r.json() == {"ok": False}


def test_every_account_is_listed_even_when_nothing_was_bought(env, web):
    r = get(web)
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    names = [a["name"] for a in body["accounts"]]
    assert names == ["ai1", "ai2", "ai3", "ai4", "ai5", "ai6", "d1", "d2", "d3", "d4", "d5"]
    first = body["accounts"][0]
    assert first["on"] is False and first["value"] == 5_000_000 and first["rate"] == 0 and first["curve"] == []
    assert body["start"] == 5_000_000 and body["judge_after"] == 60
    assert body["best"] is None


def test_a_bought_account_shows_value_holdings_and_trades(env, web, meta):
    score_file()
    switched_on(env, web)
    web.app.state.ai["ai1"].step()
    body = get(web).json()
    ai1 = body["accounts"][0]
    assert ai1["on"] is True and ai1["sessions"] >= 1
    assert isinstance(ai1["value"], (int, float)) and ai1["rate"] is not None
    assert [h["name"] for h in ai1["holdings"]] == ["삼성전자"]
    assert ai1["holdings"][0]["quantity"] == 199
    assert ai1["trades"][0]["side"] == "BUY" and ai1["trades"][0]["name"] == "삼성전자"
    assert ai1["curve"] and ai1["curve"][-1]["v"] == ai1["value"]
    assert body["best"]["name"] == "ai1"
    json.dumps(body)                       # plain JSON, no Decimal left over


def test_dashboard_is_read_only(env, web):
    assert web.http.post("/api/dashboard").status_code in (400, 403, 404, 405, 415)
