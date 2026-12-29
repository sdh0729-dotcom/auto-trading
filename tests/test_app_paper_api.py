"""/api/paper (the paper account, view only) and POST /api/paper/stop (the emergency stop,
the same function as the old page). Orders and the auto rules stay on their old pages."""
from __future__ import annotations

import json

from autotrade.app.paper import control
from autotrade.bot import account

from tests.test_app_paper_pages import (Web, STOCK, env, meta, section)  # noqa: F401
from tests.test_app_ai import web  # noqa: F401


def post_stop(w, csrf=True):
    from urllib.parse import urlencode
    from tests.test_app_paper_pages import FORM
    fields = {"csrf": w.csrf} if csrf else {}
    return w.http.post("/api/paper/stop", content=urlencode(fields), headers=FORM)


def test_paper_api_needs_a_login(env, web):
    web.http.cookies.clear()
    r = web.http.get("/api/paper")
    assert r.status_code == 401 and r.json() == {"ok": False}


def test_paper_api_shows_the_account_the_engine_state_and_links_nothing_to_secrets(env, web):
    r = web.http.get("/api/paper")
    assert r.status_code == 200
    body = r.json()
    json.dumps(body)
    assert body["ok"] and body["live"] is True and body["stop"] is None
    assert body["summary"]["cash"] == body["summary"]["value"]
    assert body["holdings"] == [] and body["pending"] == [] and body["fills"] == []
    assert body["usage"]["limits"]["per_order"]
    assert set(body) >= {"alerts", "questions", "portfolio", "buying", "note"}


def test_a_holding_is_listed_with_its_protection(env, web):
    assert env.buy(3).ok
    body = web.http.get("/api/paper").json()
    [h] = body["holdings"]
    assert h["symbol"] == STOCK and h["name"] == "삼성전자" and h["quantity"] == 3
    assert h["status"] == "protected" and h["take"] and h["stop"] and h["can_sell"] is False
    assert isinstance(body["pending"], list)
    assert body["summary"]["value"] != body["summary"]["cash"] or body["summary"]["bought"]


def test_an_unfilled_stop_is_reported_not_hidden(env, web):
    from tests.test_app_paper_pages import open_stop_unfilled
    open_stop_unfilled(env)
    body = web.http.get("/api/paper").json()
    assert body["holdings"][0]["status"] == "stop_unfilled"
    assert body["alerts"]


def test_stop_needs_the_csrf_token(env, web):
    assert post_stop(web, csrf=False).status_code == 403
    assert not control.stop_active()


def test_stop_engages_the_stop_and_switches_ai_buying_off(env, web):
    r = post_stop(web)
    assert r.status_code == 200 and r.json()["ok"] is True and r.json()["message"]
    assert control.stop_active()
    assert not any(account.load(n)[0].on for n in account.ACCOUNTS)
    again = web.http.get("/api/paper").json()
    assert again["stop"]["reason"]


def test_a_live_stop_leaves_the_paper_ai_accounts_running(env, web, monkeypatch):
    monkeypatch.setattr("autotrade.app.paper_web.app_mode", lambda: "live")
    account.save(account.Settings(on=True, from_day="2026-12-30"), "ai4")
    r = post_stop(web)
    assert r.status_code == 200 and control.stop_active()
    assert account.load("ai4")[0].on is True


def test_the_live_pages_never_show_the_paper_default_limits(env, web, monkeypatch):
    monkeypatch.setattr("autotrade.app.paper_web.app_mode", lambda: "live")
    body = web.http.get("/api/auto").json()
    assert body["limits"]["error"], "no live limits file: the paper defaults must not apply"
    assert web.http.get("/api/paper").json()["usage"].get("error")
