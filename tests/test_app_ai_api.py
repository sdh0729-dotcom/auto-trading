# ruff: noqa: F811  (imported pytest fixtures)
"""/api/ai (account details, records, plans) and POST /api/ai/switch for the React app.
The switch keeps the old rules: form body with the session's csrf, same origin, engine up."""
from __future__ import annotations

import json
from urllib.parse import urlencode

from tests.test_app_ai import (BEFORE, all_off, env, meta, score_file, switched_on, web)  # noqa: F401
from tests.test_app_paper_pages import FORM


def post(web, fields, csrf=True):
    body = {**fields, **({"csrf": web.csrf} if csrf else {})}
    return web.http.post("/api/ai/switch", content=urlencode(body), headers=FORM)


def test_ai_api_needs_a_login(env, web):
    web.http.cookies.clear()
    r = web.http.get("/api/ai")
    assert r.status_code == 401 and r.json() == {"ok": False}


def test_ai_api_lists_accounts_with_settings_records_and_the_stored_files(env, web, meta):
    score_file()
    switched_on(env, web, "ai1")
    web.app.state.ai["ai1"].step()
    r = web.http.get("/api/ai")
    assert r.status_code == 200
    body = r.json()
    json.dumps(body)
    assert [a["name"] for a in body["accounts"]] == ["ai1", "ai2", "ai3", "ai4", "ai5", "ai6", "d1", "d2", "d3", "d4", "d5"]
    ai1 = body["accounts"][0]
    assert ai1["on"] is True and ai1["ready"] is True and ai1["from_day"]
    assert ai1["records"] and {"at", "name", "text"} <= set(ai1["records"][0])
    assert body["stop"] is None and body["ranking"]["top"][0]["symbol"]
    assert body["judge_after"] == 60 and body["pick"] is None and body["plan"] is None


def test_switch_on_and_off_over_json(env, web):
    env.at(18, 0, day=BEFORE)
    r = post(web, {"account": "ai5", "action": "on"})
    assert r.status_code == 200 and r.json()["ok"] is True
    assert web.http.get("/api/ai").json()["accounts"][4]["on"] is True
    r = post(web, {"account": "ai5", "action": "off"})
    assert r.status_code == 200 and all_off()


def test_switch_refuses_without_the_csrf_token_and_for_bad_input(env, web):
    assert post(web, {"account": "ai1", "action": "on"}, csrf=False).status_code == 403
    r = post(web, {"account": "ai9", "action": "on"})
    assert r.status_code == 400 and r.json()["ok"] is False and r.json()["error"]
    r = post(web, {"account": "ai1", "action": "explode"})
    assert r.status_code == 400
    assert all_off()


def test_switch_on_is_refused_while_the_emergency_stop_holds(env, web):
    web.post("/api/paper/stop")
    r = post(web, {"account": "ai1", "action": "on"})
    assert r.status_code == 409 and r.json()["ok"] is False
    assert all_off()
