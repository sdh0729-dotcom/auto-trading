"""POST /api/stocks/{symbol}/summary: the Gemini button of the stock screen, as JSON.
A fake `ask` replaces Gemini; no real call, no real key."""
from __future__ import annotations

import json
from urllib.parse import urlencode

from autotrade.app import filing_ai
from autotrade.data.store import data_root
from tests.test_app_filing_ai import (Ask, FORM, SYMBOL, app, fresh, seed, write_read)  # noqa: F401


def press(web, symbol=SYMBOL, token=None):
    token = token or web.get("/api/session").json()["csrf"]
    return web.post(f"/api/stocks/{symbol}/summary", content=urlencode({"csrf": token}),
                    headers=FORM)


def test_detail_tells_whether_the_button_can_be_pressed(monkeypatch):
    seed("자기주식 취득")
    off = app().get(f"/api/stocks/{SYMBOL}").json()
    assert off["ai"]["can_ask"] is False and "GEMINI_API_KEY" in off["ai"]["why"]
    monkeypatch.setattr(filing_ai, "status", lambda today, ask=None: (True, ""))
    on = app(Ask()).get(f"/api/stocks/{SYMBOL}").json()
    assert on["ai"]["can_ask"] is True and on["ai"]["missing"] == 1


def test_press_asks_only_for_filings_without_a_read_and_keeps_the_answer():
    seed("자기주식 취득", "대표이사 변경")
    write_read("20261210000000", 1)
    ask = Ask("[악재] 대표이사가 바뀝니다")
    web = app(ask)
    r = press(web)
    assert r.status_code == 200 and r.json()["result"] == "ok" and r.json()["done"] == 1
    assert len(ask.prompts) == 1 and "대표이사 변경" in ask.prompts[0]
    texts = [s["summary"] for s in web.get(f"/api/stocks/{SYMBOL}").json()["summaries"]]
    assert any("대표이사가 바뀝니다" in str(t) for t in texts)
    press(web)
    assert len(ask.prompts) == 1                      # the same filing is never asked twice
    stored = json.loads((data_root() / "app" / "filing-summaries.json").read_text("utf-8"))
    assert list(stored["summaries"]) == ["20261210000001"]


def test_a_failure_shows_only_that_it_failed():
    seed("자기주식 취득")
    r = press(app(Ask(RuntimeError("secret detail sk-xyz"))))
    assert r.json()["result"] == "fail" and "secret" not in r.text and "sk-xyz" not in r.text


def test_press_needs_the_csrf_token_and_a_login():
    seed("자기주식 취득")
    ask = Ask()
    web = app(ask)
    assert press(web, token="wrong").status_code == 403 and ask.prompts == []
    web.cookies.clear()
    assert web.post(f"/api/stocks/{SYMBOL}/summary", content="csrf=x",
                    headers=FORM).status_code == 401


def test_press_for_an_unknown_stock_is_not_found():
    seed("자기주식 취득")
    assert press(app(Ask()), "999999").status_code == 404
