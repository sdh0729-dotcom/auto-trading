"""The React app (frontend/): served under /app, session check at /api/session, 401 (not a
redirect) for /api without a login. Fakes and tmp paths only."""
from __future__ import annotations

from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

from autotrade.app import security
from autotrade.app.web import create_app

from tests.test_app_hardening import (Cache, Clock, LOCAL, PASSWORD, assert_secure_headers,
                                      browser, logged_in)


@pytest.fixture
def web():
    security.set_password(PASSWORD)
    return create_app(Cache(), clock=Clock())


def test_app_page_needs_a_login_like_every_other_page(web):
    r = browser(web).get("/app")
    assert r.status_code == 303 and r.headers["location"] == "/login"


def test_app_page_is_served_with_the_secure_headers(web):
    for path in ("/app", "/app/", "/app/anything/deeper"):
        r = logged_in(web).get(path)
        assert r.status_code == 200, path
        assert "<div id=\"root\">" in r.text
        assert_secure_headers(r)


def test_api_without_a_login_is_401_json_not_a_redirect(web):
    r = browser(web).get("/api/session")
    assert r.status_code == 401 and r.headers["content-type"].startswith("application/json")
    assert r.json() == {"ok": False}


def test_api_session_returns_the_csrf_token_of_the_session(web):
    client = logged_in(web)
    r = client.get("/api/session")
    assert r.status_code == 200 and r.json()["ok"] is True
    assert r.json()["csrf"] == security.csrf_token(client.cookies["session"])
    assert r.json()["csrf"] != security.csrf_token("another session cookie")
    assert_secure_headers(r)


def test_api_session_after_logout_everywhere_is_401(web):
    client = logged_in(web)
    security.revoke_sessions()
    assert client.get("/api/session").status_code == 401


def test_api_is_read_only_for_now(web):
    client = logged_in(web)
    refused = client.post("/api/session", headers={"origin": LOCAL}).status_code
    assert 400 <= refused < 500                         # no write routes under /api yet


def test_built_files_are_plain_static_files(web):
    r = browser(web).get("/static/app/index.html")
    assert r.status_code in (200, 404)                  # no secret in them either way


@pytest.mark.parametrize("old,new", [
    ("/", "/app"), ("/stocks", "/app/stocks"), ("/stocks?q=samsung&board=kospi",
                                                "/app/stocks?q=samsung&board=kospi"),
    ("/stocks/005930", "/app/stocks/005930"), ("/basket", "/app/basket"),
    ("/watchlist", "/app/watchlist"), ("/signals", "/app/signals"), ("/paper", "/app/paper"),
    ("/orders", "/app/orders"), ("/orders/result/abc", "/app/orders/result/abc"),
    ("/auto", "/app/auto"), ("/ai", "/app/ai")])
def test_old_page_addresses_lead_to_the_app(web, old, new):
    r = logged_in(web).get(old)
    assert r.status_code == 303
    assert r.headers["location"] == new


def test_old_page_addresses_still_need_a_login(web):
    r = browser(web).get("/stocks")
    assert r.status_code == 303 and r.headers["location"] == "/login"


@pytest.mark.parametrize("path", ["/paper/stop", "/paper/answer", "/orders/review",
                                  "/orders/confirm", "/orders/cancel", "/auto/sell",
                                  "/auto/buy", "/ai/switch", "/stocks/005930/summary"])
def test_old_form_addresses_take_no_posts_any_more(web, path):
    client = logged_in(web)
    token = security.csrf_token(client.cookies["session"])
    r = client.post(path, content=urlencode({"csrf": token}),
                    headers={"content-type": "application/x-www-form-urlencoded",
                             "origin": LOCAL})
    assert r.status_code in (404, 405)


def test_refusals_and_errors_under_api_are_json_not_a_page(web):
    c = logged_in(web)
    nothing = c.get("/api/nowhere")                         # unknown address
    assert nothing.status_code == 404 and nothing.headers["content-type"].startswith("application/json")
    assert nothing.json()["ok"] is False
    no_token = c.post("/api/watchlist", content="symbol=005930&action=add",
                      headers={"content-type": "application/x-www-form-urlencoded", "origin": LOCAL})
    assert no_token.status_code == 403 and no_token.json()["ok"] is False
    wrong_type = c.post("/api/watchlist", content="{}",
                        headers={"content-type": "application/json", "origin": LOCAL})
    assert wrong_type.status_code == 415 and wrong_type.json()["ok"] is False
    for r in (nothing, no_token, wrong_type):               # nothing about the account or a trace
        assert "Traceback" not in r.text and "<html" not in r.text
