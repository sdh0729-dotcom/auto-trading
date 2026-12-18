"""The React app (frontend/): served under /app, session check at /api/session, 401 (not a
redirect) for /api without a login. Fakes and tmp paths only."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from autotrade.app import security
from autotrade.app.web import create_app

from tests.test_app_hardening import (Cache, Clock, LOCAL, PASSWORD, assert_secure_headers,
                                      browser, logged_in, page_csrf)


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
    assert r.json()["csrf"] == page_csrf(client)        # the very token the old pages render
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
