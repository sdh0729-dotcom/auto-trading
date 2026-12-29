"""Phase 2 hardening of the app's login: session revocation, CSRF tokens, escalating
lockout, the ASGI scope guard and the last-resort 500 page. Fakes and tmp paths only."""
from __future__ import annotations

import json
import re
from urllib.parse import parse_qs, urlencode

import pytest
from fastapi import Request
from fastapi.templating import Jinja2Templates
from fastapi.testclient import TestClient
from starlette.websockets import WebSocket, WebSocketDisconnect

from autotrade.app import security
from autotrade.app.web import create_app
from autotrade.data.store import data_root

PASSWORD = "correct horse 비밀번호"
NEW_PASSWORD = "battery staple 새 비밀번호"
LOCAL = "http://localhost"
SAME = {"origin": LOCAL}
FORM = {"content-type": "application/x-www-form-urlencoded", **SAME}
CSP = "default-src 'self'; style-src 'self' 'unsafe-inline'"


class Clock:
    def __init__(self, now: float = 1_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


class Cache:
    def get(self):
        return None, "확인 불가"


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def web(clock):
    security.set_password(PASSWORD)
    return create_app(Cache(), clock=clock)


def browser(web) -> TestClient:
    return TestClient(web, base_url=LOCAL, follow_redirects=False)


def login(client, password: str = PASSWORD):
    return client.post("/login", content=urlencode({"password": password}), headers=FORM)


def logged_in(web) -> TestClient:
    client = browser(web)
    assert login(client).status_code == 303
    return client


def page_csrf(client) -> str:
    """The token as the server hands it to the app, not as the test would compute it."""
    response = client.get("/api/session")
    assert response.status_code == 200
    return response.json()["csrf"]


def alive(client) -> bool:
    """Whether the client's session still opens what is behind the login."""
    response = client.get("/api/session")
    assert response.status_code in (200, 401)
    return response.status_code == 200


def post(client, path: str, fields: dict | None = None):
    return client.post(path, content=urlencode(fields or {}), headers=FORM)


def auth_file():
    return data_root() / "app" / "auth.json"


def assert_secure_headers(response):
    assert response.headers["content-security-policy"] == CSP
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"


# ------------------------------------------------------------------ generation, revocation
def test_missing_generation_counts_as_zero():
    security.set_password(PASSWORD)
    cookie = security.make_session(5000.0)
    raw = json.loads(auth_file().read_text())
    assert raw["generation"] == 0
    del raw["generation"]
    auth_file().write_text(json.dumps(raw))
    assert security.valid_session(cookie, 5000.0)


@pytest.mark.parametrize("generation", [-1, "1", 1.5, True, None, [0]])
def test_bad_generation_refuses_everything(generation):
    security.set_password(PASSWORD)
    raw = json.loads(auth_file().read_text())
    raw["generation"] = generation
    auth_file().write_text(json.dumps(raw))
    assert not security.has_password()
    assert not security.check_password(PASSWORD)


def test_revoke_sessions_ends_every_session_and_keeps_the_password():
    security.set_password(PASSWORD)
    before = json.loads(auth_file().read_text())
    first, second = security.make_session(5000.0), security.make_session(5000.0)
    security.revoke_sessions()
    after = json.loads(auth_file().read_text())
    assert after["generation"] == before["generation"] + 1
    for key in ("salt", "hash", "session_key"):
        assert after[key] == before[key]
    assert auth_file().stat().st_mode & 0o777 == 0o600
    assert [p.name for p in auth_file().parent.iterdir()] == ["auth.json"]
    assert not security.valid_session(first, 5000.0)
    assert not security.valid_session(second, 5000.0)
    assert security.check_password(PASSWORD)
    fresh = security.make_session(5000.0)
    assert security.valid_session(fresh, 5000.0)
    security.revoke_sessions()
    assert not security.valid_session(fresh, 5000.0)


def test_revoke_sessions_without_a_password_does_nothing():
    security.revoke_sessions()
    assert not auth_file().exists()
    auth_file().parent.mkdir(parents=True)
    auth_file().write_text("broken")
    security.revoke_sessions()
    assert auth_file().read_text() == "broken"


# ------------------------------------------------------------------ csrf tokens
def test_csrf_token_belongs_to_its_session():
    security.set_password(PASSWORD)
    one, two = security.make_session(5000.0), security.make_session(5000.0)
    token = security.csrf_token(one)
    assert re.fullmatch(r"[0-9a-f]{64}", token)
    assert security.csrf_token(one) == token
    assert security.check_csrf(one, token)
    assert not security.check_csrf(two, token)
    assert not security.check_csrf(one, security.csrf_token(two))
    # a new session key (new password) ends the tokens too
    security.set_password(PASSWORD)
    assert not security.check_csrf(one, token)


@pytest.mark.parametrize("cookie, token", [
    (None, None), ("", ""), ("c", None), (None, "t"), ("c", ""), ("c", "ñ한글"),
    ("ñ한글", "00"), ("c", "\udcff")])
def test_check_csrf_refuses_odd_values(cookie, token):
    security.set_password(PASSWORD)
    assert not security.check_csrf(cookie, token)


def test_csrf_token_is_not_a_session_signature():
    """The token is in every page; it must not turn into a cookie that logs in."""
    security.set_password(PASSWORD)
    cookie = security.make_session(5000.0)
    token = security.csrf_token(cookie)
    assert not security.valid_session(f"{cookie}.{token}", 5000.0)
    payload = cookie.rpartition(".")[0]
    assert not security.check_csrf(payload, cookie.rpartition(".")[2])


def test_check_csrf_without_a_password_file():
    security.set_password(PASSWORD)
    cookie = security.make_session(5000.0)
    token = security.csrf_token(cookie)
    auth_file().unlink()
    assert not security.check_csrf(cookie, token)


# ------------------------------------------------------------------ escalating lockout
def lock_out(limiter):
    for _ in range(5):
        assert limiter.attempt(lambda: False) == "wrong"


def test_lockouts_escalate_300_900_3600(clock):
    limiter = security.LoginLimiter(clock)
    for duration in (300, 900, 3600, 3600):
        lock_out(limiter)
        assert limiter.locked_for() == duration
        clock.now += duration - 1
        assert limiter.attempt(lambda: True) == "locked"
        assert limiter.locked_for() == 1
        clock.now += 1
        assert limiter.locked_for() == 0
    # a success resets the escalation
    assert limiter.attempt(lambda: True) == "ok"
    lock_out(limiter)
    assert limiter.locked_for() == 300


def test_wrong_after_a_lock_still_needs_five_failures(clock):
    limiter = security.LoginLimiter(clock)
    lock_out(limiter)
    clock.now += 300
    for _ in range(4):
        assert limiter.attempt(lambda: False) == "wrong"
    assert limiter.locked_for() == 0
    assert limiter.attempt(lambda: False) == "wrong"
    assert limiter.locked_for() == 900


def test_a_new_password_clears_counters_and_locks(clock):
    security.set_password(PASSWORD)
    limiter = security.LoginLimiter(clock)
    lock_out(limiter)
    clock.now += 300
    lock_out(limiter)
    assert limiter.attempt(lambda: True) == "locked"
    security.set_password(PASSWORD)              # same text, new salt
    assert limiter.locked_for() == 0
    assert limiter.attempt(lambda: True) == "ok"
    for _ in range(4):
        limiter.attempt(lambda: False)
    security.set_password(PASSWORD)
    for _ in range(4):                           # the count started again
        assert limiter.attempt(lambda: False) == "wrong"
    assert limiter.locked_for() == 0
    assert limiter.attempt(lambda: False) == "wrong"
    assert limiter.locked_for() == 300           # escalation started again


def test_revoking_sessions_does_not_clear_a_lock(clock):
    security.set_password(PASSWORD)
    limiter = security.LoginLimiter(clock)
    lock_out(limiter)
    security.revoke_sessions()
    assert limiter.attempt(lambda: True) == "locked"


def test_cli_set_password_lifts_the_lock_of_the_running_server(web, monkeypatch):
    from typer.testing import CliRunner

    from autotrade.cli import app as lab

    client = browser(web)
    for _ in range(5):
        login(client, "wrong password")
    assert login(client).status_code == 429
    typed = f"{NEW_PASSWORD}\n{NEW_PASSWORD}\n"
    result = CliRunner().invoke(lab, ["app", "set-password"], input=typed)
    assert result.exit_code == 0, result.output
    assert "잠금" in result.output and NEW_PASSWORD not in result.output
    assert login(client, NEW_PASSWORD).status_code == 303


def test_set_password_during_a_lockout_lets_the_running_server_log_in(web, clock):
    client = browser(web)
    for _ in range(5):
        assert login(client, "wrong password").status_code == 401
    assert login(client).status_code == 429
    security.set_password(NEW_PASSWORD)          # what `lab app set-password` does
    response = login(client, NEW_PASSWORD)
    assert response.status_code == 303
    assert alive(client)


def test_locked_page_names_the_remaining_minutes(web, clock):
    client = browser(web)
    for _ in range(5):
        login(client, "wrong password")
    response = login(client)
    assert response.status_code == 429
    assert "잠겼습니다" in response.text and "5분" in response.text
    assert "set-password" in response.text
    clock.now += 300
    for _ in range(5):
        login(client, "wrong password")
    assert "15분" in login(client).text
    clock.now += 900 - 61
    assert "2분" in login(client).text           # 61 s left: rounded up


# ------------------------------------------------------------------ logout
def test_logout_ends_a_copied_cookie_on_another_device(web):
    phone = logged_in(web)
    laptop = browser(web)
    laptop.cookies.set("session", phone.cookies["session"])
    assert alive(laptop)
    other = logged_in(web)                        # a second login of its own
    response = post(phone, "/logout", {"csrf": page_csrf(phone)})
    assert response.status_code == 303 and response.headers["location"] == "/login"
    assert "max-age=0" in response.headers["set-cookie"].lower()
    for client in (laptop, other):
        assert not alive(client)
        assert client.get("/app").headers["location"] == "/login"
    assert alive(logged_in(web))


def test_the_session_hands_out_its_own_token(web):
    client = logged_in(web)
    token = page_csrf(client)
    assert security.check_csrf(client.cookies["session"], token)
    assert page_csrf(client) == token             # the same for the whole session
    assert page_csrf(logged_in(web)) != token     # another session, another token


def test_login_page_has_no_token(web):
    assert "csrf" not in browser(web).get("/login").text
    response = browser(web).get("/api/session")   # nor the session address without login
    assert response.status_code == 401 and "csrf" not in response.text


@pytest.mark.parametrize("fields", [
    {}, {"csrf": ""}, {"csrf": "0" * 64}, {"csrf": "zz"}, {"other": "1"}])
def test_logout_without_a_valid_token_is_refused(web, fields):
    client = logged_in(web)
    response = post(client, "/logout", fields)
    assert response.status_code == 403
    assert "set-cookie" not in response.headers
    assert_secure_headers(response)
    assert alive(client)


def test_token_of_another_session_is_refused(web):
    mine, theirs = logged_in(web), logged_in(web)
    response = post(mine, "/logout", {"csrf": page_csrf(theirs)})
    assert response.status_code == 403
    assert alive(theirs) and alive(mine)


def test_token_in_the_query_string_does_not_count(web):
    client = logged_in(web)
    token = page_csrf(client)
    for path in ("/logout", "/api/paper/stop", "/api/orders/confirm"):
        response = client.post(f"{path}?csrf={token}", content=b"", headers=FORM)
        assert response.status_code == 403
    assert alive(client)


@pytest.mark.parametrize("path", ["/logout", "/api/paper/stop", "/api/orders/confirm",
                                  "/api/watchlist"])
def test_oversized_form_is_refused(web, path):
    client = logged_in(web)
    token = page_csrf(client)
    body = urlencode({"pad": "a" * 100_000, "csrf": token})
    response = client.post(path, content=body, headers=FORM)
    assert response.status_code == 413
    assert "set-cookie" not in response.headers
    assert_secure_headers(response)
    assert alive(client)


def test_a_form_just_under_the_limit_passes_the_guard(web):
    from autotrade.app.web import MAX_FORM_BODY

    client = logged_in(web)
    token = page_csrf(client)
    head = urlencode({"csrf": token, "pad": ""})
    body = head + "a" * (MAX_FORM_BODY - len(head))
    assert len(body) == MAX_FORM_BODY
    response = client.post("/logout", content=body, headers=FORM)
    assert response.status_code == 303
    response = logged_in(web).post("/logout", content=body + "a", headers=FORM)
    assert response.status_code == 413


def test_every_unsafe_method_needs_the_token(web):
    client = logged_in(web)
    for method in ("put", "patch", "delete"):
        for path in ("/", "/api/session", "/api/watchlist"):
            response = client.request(method.upper(), path, content=b"", headers=FORM)
            assert response.status_code == 403


def test_a_checked_form_still_reaches_the_route(web):
    """Later order forms read their own fields after the guard has read the token."""
    seen = []

    async def order(request: Request):
        # like the login: parse_qs of the body (python-multipart is not installed)
        form = parse_qs((await request.body()).decode())
        seen.append({k: v[0] for k, v in form.items()})
        return {"ok": True}
    web.add_api_route("/try-order", order, methods=["POST"])
    client = logged_in(web)
    token = page_csrf(client)
    assert post(client, "/try-order", {"symbol": "005930", "qty": "1"}).status_code == 403
    assert seen == []
    response = post(client, "/try-order", {"symbol": "005930", "qty": "1", "csrf": token})
    assert response.status_code == 200
    assert seen == [{"symbol": "005930", "qty": "1", "csrf": token}]


def test_login_needs_no_token(web):
    assert login(browser(web)).status_code == 303
    client = logged_in(web)
    for method in ("PUT", "DELETE"):                # only the login POST goes without
        assert client.request(method, "/login", content=b"", headers=FORM).status_code == 403


# ------------------------------------------------------------------ scopes
def test_websocket_scope_is_refused(web):
    async def socket(ws: WebSocket):
        await ws.accept()
        await ws.send_text("account data")
        await ws.close()
    web.add_api_websocket_route("/ws", socket)
    with pytest.raises(WebSocketDisconnect) as refused:
        with browser(web).websocket_connect("/ws") as ws:
            ws.receive_text()
    assert refused.value.code == 1008


def test_unknown_scope_type_is_refused(web):
    import asyncio

    sent = []

    async def receive():
        return {"type": "other"}

    async def send(message):
        sent.append(message)

    with pytest.raises(RuntimeError):
        asyncio.run(web({"type": "other"}, receive, send))
    assert sent == []


def test_lifespan_still_works(web):
    with browser(web) as client:
        assert client.get("/login").status_code == 200


# ------------------------------------------------------------------ 500 fallback
def test_template_failure_in_the_500_path_gives_a_plain_500(web, monkeypatch, caplog):
    def boom():
        raise RuntimeError("secret account 123-45-678901")
    web.add_api_route("/boom", boom)
    client = logged_in(web)

    def broken(self, *a, **k):
        raise ValueError("template secret 123-45-678901")
    monkeypatch.setattr(Jinja2Templates, "TemplateResponse", broken)
    # the error page itself, the 404 notice and the login page are the templates left
    for path in ("/boom", "/nowhere", "/login"):
        response = client.get(path)
        assert response.status_code == 500
        assert response.headers["content-type"].startswith("text/plain")
        assert "오류" in response.text
        for leak in ("123-45", "Traceback", "RuntimeError", "ValueError", "template"):
            assert leak not in response.text
        assert_secure_headers(response)
    assert "123-45" not in caplog.text


# ------------------------------------------------------------------ review fixes (round 1)
class Stamps:
    """A password stamp that a test can make fail (None) or change."""

    def __init__(self, value):
        self.value = value

    def __call__(self):
        return self.value


def test_an_unreadable_password_file_does_not_clear_the_lock(clock):
    stamps = Stamps(b"salt-1")
    limiter = security.LoginLimiter(clock, stamp=stamps)
    lock_out(limiter)
    clock.now += 300
    lock_out(limiter)                            # second lockout: 900 s
    for _ in range(3):
        stamps.value = None                      # e.g. no file descriptor left
        assert limiter.attempt(lambda: True) == "locked"
        stamps.value = b"salt-1"
        assert limiter.attempt(lambda: True) == "locked"
    assert limiter.locked_for() == 900
    clock.now += 900
    for _ in range(4):
        limiter.attempt(lambda: False)
    stamps.value = None
    assert limiter.attempt(lambda: False) == "wrong"   # failures kept: the 5th locks
    stamps.value = b"salt-1"
    assert limiter.locked_for() == 3600              # escalation kept too
    stamps.value = b"salt-2"                         # a real new password still clears
    assert limiter.locked_for() == 0


def test_a_failed_first_read_does_not_clear_the_lock_later(clock):
    stamps = Stamps(None)
    limiter = security.LoginLimiter(clock, stamp=stamps)
    lock_out(limiter)
    stamps.value = b"salt-1"
    assert limiter.attempt(lambda: True) == "locked"


def test_a_broken_auth_file_for_a_moment_keeps_the_lock(web, clock):
    client = browser(web)
    for _ in range(5):
        login(client, "wrong password")
    good = auth_file().read_bytes()
    auth_file().write_bytes(b"broken")
    assert login(client).status_code == 429
    auth_file().write_bytes(good)
    assert login(client).status_code == 429


def test_session_is_refused_when_the_password_changed_after_the_check():
    security.set_password(PASSWORD)
    verified = security.verify_password(PASSWORD)
    assert verified is not None
    assert security.verify_password("wrong password") is None
    assert security.valid_session(security.make_session(5000.0, verified), 5000.0)
    security.set_password(NEW_PASSWORD)
    with pytest.raises(security.PasswordChanged):
        security.make_session(5000.0, verified)


def test_login_racing_set_password_gets_no_cookie(web, monkeypatch):
    real = security.verify_password

    def then_changed(password):
        verified = real(password)
        security.set_password(NEW_PASSWORD)      # `lab app set-password` right after the check
        return verified
    monkeypatch.setattr(security, "verify_password", then_changed)
    client = browser(web)
    response = login(client)
    assert response.status_code == 401
    assert "set-cookie" not in response.headers
    assert "새 비밀번호" in response.text
    assert not alive(client)


@pytest.mark.parametrize("content_type", [
    None, "application/json", "multipart/form-data; boundary=x", "text/plain",
    "application/x-www-form-urlencoded-evil"])
def test_guarded_posts_need_a_urlencoded_form(web, content_type):
    client = logged_in(web)
    token = page_csrf(client)
    headers = dict(SAME) if content_type is None else {**SAME, "content-type": content_type}
    for path in ("/logout", "/api/paper/stop", "/api/orders/confirm", "/api/auto"):
        response = client.post(path, content=urlencode({"csrf": token}), headers=headers)
        assert response.status_code == 415, path
        assert "set-cookie" not in response.headers
        assert_secure_headers(response)
    assert alive(client)


@pytest.mark.parametrize("content_type", [
    "application/x-www-form-urlencoded; charset=UTF-8", "Application/X-WWW-Form-Urlencoded"])
def test_urlencoded_form_with_parameters_is_accepted(web, content_type):
    client = logged_in(web)
    response = client.post("/logout", content=urlencode({"csrf": page_csrf(client)}),
                           headers={**SAME, "content-type": content_type})
    assert response.status_code == 303


def test_healthz_answers_without_a_login_and_says_nothing_else(web):
    r = browser(web).get("/healthz")
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert browser(web).get("/healthz", headers={"host": "evil.example"}).status_code == 400
