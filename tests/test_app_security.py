"""Web server, login and security of the app. Everything here uses fakes and tmp paths;
no server is started and nothing reaches the network."""
from __future__ import annotations

import json
import threading
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from autotrade import pipeline
from autotrade.app import security
from autotrade.app.web import create_app
from autotrade.cli import app as lab
from autotrade.data.store import data_root

PASSWORD = "correct horse 비밀번호"
LOCAL = "http://localhost"
SAME = {"origin": LOCAL}
FORM = {"content-type": "application/x-www-form-urlencoded", **SAME}
CSP = "default-src 'self'; style-src 'self' 'unsafe-inline'"
# every route that changes anything; each is a form POST behind the login, origin and csrf
STATE_CHANGING = {
    "/login", "/logout",
    "/api/ai/switch", "/api/watchlist", "/api/basket", "/api/stocks/{symbol}/summary",
    "/api/paper/stop", "/api/paper/answer",
    "/api/orders/review", "/api/orders/confirm", "/api/orders/cancel",
    "/api/auto", "/api/auto/sell", "/api/auto/buy"}
API_POSTS = sorted(p.replace("{symbol}", "005930") for p in STATE_CHANGING
                   if p.startswith("/api/"))
# the old forms' addresses: their POSTs are gone and must not reach any handler
OLD_POSTS = ["/orders/review", "/orders/confirm", "/orders/cancel", "/paper/stop",
             "/paper/answer", "/auto", "/auto/sell", "/auto/buy", "/basket", "/watchlist",
             "/ai/switch", "/stocks/005930/summary"]


class Clock:
    def __init__(self, now: float = 1_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


class SecretCache:
    """Stands for the account cache: counts reads and holds data that must not leak."""

    def __init__(self):
        self.calls = 0

    def get(self):
        self.calls += 1
        return None, "계좌비밀 123-45-678901"


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def cache():
    return SecretCache()


@pytest.fixture
def web(clock, cache):
    security.set_password(PASSWORD)

    def no_gemini(*a, **k):
        raise AssertionError("a security test reached Gemini")
    return create_app(cache, clock=clock, gemini_ask=no_gemini)


def browser(web, base_url: str = LOCAL) -> TestClient:
    return TestClient(web, base_url=base_url, follow_redirects=False)


def login(client, password: str = PASSWORD, headers: dict | None = None):
    return client.post("/login", content=urlencode({"password": password}),
                       headers={"content-type": "application/x-www-form-urlencoded",
                                **(SAME if headers is None else headers)})


@pytest.fixture
def user(web):
    client = browser(web)
    assert login(client).status_code == 303
    return client


def alive(client) -> bool:
    """Whether the client's session still opens what is behind the login."""
    response = client.get("/api/session")
    assert response.status_code in (200, 401)
    return response.status_code == 200


def assert_secure_headers(response):
    assert response.headers["content-security-policy"] == CSP
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"


# ------------------------------------------------------------------ password and session
def auth_file():
    return data_root() / "app" / "auth.json"


def test_auth_file_is_private_and_has_no_password():
    security.set_password(PASSWORD)
    raw = auth_file().read_bytes()
    assert auth_file().stat().st_mode & 0o777 == 0o600
    assert PASSWORD.encode() not in raw
    assert "비밀번호".encode() not in raw
    assert PASSWORD.encode().hex().encode() not in raw
    assert "correct horse" not in str(json.loads(raw))
    assert [p.name for p in auth_file().parent.iterdir()] == ["auth.json"]


def test_rewriting_the_auth_file_restores_mode_0600():
    security.set_password(PASSWORD)
    auth_file().chmod(0o644)
    security.set_password(PASSWORD)
    assert auth_file().stat().st_mode & 0o777 == 0o600


def test_salt_and_session_key_are_random():
    security.set_password(PASSWORD)
    first = json.loads(auth_file().read_text())
    security.set_password(PASSWORD)
    second = json.loads(auth_file().read_text())
    for key in ("salt", "hash", "session_key"):
        assert first[key] != second[key]


def test_password_shorter_than_8_is_refused():
    with pytest.raises(ValueError, match="8자"):
        security.set_password("1234567")
    assert not auth_file().exists()
    security.set_password("12345678")
    assert security.check_password("12345678")


def test_check_password():
    assert not security.has_password()
    assert not security.check_password(PASSWORD)
    security.set_password(PASSWORD)
    assert security.has_password()
    assert security.check_password(PASSWORD)
    assert not security.check_password(PASSWORD + " ")
    assert not security.check_password("")


def test_password_matches_in_either_unicode_form():
    import unicodedata
    security.set_password(unicodedata.normalize("NFC", "비밀번호입니다요"))
    assert security.check_password(unicodedata.normalize("NFD", "비밀번호입니다요"))


@pytest.mark.parametrize("content", [
    b"", b"not json", b"[]", b"{}", b'{"salt": 1, "hash": 2, "session_key": 3}',
    b'{"salt": "zz", "hash": "00", "session_key": "00"}',
    b'{"salt": "", "hash": "", "session_key": ""}', b"\xff\xfe"])
def test_broken_auth_file_refuses_everything(content):
    security.set_password(PASSWORD)
    cookie = security.make_session(100.0)
    auth_file().write_bytes(content)
    assert not security.has_password()
    assert not security.check_password(PASSWORD)
    assert not security.valid_session(cookie, 100.0)


def test_session_lasts_12_hours():
    security.set_password(PASSWORD)
    cookie = security.make_session(5000.0)
    assert security.valid_session(cookie, 5000.0)
    assert security.valid_session(cookie, 5000.0 + 12 * 3600 - 1)
    assert not security.valid_session(cookie, 5000.0 + 12 * 3600)
    assert not security.valid_session(cookie, 5000.0 - 3600)     # issued in the future


@pytest.mark.parametrize("change", [
    lambda c: c[:-1] + ("0" if c[-1] != "0" else "1"),
    lambda c: str(int(c.split(".")[0]) + 3600) + c[c.index("."):],
    lambda c: c.rsplit(".", 1)[0],
    lambda c: c + ".x",
    lambda c: c.upper(),
    lambda c: "",
    lambda c: "...",
    lambda c: "abc",
    lambda c: "9999999999.aa.ñ한글",
    lambda c: "9999999999.\udcff.00",
    lambda c: None])
def test_tampered_session_is_rejected(change):
    security.set_password(PASSWORD)
    assert not security.valid_session(change(security.make_session(5000.0)), 5000.0)


def test_new_password_ends_old_sessions():
    security.set_password(PASSWORD)
    cookie = security.make_session(5000.0)
    security.set_password(PASSWORD)
    assert not security.valid_session(cookie, 5000.0)


# ------------------------------------------------------------------ login limiter
def test_limiter_locks_after_five_failures_for_300_seconds(clock):
    limiter = security.LoginLimiter(clock)
    for _ in range(5):
        assert limiter.attempt(lambda: False) == "wrong"
    checked = []
    assert limiter.attempt(lambda: checked.append(1) or True) == "locked"
    clock.now += 299
    assert limiter.attempt(lambda: checked.append(1) or True) == "locked"
    assert checked == []                       # a locked attempt does not test the password
    clock.now += 1
    assert limiter.attempt(lambda: True) == "ok"
    # the count starts again after the lock
    for _ in range(4):
        assert limiter.attempt(lambda: False) == "wrong"
    assert limiter.attempt(lambda: True) == "ok"


def test_success_resets_the_failure_count(clock):
    limiter = security.LoginLimiter(clock)
    for _ in range(3):
        for _ in range(4):
            limiter.attempt(lambda: False)
        assert limiter.attempt(lambda: True) == "ok"


def test_parallel_attempts_cannot_exceed_five_checks(clock):
    limiter = security.LoginLimiter(clock)
    checks, barrier = [], threading.Barrier(20)

    def wrong():
        checks.append(1)
        threading.Event().wait(0.001)
        return False

    def guess():
        barrier.wait()
        limiter.attempt(wrong)

    threads = [threading.Thread(target=guess) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(checks) == 5


# ------------------------------------------------------------------ Host header
@pytest.mark.parametrize("host", [
    "evil.com", "testserver", "localhost.evil.com", "127.0.0.1.evil.com",
    "x.ts.net.evil.com", "evilts.net", "ts.net", ".ts.net", "x..ts.net",
    "evil.com/.ts.net", "evil.com#.ts.net", "evil.com:80@x.ts.net", "[::1]", "0.0.0.0",
    "192.168.0.10:8765", "localhost:abc", "localhost:", "localhost, evil.com", ""])
def test_foreign_host_is_refused_with_an_empty_body(user, cache, host):
    for path in ("/", "/login", "/static/app.css", "/app", "/api/session", "/api/home"):
        response = user.get(path, headers={"host": host})
        assert response.status_code == 400
        assert response.content == b""
        assert_secure_headers(response)
    response = user.post("/api/paper/stop", content=urlencode({"csrf": csrf_of(user)}),
                         headers={**FORM, "host": host})
    assert response.status_code == 400 and response.content == b""
    assert cache.calls == 0


@pytest.mark.parametrize("host", [
    "localhost", "localhost:8765", "127.0.0.1", "127.0.0.1:9999", "x.tail1234.ts.net",
    "X.Tail1234.TS.net", "x.tail1234.ts.net:443", "my-mac.tail1234.ts.net:8443"])
def test_allowed_hosts(web, host):
    assert browser(web).get("/login", headers={"host": host}).status_code == 200


def test_two_host_headers_are_refused(web):
    response = browser(web).get(
        "/login", headers=[("host", "localhost"), ("host", "evil.com")])
    assert response.status_code == 400


# ------------------------------------------------------------------ session required
@pytest.mark.parametrize("path", [
    "/", "/stocks", "/orders", "/auto", "/docs", "/redoc", "/openapi.json", "/nowhere",
    "/login/", "/static", "/loginx"])
def test_without_a_cookie_everything_goes_to_login(web, cache, path):
    response = browser(web).get(path)
    assert response.status_code == 303
    assert response.headers["location"] == "/login"
    assert response.content == b""
    assert cache.calls == 0
    assert_secure_headers(response)


@pytest.mark.parametrize("path", [
    "/api/session", "/api/home", "/api/dashboard", "/api/ai", "/api/stocks",
    "/api/stocks/005930", "/api/watchlist", "/api/basket", "/api/signals", "/api/paper",
    "/api/orders", "/api/orders/result/abc", "/api/auto", "/api/nowhere"])
def test_without_a_cookie_the_api_answers_401_and_reads_nothing(web, cache, path):
    response = browser(web).get(path)
    assert response.status_code == 401
    assert response.json() == {"ok": False}               # no csrf token, no data
    assert "set-cookie" not in response.headers
    assert cache.calls == 0
    assert_secure_headers(response)


@pytest.mark.parametrize("path", API_POSTS)
def test_without_a_cookie_no_api_post_runs(web, cache, path):
    response = browser(web).post(path, content=urlencode({"csrf": "0" * 64}), headers=FORM)
    assert response.status_code == 401
    assert response.json() == {"ok": False}
    assert cache.calls == 0


@pytest.mark.parametrize("path,target", [
    ("/", "/app"), ("/stocks", "/app/stocks"), ("/stocks?q=x", "/app/stocks?q=x"),
    ("/stocks/005930", "/app/stocks/005930"), ("/orders", "/app/orders"),
    ("/orders/result/abc", "/app/orders/result/abc"), ("/auto", "/app/auto"),
    ("/paper", "/app/paper"), ("/ai", "/app/ai")])
def test_old_page_addresses_lead_to_the_app_only_after_login(web, user, cache, path, target):
    # without a session the old address goes to the login, not to the app
    response = browser(web).get(path)
    assert response.status_code == 303 and response.headers["location"] == "/login"
    response = user.get(path)
    assert response.status_code == 303 and response.headers["location"] == target
    assert response.content == b""
    assert cache.calls == 0                               # a redirect reads no account
    assert_secure_headers(response)


@pytest.mark.parametrize("path", OLD_POSTS)
def test_old_form_addresses_take_no_post(user, path):
    # even with a valid token and origin: the old forms' handlers are gone
    response = user.post(path, content=urlencode({"csrf": csrf_of(user)}), headers=FORM)
    assert response.status_code in (404, 405)
    assert "set-cookie" not in response.headers
    assert alive(user)


def test_static_css_needs_no_login(web):
    response = browser(web).get("/static/app.css")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/css")
    assert_secure_headers(response)


@pytest.mark.parametrize("path", [
    "/static/../templates/base.html", "/static/%2e%2e/templates/base.html",
    "/static/..%2Fweb.py", "/static/nope.css"])
def test_static_serves_only_the_static_folder(web, path):
    response = browser(web).get(path)
    assert response.status_code != 200
    assert "{%" not in response.text and "create_app" not in response.text


def test_login_page(web):
    response = browser(web).get("/login")
    assert response.status_code == 200
    assert 'type="password"' in response.text and 'name="password"' in response.text
    assert 'name="viewport"' in response.text
    assert "<script" not in response.text
    assert "로그아웃" not in response.text
    assert_secure_headers(response)


# ------------------------------------------------------------------ login and logout
def cookie_header(response) -> list[str]:
    return [part.strip().lower() for part in response.headers["set-cookie"].split(";")]


def test_correct_login_sets_cookie_flags(web):
    response = login(browser(web))
    assert response.status_code == 303
    assert response.headers["location"] == "/"
    parts = cookie_header(response)
    assert parts[0].startswith("session=")
    for flag in ("httponly", "samesite=strict", "max-age=43200", "path=/"):
        assert flag in parts
    assert "secure" not in parts                      # plain http on this Mac
    assert not any(p.startswith("domain=") for p in parts)
    assert_secure_headers(response)


def test_cookie_is_secure_behind_https_proxy(web):
    host = "mac.tail1234.ts.net"
    response = login(browser(web, f"http://{host}"),
                     headers={"origin": f"https://{host}", "x-forwarded-proto": "https"})
    assert response.status_code == 303
    assert "secure" in cookie_header(response)


def test_wrong_password(web):
    client = browser(web)
    response = login(client, "wrong password")
    assert response.status_code == 401
    assert "비밀번호가 맞지 않습니다" in response.text
    assert "set-cookie" not in response.headers
    assert "wrong password" not in response.text
    assert not alive(client)
    assert client.get("/").headers["location"] == "/login"


@pytest.mark.parametrize("body", [b"", b"password=", b"other=1", b"password=%ff%fe",
                                  b"\xff\xfe\x00"])
def test_odd_login_bodies_are_just_wrong(web, body):
    response = browser(web).post("/login", content=body, headers=SAME)
    assert response.status_code == 401
    assert "set-cookie" not in response.headers


def test_oversized_login_body_is_refused(web):
    response = browser(web).post("/login", content=b"password=" + b"a" * 10_000,
                                 headers=SAME)
    assert response.status_code == 413
    assert "set-cookie" not in response.headers


def test_five_wrong_passwords_lock_even_the_right_one(web, clock):
    client = browser(web)
    for _ in range(5):
        assert login(client, "wrong password").status_code == 401
    response = login(client)
    assert response.status_code == 429
    assert "잠겼습니다" in response.text
    assert "set-cookie" not in response.headers
    # another browser (another phone) is locked too: the proxy hides who is asking
    assert login(browser(web)).status_code == 429
    clock.now += 299
    assert login(client).status_code == 429
    clock.now += 1
    assert login(client).status_code == 303


def test_session_cookie_opens_pages_until_it_expires(user, clock):
    for path in ("/api/session", "/app"):
        assert user.get(path).status_code == 200
    clock.now += 12 * 3600 - 1
    assert alive(user)
    clock.now += 1
    assert not alive(user)
    response = user.get("/app")
    assert response.status_code == 303 and response.headers["location"] == "/login"


@pytest.mark.parametrize("value", ["", "junk", "9999999999.00.00", "1.2.3.4"])
def test_forged_cookie_is_rejected(web, cache, value):
    client = browser(web)
    response = client.get("/app", headers={"cookie": f"session={value}"})
    assert response.status_code == 303 and response.content == b""
    assert response.headers["location"] == "/login"
    response = client.get("/api/session", headers={"cookie": f"session={value}"})
    assert response.status_code == 401 and response.json() == {"ok": False}
    assert cache.calls == 0


def test_tampered_and_non_ascii_cookie_is_rejected(user, web):
    good = user.cookies["session"]
    bad = good[:-1] + ("0" if good[-1] != "0" else "1")
    for value in (bad.encode(), good.encode() + "é".encode()):
        for path in ("/app", "/api/session"):
            response = browser(web).get(path, headers={b"cookie": b"session=" + value})
            assert response.status_code in (303, 401)
            assert "csrf" not in response.text
    assert browser(web).get("/api/session",
                            headers={"cookie": f"session={good}"}).status_code == 200


def csrf_of(client) -> str:
    """The token as the server hands it to the app."""
    response = client.get("/api/session")
    assert response.status_code == 200
    return response.json()["csrf"]


def test_logout_removes_the_cookie(user):
    response = user.post("/logout", content=urlencode({"csrf": csrf_of(user)}), headers=FORM)
    assert response.status_code == 303
    assert response.headers["location"] == "/login"
    parts = cookie_header(response)
    assert "max-age=0" in parts and "httponly" in parts and "samesite=strict" in parts
    assert not alive(user)


def test_logout_is_post_only(user):
    assert user.get("/logout").status_code == 405
    assert alive(user)


# ------------------------------------------------------------------ cross-site POSTs
@pytest.mark.parametrize("headers", [
    {},
    {"origin": "https://evil.com"},
    {"origin": "null"},
    {"origin": ""},
    {"origin": "http://localhost:9999"},
    {"origin": "http://localhost.evil.com"},
    {"origin": "http://evil.com@localhost"},
    {"origin": "localhost"},
    {"origin": "http://["},
    {"referer": "https://evil.com/login"},
    {"origin": "https://evil.com", "referer": "http://localhost/login"}])
def test_cross_origin_post_is_refused(user, web, clock, headers):
    token = csrf_of(user)                             # even a stolen token does not help
    for path in ("/logout", *API_POSTS):
        response = user.post(path, content=urlencode({"csrf": token}),
                             headers={"content-type": "application/x-www-form-urlencoded",
                                      **headers})
        assert response.status_code == 403, path
        assert "set-cookie" not in response.headers
        assert_secure_headers(response)
    assert alive(user)                                # still logged in
    for _ in range(6):                                # cannot log in or lock the user out
        refused = login(browser(web), headers=headers)
        assert refused.status_code == 403 and "set-cookie" not in refused.headers
    assert login(browser(web)).status_code == 303


@pytest.mark.parametrize("headers", [
    {"origin": "http://localhost"}, {"referer": "http://localhost/login"},
    {"origin": "HTTP://LocalHost"}])
def test_same_origin_post_is_accepted(web, headers):
    assert login(browser(web), headers=headers).status_code == 303


@pytest.mark.parametrize("method", ["put", "patch", "delete"])
def test_other_unsafe_methods_need_the_same_origin(user, method):
    for path in ("/", "/api/session", "/api/watchlist", "/api/orders/confirm"):
        assert getattr(user, method)(path).status_code == 403


@pytest.mark.parametrize("path", API_POSTS)
def test_api_posts_need_the_sessions_token(user, web, path):
    """Same origin and a session are not enough: a form without the session's own token is
    refused before any handler."""
    other = browser(web)
    assert login(other).status_code == 303
    for fields in ({}, {"csrf": ""}, {"csrf": "0" * 64}, {"csrf": csrf_of(other)}):
        response = user.post(path, content=urlencode(fields), headers=FORM)
        assert response.status_code == 403, (path, fields)
        assert "set-cookie" not in response.headers
        assert_secure_headers(response)
    response = user.post(f"{path}?csrf={csrf_of(user)}", content=b"", headers=FORM)
    assert response.status_code == 403                # a token in the URL does not count
    assert alive(user)
    # the session's own token gets past the guard to the handler, which answers in JSON
    response = user.post(path, content=urlencode({"csrf": csrf_of(user)}), headers=FORM)
    assert response.headers["content-type"].startswith("application/json"), path
    assert "ok" in response.json()


# ------------------------------------------------------------------ pages
@pytest.mark.parametrize("path", ["/app", "/app/orders", "/api/session", "/api/watchlist"])
def test_logged_in_answers_carry_the_secure_headers(user, path):
    response = user.get(path)
    assert response.status_code == 200
    assert_secure_headers(response)


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json", "/nowhere",
                                  "/api/nowhere"])
def test_no_api_docs_and_korean_404(user, path):
    response = user.get(path)
    assert response.status_code == 404
    assert "페이지를 찾을 수 없습니다" in response.text
    assert "openapi" not in response.text.lower()
    assert_secure_headers(response)


def test_the_only_routes_that_change_anything(web):
    posts = {r.path for r in web.routes
             if set(getattr(r, "methods", None) or ()) - {"GET", "HEAD"}}
    # the login, the paper ledger, flags and settings only; nothing releases the
    # emergency stop and nothing sends a real order
    assert posts == STATE_CHANGING
    for route in web.routes:
        methods = set(getattr(route, "methods", None) or ())
        if methods - {"GET", "HEAD"}:
            assert methods == {"POST"}, route.path    # no PUT/DELETE/PATCH anywhere


@pytest.mark.parametrize("path", ["/boom", "/api/boom"])
def test_unexpected_error_page_shows_nothing_about_it(web, caplog, path):
    def boom():
        raise RuntimeError("secret account 123-45-678901")
    web.add_api_route(path, boom)
    client = browser(web)
    login(client)
    response = client.get(path)
    assert response.status_code == 500
    assert "오류" in response.text
    assert "123-45" not in response.text and "RuntimeError" not in response.text
    assert "Traceback" not in response.text
    assert "123-45" not in caplog.text
    assert "RuntimeError" in caplog.text
    assert_secure_headers(response)


# ------------------------------------------------------------------ command line
@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADE_SYNCED", str(tmp_path / "synced.yaml"))
    monkeypatch.delenv("TOSS_ACCOUNT_SEQ", raising=False)
    runs = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: runs.append((a, k)))

    def no_client(*a, **k):
        raise AssertionError("no client may be created here")
    monkeypatch.setattr(pipeline, "make_client_from_env", no_client)
    runner = CliRunner()

    def invoke(*args, **kwargs):
        return runner.invoke(lab, ["app", *args], **kwargs)
    invoke.runs = runs
    return invoke


def test_cli_set_password(cli):
    result = cli("set-password", input="hunter2-hunter2\nhunter2-hunter2\n")
    assert result.exit_code == 0, result.output
    assert "hunter2" not in result.output
    assert security.check_password("hunter2-hunter2")
    assert auth_file().stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("typed, message", [
    ("hunter2-hunter2\nhunter3-hunter3\n", "서로 다릅니다"),
    ("short77\nshort77\n", "8자")])
def test_cli_set_password_refusals(cli, typed, message):
    result = cli("set-password", input=typed)
    assert result.exit_code == 1
    assert message in result.output
    assert "hunter" not in result.output and "short77" not in result.output
    assert not auth_file().exists()


def test_cli_set_password_takes_no_argument(cli):
    assert cli("set-password", "hunter2-hunter2").exit_code == 2
    assert not auth_file().exists()


def test_cli_run_needs_a_password(cli):
    result = cli("run")
    assert result.exit_code == 1
    assert "set-password" in result.output
    assert cli.runs == []


def test_cli_run_has_no_host_option(cli):
    security.set_password(PASSWORD)
    result = cli("run", "--host", "0.0.0.0")
    assert result.exit_code == 2
    assert cli.runs == []


@pytest.mark.parametrize("args, port", [((), 8765), (("--port", "9001"), 9001)])
def test_cli_run_binds_loopback_without_access_log(cli, monkeypatch, args, port):
    from autotrade.app import account

    security.set_password(PASSWORD)
    built, fetched, caches, options_seen = [], [], [], []

    def make(path, **kwargs):
        built.append((path, kwargs))
        return "client"

    monkeypatch.setattr(pipeline, "make_client_from_env", make)
    monkeypatch.setattr(account, "fetch_snapshot",
                        lambda client, today: fetched.append((client, today)))
    real = account.AccountCache
    monkeypatch.setattr(account, "AccountCache",
                        lambda fetch, **kw: caches.append(real(fetch, **kw))
                        or options_seen.append(kw) or caches[-1])
    result = cli("run", "--mode", "paper", *args)   # the paper app alone: one cache, one app
    assert result.exit_code == 0, result.output
    assert built == [(pipeline.token_path(), {"timeout": 10.0, "max_attempts": 2,
                                           "max_retry_wait": 10.0})]
    (positional, options), = cli.runs
    assert options["host"] == "127.0.0.1" and options["port"] == port
    assert options["access_log"] is False
    assert options["server_header"] is False
    assert options["ws"] == "none"
    assert "reload" not in options and "workers" not in options
    assert positional[0].state.cache is caches[0]
    assert options_seen == [{"first_wait": 15.0}]  # a slow Toss must not hold the page
    assert positional[0].state.client == "client"
    assert fetched == []                                   # nothing is read at startup
    from datetime import datetime
    caches[0].get()
    assert fetched == [("client", datetime.now(account.KST).date())]


@pytest.mark.parametrize("port", ["0", "70000", "abc"])
def test_cli_run_refuses_a_bad_port(cli, port):
    security.set_password(PASSWORD)
    assert cli("run", "--port", port).exit_code == 2
    assert cli.runs == []


def test_cli_run_bad_account_seq_is_not_echoed(cli, monkeypatch):
    from autotrade.toss.client import make_client_from_env

    security.set_password(PASSWORD)
    monkeypatch.setattr(pipeline, "make_client_from_env", make_client_from_env)
    monkeypatch.setenv("TOSS_CLIENT_ID", "cid-value")
    monkeypatch.setenv("TOSS_CLIENT_SECRET", "secret-value")
    monkeypatch.setenv("TOSS_ACCOUNT_SEQ", "123-45-678901")
    result = cli("run")
    assert result.exit_code == 1
    assert "TOSS_ACCOUNT_SEQ" in result.output and "숫자" in result.output
    for secret in ("123-45", "678901", "secret-value", "cid-value"):
        assert secret not in result.output
        assert secret not in repr(result.exception)
    assert cli.runs == []


def test_cli_run_missing_credentials(cli, monkeypatch):
    from autotrade.toss.client import make_client_from_env

    security.set_password(PASSWORD)
    monkeypatch.setattr(pipeline, "make_client_from_env", make_client_from_env)
    monkeypatch.delenv("TOSS_CLIENT_ID", raising=False)
    monkeypatch.delenv("TOSS_CLIENT_SECRET", raising=False)
    result = cli("run")
    assert result.exit_code == 1
    assert "TOSS_CLIENT_ID" in result.output and ".env" in result.output
    assert cli.runs == []
