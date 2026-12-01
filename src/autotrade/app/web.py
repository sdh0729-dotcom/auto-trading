"""The app's web server: read-only pages behind a login.

Every request passes `_guard`: allowed Host, same origin for anything that is not a read,
a valid session everywhere but the login page and the style sheet. Nothing here sends
anything to Toss."""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from autotrade.app import security
from autotrade.app.account import AccountCache

HERE = Path(__file__).parent
COOKIE = "session"
MAX_LOGIN_BODY = 4096
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")
# localhost, 127.0.0.1 or a Tailscale name, each with an optional port
HOST_RE = re.compile(r"(localhost|127\.0\.0\.1|([a-z0-9_-]+\.)+ts\.net)(:[0-9]{1,5})?",
                     re.IGNORECASE | re.ASCII)
HEADERS = {
    "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'",
    "X-Frame-Options": "DENY",
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    # not "no-referrer": browsers would then send `Origin: null` with the forms
    "Referrer-Policy": "same-origin",
}
LATER = "다음 단계에서 열립니다"
log = logging.getLogger(__name__)


def _allowed_host(request: Request) -> str | None:
    """The request's Host when there is exactly one and it is allowed, else None."""
    hosts = request.headers.getlist("host")
    if len(hosts) != 1 or not HOST_RE.fullmatch(hosts[0]):
        return None
    return hosts[0]


def _same_origin(request: Request, host: str) -> bool:
    """Whether Origin (or, without one, Referer) names the same host and port as Host."""
    source = request.headers.get("origin")
    if source is None:
        source = request.headers.get("referer")
    if not source:
        return False
    try:
        netloc = urlsplit(source).netloc
    except ValueError:
        return False
    return netloc.lower() == host.lower()


def _https(request: Request) -> bool:
    forwarded = request.headers.get("x-forwarded-proto", "")
    return (request.url.scheme == "https"
            or "https" in [p.strip().lower() for p in forwarded.split(",")])


def _cookie_flags(request: Request) -> dict:
    return {"path": "/", "httponly": True, "samesite": "strict", "secure": _https(request)}


async def _read_body(request: Request, limit: int) -> bytes | None:
    """The request body, or None as soon as it is longer than `limit`."""
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            return None
    return body


def create_app(cache: AccountCache, client=None, clock: Callable[[], float] = time.time
               ) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    app.state.cache, app.state.client = cache, client
    limiter = security.LoginLimiter(clock)
    templates = Jinja2Templates(directory=HERE / "templates")

    def page(request: Request, name: str, status: int = 200, **context) -> HTMLResponse:
        return templates.TemplateResponse(request, name, context, status_code=status)

    def message(request: Request, title: str, text: str, status: int = 200,
                tab: str | None = None, logged_in: bool = True) -> HTMLResponse:
        return page(request, "soon.html", status, title=title, text=text, tab=tab,
                    logged_in=logged_in)

    def refusal(request: Request) -> Response | None:
        """Why this request may not go further, as the response to send."""
        host = _allowed_host(request)
        if host is None:
            return Response(status_code=400)
        if request.method not in SAFE_METHODS and not _same_origin(request, host):
            return message(request, "요청 거부", "다른 곳에서 보낸 요청은 받지 않습니다", 403,
                           logged_in=False)
        # scope["path"] is what the router matches; it does not depend on the Host header
        path = request.scope["path"]
        if path == "/login" or path.startswith("/static/"):
            return None
        if not security.valid_session(request.cookies.get(COOKIE), clock()):
            return RedirectResponse("/login", status_code=303)
        return None

    @app.middleware("http")
    async def _guard(request: Request, call_next):
        try:
            response = refusal(request)
            if response is None:
                response = await call_next(request)
        except Exception as e:
            # only the type: a message or traceback could carry account data
            log.error("request failed: %s", type(e).__name__)
            response = message(request, "오류", "화면을 만드는 중에 오류가 났습니다", 500,
                               logged_in=False)
        response.headers.update(HEADERS)
        return response

    @app.exception_handler(HTTPException)
    async def _http_error(request: Request, error: HTTPException):
        text = ("페이지를 찾을 수 없습니다" if error.status_code == 404
                else "처리할 수 없는 요청입니다")
        logged_in = security.valid_session(request.cookies.get(COOKIE), clock())
        return message(request, "안내", text, error.status_code, logged_in=logged_in)

    @app.get("/login")
    def login_form(request: Request):
        return page(request, "login.html", error=None, logged_in=False)

    @app.post("/login")
    async def login(request: Request):
        def failed(text: str, status: int):
            return page(request, "login.html", status, error=text, logged_in=False)

        body = await _read_body(request, MAX_LOGIN_BODY)
        if body is None:
            return failed("입력이 너무 깁니다", 413)
        fields = parse_qs(body.decode("utf-8", "replace"))
        password = fields.get("password", [""])[0]
        # in a thread: scrypt is slow on purpose and must not stop other requests
        outcome = await run_in_threadpool(
            limiter.attempt, lambda: security.check_password(password))
        if outcome == "locked":
            return failed("로그인에 여러 번 실패해 잠겼습니다. 5분 뒤에 다시 시도해 주십시오", 429)
        if outcome == "wrong":
            return failed("비밀번호가 맞지 않습니다", 401)
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(COOKIE, security.make_session(clock()),
                            max_age=security.SESSION_S, **_cookie_flags(request))
        return response

    @app.post("/logout")
    def logout(request: Request):
        response = RedirectResponse("/login", status_code=303)
        response.delete_cookie(COOKIE, **_cookie_flags(request))
        return response

    @app.get("/")
    def home(request: Request):
        return message(request, "홈", "화면을 준비하고 있습니다", tab="home")

    @app.get("/stocks")
    def stocks(request: Request):
        return message(request, "종목", "화면을 준비하고 있습니다", tab="stocks")

    @app.get("/orders")
    def orders(request: Request):
        return message(request, "주문", LATER, tab="orders")

    @app.get("/auto")
    def auto(request: Request):
        return message(request, "자동", LATER, tab="auto")

    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    return app
