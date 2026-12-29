"""The app's web server: pages behind a login. The real account is read-only; the paper
trading pages (`paper_web`) place orders in the paper ledger only.

Every request passes `_guard`: allowed Host, same origin for anything that is not a read,
a valid session everywhere but the login page and the style sheet, and for anything that is
not a read (but the login) a form field `csrf` that belongs to the session. Only HTTP (and the
server's lifespan) gets in: websockets are refused before any route. Nothing here sends
anything to Toss."""
from __future__ import annotations

import logging
import math
import re
import time
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from autotrade.app import (ai_web, dashboard, history, home_api, market, paper_web, security,
                           stocks, stocks_api, tossview)
from autotrade.app.account import KST, LOADING, AccountCache
from autotrade.data.store import app_mode, use_mode

HERE = Path(__file__).parent
COOKIE = "session"


def cookie_name() -> str:
    """One login for both apps: the same cookie opens the paper and the live app."""
    return COOKIE


MAX_LOGIN_BODY = 4096
MAX_FORM_BODY = 16_384       # any other form; the order forms are a few fields
CSRF_FIELD = "csrf"
FORM_TYPE = "application/x-www-form-urlencoded"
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
PLAIN_ERROR = "오류가 났습니다. 잠시 뒤에 다시 시도해 주십시오"
LATER = "다음 단계에서 열립니다"
UNKNOWN = "확인 불가"
# data older than this without a failure to blame is labelled as being refreshed
OLD_AFTER_S = 90
CHART_WIDTH = 340        # about a phone's card, so that the labels keep their size
SEARCH_SHOWN = 30
log = logging.getLogger(__name__)


# ---------------------------------------------------------------- requests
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


class _ModeScope:
    """Runs every request of this app as the paper or the live app (`use_mode`), so that one
    process can serve both."""

    def __init__(self, app, mode: str):
        self.app, self.mode = app, mode

    async def __call__(self, scope, receive, send):
        with use_mode(self.mode):
            await self.app(scope, receive, send)


class _HttpOnly:
    """The outermost layer: lets HTTP requests and the server's lifespan through and nothing
    else. A websocket would pass by `_guard` (an HTTP middleware) without Host or session
    checks, so it is closed before it reaches any route."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "lifespan"):
            await self.app(scope, receive, send)
        elif scope["type"] == "websocket":
            await receive()                          # websocket.connect
            await send({"type": "websocket.close", "code": 1008})
        else:
            raise RuntimeError(f"refused ASGI scope type {scope['type']!r}")


RANKS = {"cap": "시가총액", "volume": "거래량", "up": "상승률", "down": "하락률",
         "value": "거래대금"}
HOME_VOLUME_SHOWN = 6
SUMMARY_NOTICES = {"ok": "요약을 만들었습니다", "fail": "요약 실패",
                   "stopped": "요약을 만들 수 없는 상태입니다"}


def real_cards(snapshot) -> dict | None:
    """The four figures of the real account, in won. Profit and purchase cost are unknown
    when any holding's is: a partial sum would look like the whole."""
    if snapshot is None:
        return None
    holdings = snapshot.holdings
    known = all(h.value_krw is not None and h.pnl_krw is not None for h in holdings)
    pnl = sum((h.pnl_krw for h in holdings), Decimal(0)) if known else None
    bought = sum((h.value_krw - h.pnl_krw for h in holdings), Decimal(0)) if known else None
    return {"value": snapshot.total_krw, "cash": snapshot.cash_krw, "pnl": pnl,
            "bought": bought, "pnl_rate": pnl / bought if bought else None}


def create_app(cache: AccountCache, client=None, clock: Callable[[], float] = time.time,
               *, engine=None, engine_note: str | None = None, auto=None, buyer=None,
               ai=None, gemini_ask=None, mirror=None, mode: str | None = None) -> FastAPI:
    """`mode` (default: the process's) makes the app the paper or the live one for every
    request and for its own set-up."""
    chosen = mode or app_mode()
    with use_mode(chosen):
        app = _build_app(cache, client, clock, engine=engine, engine_note=engine_note,
                         auto=auto, buyer=buyer, ai=ai, gemini_ask=gemini_ask, mirror=mirror)
    app.add_middleware(_ModeScope, mode=chosen)      # the outermost layer
    return app


def _build_app(cache: AccountCache, client, clock: Callable[[], float], *, engine, engine_note,
               auto, buyer, ai, gemini_ask, mirror=None) -> FastAPI:
    """`engine`: the running paper engine, or None (then paper orders are refused and
    `engine_note` — e.g. `매매 엔진이 다른 곳에서 실행 중입니다` — says why)."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    app.state.cache, app.state.client = cache, client
    app.state.engine, app.state.engine_note = engine, engine_note
    app.state.auto = auto                       # the opt-in sell rules
    app.state.buyer = buyer                     # the opt-in buy rules
    app.state.ai = ai                           # the AI paper account
    app.state.mirror = mirror                   # live app only: follows the AI paper accounts
    app.state.gemini_ask = gemini_ask           # a test double for Gemini; None = the real one
    toss_calls = stocks.TossCalls()
    view = tossview.TossView(toss_calls)
    limiter = security.LoginLimiter(clock)
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.globals["mode"] = app_mode()
    templates.env.globals["prefix"] = "/live" if app_mode() == "live" else ""

    def volume_card(n: int = HOME_VOLUME_SHOWN) -> dict:
        """The home card: the most traded stocks from Toss, or rows None when Toss gave none."""
        got = view.volume_top(app.state.client, n)
        return {"rows": None if got is None else got["rows"],
                "at": None if got is None else got["at"],
                "note": market.session_note(datetime.fromtimestamp(clock(), KST))}

    # in the cache, so that a snapshot fetched in the background is kept even when no
    # page is asked for it afterwards
    built_as = app_mode()

    def record_history(snapshot):                  # runs in the cache's own thread
        with use_mode(built_as):
            history.record(snapshot)

    cache.on_fresh = record_history

    def page(request: Request, name: str, status: int = 200, **context) -> HTMLResponse:
        # only the login page and the plain notices are server-rendered; the rest is the app
        return templates.TemplateResponse(request, name, context, status_code=status)

    def message(request: Request, title: str, text: str, status: int = 200,
                tab: str | None = None, logged_in: bool = True) -> HTMLResponse:
        if request.scope["path"].startswith("/api/"):     # the React app reads data, not pages
            return JSONResponse({"ok": False, "error": text}, status_code=status)
        return page(request, "soon.html", status, title=title, text=text, tab=tab,
                    logged_in=logged_in)

    def forged(request: Request) -> HTMLResponse:
        return message(request, "요청 거부", "다른 곳에서 보낸 요청은 받지 않습니다", 403,
                       logged_in=False)

    async def without_token(request: Request) -> Response | None:
        """Why a state-changing request (not the login) may not go on: its body must be a
        form, at most MAX_FORM_BODY long, whose `csrf` field belongs to the session cookie.
        The route gets the same body."""
        media_type = request.headers.get("content-type", "").partition(";")[0]
        if media_type.strip().lower() != FORM_TYPE:
            return message(request, "요청 거부", "이 형식의 요청은 받지 않습니다", 415,
                           logged_in=False)
        body = await _read_body(request, MAX_FORM_BODY)
        if body is None:
            return message(request, "요청 거부", "입력이 너무 깁니다", 413, logged_in=False)
        # what Request.body() would have kept: the middleware's request then hands the same
        # bytes to the route (tested by test_a_checked_form_still_reaches_the_route)
        request._body = body
        fields = parse_qs(body.decode("utf-8", "replace"))
        token = fields.get(CSRF_FIELD, [None])[0]
        if not security.check_csrf(request.cookies.get(cookie_name()), token):
            return forged(request)
        return None

    def refusal(request: Request) -> Response | None:
        """Why this request may not go further, as the response to send."""
        host = _allowed_host(request)
        if host is None:
            return Response(status_code=400)
        if request.method not in SAFE_METHODS and not _same_origin(request, host):
            return forged(request)
        # scope["path"] is what the router matches; it does not depend on the Host header
        path = request.scope["path"]
        if path in ("/login", "/healthz") or path.startswith("/static/"):
            return None
        if not security.valid_session(request.cookies.get(cookie_name()), clock()):
            if path.startswith("/api/"):            # the React app: it handles the 401 itself
                return JSONResponse({"ok": False}, status_code=401)
            return RedirectResponse("/login", status_code=303)
        return None

    @app.middleware("http")
    async def _guard(request: Request, call_next):
        try:
            response = refusal(request)
            if (response is None and request.method not in SAFE_METHODS
                    and (request.method, request.scope["path"]) != ("POST", "/login")):
                response = await without_token(request)
            if response is None:
                response = await call_next(request)
                if (request.scope["path"].startswith("/api/") and response.status_code == 303
                        and "location" in response.headers):
                    # the React app follows a redirect itself: say where, as data
                    response = JSONResponse({"ok": True, "redirect": response.headers["location"]},
                                            headers={"Cache-Control": "no-store"})
        except Exception as e:
            # only the type: a message or traceback could carry account data
            log.error("request failed: %s", type(e).__name__)
            try:
                response = message(request, "오류", "화면을 만드는 중에 오류가 났습니다", 500,
                                   logged_in=False)
            except Exception as again:
                # the error page itself failed (a template): plain text, still no details
                log.error("error page failed: %s", type(again).__name__)
                response = Response(PLAIN_ERROR, status_code=500,
                                    media_type="text/plain; charset=utf-8")
        response.headers.update(HEADERS)
        return response

    @app.exception_handler(HTTPException)
    async def _http_error(request: Request, error: HTTPException):
        text = ("페이지를 찾을 수 없습니다" if error.status_code == 404
                else "처리할 수 없는 요청입니다")
        logged_in = security.valid_session(request.cookies.get(cookie_name()), clock())
        return message(request, "안내", text, error.status_code, logged_in=logged_in)

    @app.get("/healthz")
    def healthz():
        """For `lab health` and a watchdog: the process is up. It says nothing else."""
        return {"ok": True}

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
        verified: list[bytes] = []

        def check() -> bool:
            salt = security.verify_password(password)
            if salt is not None:
                verified.append(salt)
            return salt is not None

        # in a thread: scrypt is slow on purpose and must not stop other requests
        outcome = await run_in_threadpool(limiter.attempt, check)
        if outcome == "locked":
            minutes = max(1, math.ceil(limiter.locked_for() / 60))
            return failed(f"로그인에 여러 번 실패해 잠겼습니다. {minutes}분 뒤에 다시 시도해 "
                          "주십시오. Mac에서 `uv run lab app set-password`로 비밀번호를 새로 "
                          "정하면 바로 풀립니다", 429)
        if outcome == "wrong":
            return failed("비밀번호가 맞지 않습니다", 401)
        try:
            # signed only for the password that was checked, not one set in between
            cookie = security.make_session(clock(), verified[0])
        except security.PasswordChanged:
            return failed("비밀번호가 방금 바뀌었습니다. 새 비밀번호로 로그인해 주십시오", 401)
        response = RedirectResponse("/", status_code=303)
        response.set_cookie(cookie_name(), cookie,
                            max_age=security.SESSION_S, **_cookie_flags(request))
        return response

    @app.post("/logout")
    def logout(request: Request):
        # every device: a copied or forgotten cookie ends here too
        security.revoke_sessions()
        response = RedirectResponse("/login", status_code=303)
        response.delete_cookie(cookie_name(), **_cookie_flags(request))
        return response

    # the old pages' addresses now lead to the same screen of the React app
    OLD_PAGES = ("stocks", "basket", "watchlist", "signals", "paper", "orders", "auto", "ai")

    @app.get("/")
    def old_home():
        return RedirectResponse("/app", status_code=303)

    def lead_to_app(old: str):
        def go(request: Request, rest: str = ""):
            target = f"/app/{old}" + (f"/{rest}" if rest else "")
            query = request.url.query
            return RedirectResponse(target + (f"?{query}" if query else ""), status_code=303)
        return go

    for old in OLD_PAGES:
        app.get(f"/{old}")(lead_to_app(old))
        app.get(f"/{old}/{{rest:path}}")(lead_to_app(old))

    paper_web.register(app, clock)
    if app_mode() == "live":
        from autotrade.app import live_web
        live_web.register(app)
    ai_web.register(app)
    dashboard.register(app)
    home_api.register(app, clock=clock, real_cards=real_cards)
    stocks_api.register(app, view=view, toss_calls=toss_calls, clock=clock, ranks=RANKS,
                        volume_card=volume_card)

    # the React app (frontend/, built into static/app/): same login, same cookie
    @app.get("/api/session")
    def api_session(request: Request):
        cookie = request.cookies.get(cookie_name())
        return JSONResponse({"ok": True, "csrf": security.csrf_token(cookie),
                             "mode": app_mode()})

    @app.get("/app")
    @app.get("/app/{rest:path}")
    def react_app(rest: str = ""):
        index = HERE / "static" / "app" / "index.html"
        if not index.is_file():
            return Response("화면이 아직 만들어지지 않았습니다(frontend 빌드 필요)", status_code=503,
                            media_type="text/plain; charset=utf-8")
        return FileResponse(index)

    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    app.add_middleware(_HttpOnly)          # added last: the outermost layer
    return app
