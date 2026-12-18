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

from autotrade.app import (ai_web, basket, dashboard, stocks_api, filing_ai, history, home_api, market, paper_web, pie, security,
                           signals, stocks, tossview, watchlist)
from autotrade.app.account import KST, LOADING, AccountCache
from autotrade.app.charts import line_svg, mini_svg

HERE = Path(__file__).parent
COOKIE = "session"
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


# ---------------------------------------------------------------- how values are shown
# None is always 확인 불가, never 0.
def _number(value: Decimal, least: int, most: int) -> str:
    """With thousands separators and `least` to `most` decimals."""
    text = f"{_rounded(value, most):,f}"
    if most > least:
        whole, _, decimals = text.partition(".")
        decimals = decimals.rstrip("0").ljust(least, "0")
        text = f"{whole}.{decimals}" if decimals else whole
    return text


def _rounded(value: Decimal | int, places: int) -> Decimal:
    # int: the paper ledger keeps prices and quantities as whole numbers
    return Decimal(value).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)


def _won(value: Decimal | None) -> str:
    return UNKNOWN if value is None else f"{int(_rounded(value, 0)):,}원"


def _signed(value: Decimal | None, places: int, unit: str) -> tuple[str, str]:
    """(style class, text) of a change; the sign is that of the value as shown."""
    if value is None:
        return "unknown", UNKNOWN
    shown = _rounded(value, places)
    kind, sign = (("up", "+") if shown > 0 else ("down", "-") if shown < 0
                  else ("flat", "±"))
    return kind, f"{sign}{abs(shown):,f}{unit}"


def _signed_won(value: Decimal | None) -> tuple[str, str]:
    return _signed(value, 0, "원")


def _signed_percent(fraction: Decimal | None) -> tuple[str, str]:
    return _signed(None if fraction is None else fraction * 100, 2, "%")


def _price(value: Decimal | None, currency: str) -> str:
    """A price in its own currency."""
    if value is None:
        return UNKNOWN
    if currency == "KRW":
        return f"{_number(value, 0, 2)}원"
    if currency == "USD":
        return f"${_number(value, 2, 4)}"
    return f"{_number(value, 0, 4)} {currency}"


def _rate(value: Decimal) -> str:
    return f"{_number(value, 2, 2)}원"


def _shares(value: Decimal | None) -> str:
    return UNKNOWN if value is None else f"{_number(value, 0, 6)}주"


def _index_value(value: Decimal | None) -> str:
    """A market index: points, not money."""
    return UNKNOWN if value is None else _number(value, 2, 2)


def _close(value: float) -> str:
    """A stored closing price in won."""
    return _price(Decimal(str(value)), "KRW")


def _kst(at: datetime | None, form: str = "%Y-%m-%d %H:%M:%S") -> str:
    if at is None:
        return UNKNOWN
    return (at if at.tzinfo is None else at.astimezone(KST)).strftime(form)


def _pie_parts(sectors) -> list[dict]:
    return pie.slices([(s["name"], s["weight"]) for s in sectors])


FILTERS = {"pie_parts": _pie_parts, "pie_gradient": pie.conic, "won": _won, "signed_won": _signed_won, "signed_percent": _signed_percent,
           "price": _price, "rate": _rate, "shares": _shares, "kst": _kst,
           "index_value": _index_value, "close": _close}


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
               ai=None, gemini_ask=None) -> FastAPI:
    """`engine`: the running paper engine, or None (then paper orders are refused and
    `engine_note` — e.g. `매매 엔진이 다른 곳에서 실행 중입니다` — says why)."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)
    app.state.cache, app.state.client = cache, client
    app.state.engine, app.state.engine_note = engine, engine_note
    app.state.auto = auto                       # the opt-in sell rules
    app.state.buyer = buyer                     # the opt-in buy rules
    app.state.ai = ai                           # the AI paper account
    app.state.gemini_ask = gemini_ask           # a test double for Gemini; None = the real one
    toss_calls = stocks.TossCalls()
    view = tossview.TossView(toss_calls)
    limiter = security.LoginLimiter(clock)
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters.update(FILTERS)
    templates.env.globals["paper_notes"] = paper_web.NOTES

    def volume_card(n: int = HOME_VOLUME_SHOWN) -> dict:
        """The home card: the most traded stocks from Toss, or rows None when Toss gave none."""
        got = view.volume_top(app.state.client, n)
        return {"rows": None if got is None else got["rows"],
                "at": None if got is None else got["at"],
                "note": market.session_note(datetime.fromtimestamp(clock(), KST))}

    templates.env.globals["volume_card"] = volume_card
    # in the cache, so that a snapshot fetched in the background is kept even when no
    # page is asked for it afterwards
    cache.on_fresh = history.record

    def page(request: Request, name: str, status: int = 200, **context) -> HTMLResponse:
        # the token of the forms (logout, later the orders) on every logged-in page
        cookie = request.cookies.get(COOKIE)
        # which badge the header shows: paper pages and real-account pages never mix
        context["paper"] = paper_web.is_paper(request.scope["path"])
        context["csrf"] = (security.csrf_token(cookie)
                           if context.get("logged_in") and cookie
                           and security.valid_session(cookie, clock()) else None)
        return templates.TemplateResponse(request, name, context, status_code=status)

    def message(request: Request, title: str, text: str, status: int = 200,
                tab: str | None = None, logged_in: bool = True) -> HTMLResponse:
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
        if not security.check_csrf(request.cookies.get(COOKIE), token):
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
        if path == "/login" or path.startswith("/static/"):
            return None
        if not security.valid_session(request.cookies.get(COOKIE), clock()):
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
        response.set_cookie(COOKIE, cookie,
                            max_age=security.SESSION_S, **_cookie_flags(request))
        return response

    @app.post("/logout")
    def logout(request: Request):
        # every device: a copied or forgotten cookie ends here too
        security.revoke_sessions()
        response = RedirectResponse("/login", status_code=303)
        response.delete_cookie(COOKIE, **_cookie_flags(request))
        return response

    @app.get("/")
    def home(request: Request):
        snapshot, reason = cache.get()
        old = (snapshot is not None
               and clock() - snapshot.taken_at.timestamp() > OLD_AFTER_S)
        return page(request, "home.html", tab="home", logged_in=True,
                    snapshot=snapshot, reason=reason, old=old,
                    cards=real_cards(snapshot),
                    loading=reason in (None, LOADING), loading_text=LOADING,
                    chart=line_svg(history.load(), width=CHART_WIDTH),
                    unknown=UNKNOWN, later=LATER)

    @app.get("/stocks")
    def stock_search(request: Request, q: str = "", board: str = "", rank: str = ""):
        q = q.strip()[:stocks.MAX_QUERY]
        board = board if board in stocks.BOARDS else stocks.BOARDS[0]
        rank = rank if rank in RANKS else "cap"
        ranked = None if q or rank != "cap" else stocks.top(client, toss_calls)
        local = rank in ("up", "down", "value")
        ready, moves = stocks.rankings() if local and not q else (False, None)
        hot = volume_card(market.VOLUME_TOP) if rank == "volume" and not q else None
        # one more than is shown, to know whether the list was cut
        results = stocks.search(q, SEARCH_SHOWN + 1)
        more = results is not None and len(results) > SEARCH_SHOWN
        return page(request, "stocks.html", tab="stocks", logged_in=True, q=q,
                    results=None if results is None else results[:SEARCH_SHOWN], more=more,
                    indices=stocks.indices(client, toss_calls),
                    max_query=stocks.MAX_QUERY, unknown=UNKNOWN, board=board,
                    boards=stocks.BOARDS, top=None if ranked is None else ranked[board],
                    rank=rank, ranks=RANKS, ready=ready, moves=moves, hot=hot,
                    names=stocks.names())

    # `:path`, so that a symbol with slashes gets the same answer as any other unknown one
    @app.get("/stocks/{symbol:path}")
    def stock_detail(request: Request, symbol: str):
        # the route's pattern lets a trailing newline through without it being in `symbol`
        exact = request.scope["path"] == f"/stocks/{symbol}"
        stock = stocks.detail(symbol, client, toss_calls) if exact else None
        if stock is None:
            return message(request, "종목", "종목을 찾을 수 없습니다", 404, tab="stocks")
        now = datetime.fromtimestamp(clock(), KST)
        today = now.date()
        days = view.candles(client, stock["symbol"])      # Toss daily bars; None = failed
        # a signal only uses days that are over; the chart may show today's running bar
        reading = None if days is None else signals.compute(
            market.regular_session_bars(days, now))
        return page(request, "stock.html", tab="stocks", logged_in=True, stock=stock,
                    quote=view.change(client, stock["symbol"], stock["price"], today),
                    mini=None if days is None else mini_svg(list(days["close"].tail(60))),
                    signal=reading, signal_warning=signals.WARNING,
                    signal_comment_note=signals.COMMENT_NOTE, toss_failed=days is None,
                    session_note=market.session_note(now),
                    chart=line_svg(stock["closes"] or [], width=CHART_WIDTH),
                    unknown=UNKNOWN, in_basket=stock["symbol"] in (basket.load() or []),
                    in_watchlist=stock["symbol"] in (watchlist.load() or []),
                    ai=filing_ai.panel(stock["filings"], today, app.state.gemini_ask),
                    ai_notice=SUMMARY_NOTICES.get(request.query_params.get("s", "")),
                    ai_disclaimer=filing_ai.DISCLAIMER)

    @app.post("/stocks/{symbol}/summary")
    async def filing_summary(request: Request, symbol: str):
        """The only place that may call Gemini: the button on the stock page."""
        def run():
            stock = stocks.detail(symbol, None)
            if stock is None or stock["filings"] is None:
                return message(request, "종목", "종목을 찾을 수 없습니다", 404, tab="stocks")
            today = datetime.fromtimestamp(clock(), KST).date()
            got = filing_ai.summarize_missing(stock["filings"], stock["name"], symbol, today,
                                              app.state.gemini_ask)
            result = ("stopped" if got["stopped"] and not got["done"] and not got["failed"]
                      else "fail" if got["failed"] else "ok")
            return RedirectResponse(f"/stocks/{symbol}?s={result}#filing-ai", status_code=303)

        return await run_in_threadpool(run)

    def basket_page(request: Request, status: int = 200, error: str | None = None):
        symbols = basket.load()
        today = datetime.fromtimestamp(clock(), KST).date()
        rows = None if symbols is None else stocks.watched(symbols, today, client, toss_calls)
        return page(request, "basket.html", status, tab="stocks", sub="basket",
                    logged_in=True, rows=rows, error=error, limit=basket.MAX_ITEMS)

    @app.get("/basket")
    def basket_view(request: Request):
        return basket_page(request)

    @app.post("/basket")
    async def basket_change(request: Request):
        fields = parse_qs((await request.body()).decode("utf-8", "replace"))
        symbol = fields.get("symbol", [""])[0]
        change = {"add": basket.add, "remove": basket.remove}.get(fields.get("action", [""])[0])

        def run():
            if change is None:
                return basket_page(request, 400, "알 수 없는 요청입니다")
            refused = change(symbol)
            if refused:
                return basket_page(request, 400, refused)
            return RedirectResponse("/basket", status_code=303)

        return await run_in_threadpool(run)

    def watchlist_page(request: Request, status: int = 200, error: str | None = None):
        symbols = watchlist.load()
        rows = None
        if symbols is not None:
            prices = view.prices(client, symbols) if symbols else {}
            rows = [{"symbol": s, "name": (stocks.lookup(s) or {"name": s})["name"],
                     "price": (prices or {}).get(s)} for s in symbols]
        return page(request, "watchlist.html", status, tab="stocks", sub="watchlist",
                    logged_in=True, rows=rows, error=error, limit=watchlist.MAX_ITEMS,
                    failed=tossview.FAILED,
                    note=market.session_note(datetime.fromtimestamp(clock(), KST)))

    def signal_board(request: Request):
        """The reference indicators of every basket and watchlist stock in one table."""
        picked = [("바구니", c) for c in (basket.load() or [])]
        picked += [("관심", c) for c in (watchlist.load() or [])]
        seen, rows = set(), []
        now = datetime.fromtimestamp(clock(), KST)
        for source, symbol in picked:
            if symbol in seen:
                continue
            seen.add(symbol)
            if len(rows) >= tossview.MAX_SYMBOLS:
                break
            days = view.candles(client, symbol)
            reading = None if days is None else signals.compute(
                market.regular_session_bars(days, now))
            rows.append({"symbol": symbol, "source": source,
                         "name": (stocks.lookup(symbol) or {"name": symbol})["name"],
                         "failed": days is None, "reading": reading})
        counts = {v: sum(1 for r in rows if r["reading"] and r["reading"].get("status") == "ok"
                         and r["reading"]["verdict"] == v) for v in ("강세", "중립", "약세")}
        return page(request, "signals.html", tab="stocks", sub="signals", logged_in=True,
                    rows=rows, counts=counts, warning=signals.WARNING, failed=tossview.FAILED,
                    cap=tossview.MAX_SYMBOLS, note=market.session_note(now))

    @app.get("/signals")
    async def signal_board_view(request: Request):
        return await run_in_threadpool(signal_board, request)

    @app.get("/watchlist")
    def watchlist_view(request: Request):
        return watchlist_page(request)

    @app.post("/watchlist")
    async def watchlist_change(request: Request):
        fields = parse_qs((await request.body()).decode("utf-8", "replace"))
        symbol = fields.get("symbol", [""])[0]
        change = {"add": watchlist.add,
                  "remove": watchlist.remove}.get(fields.get("action", [""])[0])

        def run():
            if change is None:
                return watchlist_page(request, 400, "알 수 없는 요청입니다")
            refused = change(symbol)
            if refused:
                return watchlist_page(request, 400, refused)
            return RedirectResponse("/watchlist", status_code=303)

        return await run_in_threadpool(run)

    paper_web.register(app, page, clock)
    ai_web.register(app, page)
    dashboard.register(app)
    home_api.register(app, clock=clock, real_cards=real_cards)
    stocks_api.register(app, view=view, toss_calls=toss_calls, clock=clock, ranks=RANKS,
                        volume_card=volume_card)

    # the React app (frontend/, built into static/app/): same login, same cookie
    @app.get("/api/session")
    def api_session(request: Request):
        cookie = request.cookies.get(COOKIE)
        return JSONResponse({"ok": True, "csrf": security.csrf_token(cookie)})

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
