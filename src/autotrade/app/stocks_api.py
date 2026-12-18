"""JSON for the React app's stock screens: search and ranks, one stock, the watchlist, the
auto-buy basket and the reference-indicator board. The same data and rules as the old pages;
the two lists are changed with a form body and the session's csrf token (checked by the guard)."""
from __future__ import annotations

from datetime import datetime
from typing import Callable
from urllib.parse import parse_qs

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from autotrade.app import basket, filing_ai, market, signals, stocks, tossview, watchlist
from autotrade.app.ai_web import _plain as plain
from autotrade.app.paper.ledger import KST

SEARCH_SHOWN = 30
CLOSES_SHOWN = 120
HEADERS = {"Cache-Control": "no-store"}


def _json(body: dict, status: int = 200) -> JSONResponse:
    return JSONResponse(plain(body), status_code=status, headers=HEADERS)


def register(app: FastAPI, *, view, toss_calls, clock: Callable[[], float], ranks: dict,
             volume_card: Callable) -> None:
    def client():
        return app.state.client

    def now() -> datetime:
        return datetime.fromtimestamp(clock(), KST)

    # ------------------------------------------------------------------ search and ranks
    @app.get("/api/stocks")
    async def api_stocks(q: str = "", board: str = "", rank: str = ""):
        def run():
            query = q.strip()[:stocks.MAX_QUERY]
            b = board if board in stocks.BOARDS else stocks.BOARDS[0]
            r = rank if rank in ranks else "cap"
            found = stocks.search(query, SEARCH_SHOWN + 1) if query else []
            out = {"ok": True, "q": query, "board": b, "boards": list(stocks.BOARDS),
                   "rank": r, "ranks": ranks,
                   "indices": [{"name": n, "value": v}
                               for n, v in stocks.indices(client(), toss_calls)],
                   "results": None if found is None else found[:SEARCH_SHOWN],
                   "more": bool(found) and len(found) > SEARCH_SHOWN,
                   "top": None, "moves": None, "ready": None, "hot": None}
            if query:
                return out
            if r == "cap":
                ranked = stocks.top(client(), toss_calls)
                out["top"] = None if ranked is None else ranked[b]
            elif r == "volume":
                out["hot"] = volume_card(market.VOLUME_TOP)
            else:
                ready, moves = stocks.rankings()
                out["ready"] = ready
                out["moves"] = None if moves is None else {"date": moves["date"],
                                                           "rows": moves[r]}
            return out

        return _json(await run_in_threadpool(run))

    # ------------------------------------------------------------------ one stock
    @app.get("/api/stocks/{symbol}")
    async def api_stock(request: Request, symbol: str):
        def run():
            exact = request.scope["path"] == f"/api/stocks/{symbol}"
            stock = stocks.detail(symbol, client(), toss_calls) if exact else None
            if stock is None:
                return _json({"ok": False, "error": "종목을 찾을 수 없습니다"}, 404)
            at = now()
            days = view.candles(client(), stock["symbol"])
            reading = None if days is None else signals.compute(
                market.regular_session_bars(days, at))
            filings = filing_ai.panel(stock["filings"], at.date(), app.state.gemini_ask)
            return _json({
                "ok": True, "stock": {k: stock[k] for k in
                                      ("symbol", "name", "delisted", "currency", "price_at",
                                       "warnings", "filings")},
                "price": stock["price"],
                "quote": view.change(client(), stock["symbol"], stock["price"], at.date()),
                "closes": (stock["closes"] or [])[-CLOSES_SHOWN:] if stock["closes"] is not None
                else None,
                "toss_failed": days is None, "session_note": market.session_note(at),
                "signal": reading, "signal_warning": signals.WARNING,
                "in_basket": stock["symbol"] in (basket.load() or []),
                "in_watchlist": stock["symbol"] in (watchlist.load() or []),
                "summaries": None if filings is None else [
                    {"title": it.get("title"), "filed_date": it.get("filed_date"),
                     "summary": it.get("summary")} for it in filings["items"]],
                "ai": None if filings is None else {k: filings[k] for k in
                                                    ("missing", "can_ask", "why", "left")},
                "disclaimer": filing_ai.DISCLAIMER})

        return await run_in_threadpool(run)

    @app.post("/api/stocks/{symbol}/summary")
    async def api_summary(request: Request, symbol: str):
        """The only place that may call Gemini: the button on the stock screen."""
        def run():
            exact = request.scope["path"] == f"/api/stocks/{symbol}/summary"
            stock = stocks.detail(symbol, None) if exact else None
            if stock is None or stock["filings"] is None:
                return _json({"ok": False, "error": "종목을 찾을 수 없습니다"}, 404)
            got = filing_ai.summarize_missing(stock["filings"], stock["name"], symbol,
                                              now().date(), app.state.gemini_ask)
            result = ("stopped" if got["stopped"] and not got["done"] and not got["failed"]
                      else "fail" if got["failed"] else "ok")
            return _json({"ok": True, "result": result, "done": got["done"],
                          "failed": got["failed"]})

        return await run_in_threadpool(run)

    # ------------------------------------------------------------------ the two lists
    @app.get("/api/watchlist")
    async def api_watchlist():
        def run():
            symbols = watchlist.load()
            if symbols is None:
                return _json({"ok": True, "rows": None, "limit": watchlist.MAX_ITEMS})
            prices = view.prices(client(), symbols) if symbols else {}
            rows = [{"symbol": s, "name": (stocks.lookup(s) or {"name": s})["name"],
                     "price": (prices or {}).get(s)} for s in symbols]
            return _json({"ok": True, "rows": rows, "limit": watchlist.MAX_ITEMS,
                          "note": market.session_note(now()), "failed": tossview.FAILED})

        return await run_in_threadpool(run)

    @app.get("/api/basket")
    async def api_basket():
        def run():
            symbols = basket.load()
            rows = None if symbols is None else stocks.watched(symbols, now().date(),
                                                               client(), toss_calls)
            return _json({"ok": True, "rows": rows, "limit": basket.MAX_ITEMS})

        return await run_in_threadpool(run)

    async def _change(request: Request, module) -> JSONResponse:
        fields = parse_qs((await request.body()).decode("utf-8", "replace"))
        symbol = fields.get("symbol", [""])[0]
        change = {"add": module.add, "remove": module.remove}.get(
            fields.get("action", [""])[0])
        if change is None:
            return _json({"ok": False, "error": "알 수 없는 요청입니다"}, 400)
        refused = await run_in_threadpool(change, symbol)
        return _json({"ok": False, "error": refused}, 400) if refused else _json({"ok": True})

    @app.post("/api/watchlist")
    async def api_watchlist_change(request: Request):
        return await _change(request, watchlist)

    @app.post("/api/basket")
    async def api_basket_change(request: Request):
        return await _change(request, basket)

    # ------------------------------------------------------------------ signal board
    @app.get("/api/signals")
    async def api_signals():
        def run():
            picked = [("바구니", c) for c in (basket.load() or [])]
            picked += [("관심", c) for c in (watchlist.load() or [])]
            seen, rows, at = set(), [], now()
            for source, symbol in picked:
                if symbol in seen:
                    continue
                seen.add(symbol)
                if len(rows) >= tossview.MAX_SYMBOLS:
                    break
                days = view.candles(client(), symbol)
                reading = None if days is None else signals.compute(
                    market.regular_session_bars(days, at))
                rows.append({"symbol": symbol, "source": source,
                             "name": (stocks.lookup(symbol) or {"name": symbol})["name"],
                             "failed": days is None, "reading": reading})
            counts = {v: sum(1 for r in rows if r["reading"]
                             and r["reading"].get("status") == "ok"
                             and r["reading"]["verdict"] == v) for v in ("강세", "중립", "약세")}
            return _json({"ok": True, "rows": rows, "counts": counts,
                          "warning": signals.WARNING, "cap": tossview.MAX_SYMBOLS,
                          "note": market.session_note(at), "failed": tossview.FAILED})

        return await run_in_threadpool(run)
