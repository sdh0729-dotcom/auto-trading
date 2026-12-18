"""The [AI 모의] tab: what the AI paper account holds and did, and its on / off switch. No
orders are taken here."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, is_dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Callable

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse

from autotrade.app import stocks
from autotrade.app.paper import control, feed
from autotrade.app.paper.auto import RecordLog, holding_due, lots, stored_closes
from autotrade.app.paper.ledger import KST, LedgerError, kst_day
from autotrade.app.paper.market import KrSession
from autotrade.bot import account, paths, trader, trader3
from autotrade.data.store import load_bars

INDEX = "069500"
JUDGE_AFTER = 60                    # sessions before the figures mean anything
RECORDS_SHOWN, FILLS_SHOWN = 60, 30
NOT_RUNNING = "AI 계좌 실행기가 없어 바꾸지 않았습니다(앱의 매매 엔진이 실행 중이어야 합니다)"
log = logging.getLogger(__name__)


def _name(symbol: str) -> str:
    stock = stocks.lookup(symbol)
    return stock["name"] if stock else symbol


def _sessions(session, first: date, last: date) -> list[date]:
    days, day = [], first
    while day <= last:
        if session.for_day(day) is not None:
            days.append(day)
        day += timedelta(days=1)
    return days


def _index_open(day: date) -> Decimal | None:
    bars = load_bars("kr", INDEX)
    if bars is None:
        return None
    got = bars[bars.index.date == day]
    return Decimal(str(float(got["open"].iloc[0]))) if len(got) else None


def _ranking() -> dict | None:
    """The newest stored score."""
    try:
        return json.loads(sorted(paths.scores_dir().glob("*.json"))[-1]
                          .read_text(encoding="utf-8"))
    except (IndexError, OSError, ValueError):
        return None


def _pick() -> dict | None:
    """Claude's newest stored choice, with the names."""
    try:
        body = json.loads(sorted(paths.picks_dir().glob("*.json"))[-1]
                          .read_text(encoding="utf-8"))
        return {"asof": body["asof"], "model": body["model"],
                "picked_at": body["picked_at"][:16].replace("T", " "),
                "dropped": list(body["dropped"]),
                **{key: [{"symbol": r["symbol"], "name": _name(r["symbol"]),
                          "reason": r["reason"]} for r in body[key]]
                   for key in ("buys", "skips")}}
    except (IndexError, OSError, ValueError, KeyError, TypeError):
        return None


def _plan() -> dict | None:
    """AI-3's newest stored plan (what Claude proposed, what the code kept or turned down),
    read as a file: the app never imports the planner."""
    try:
        found = sorted(p for p in paths.plans_dir().glob("*.json"))
        body = json.loads(found[-1].read_text(encoding="utf-8"))

        def rows(items: list) -> list[dict]:
            return [{**r, "name": _name(r["symbol"])} for r in items]

        return {"asof": body["asof"], "model": body["model"],
                "planned_at": body["planned_at"][:16].replace("T", " "),
                "cost": body.get("cost_usd"), "market_data": bool(body.get("market_data")),
                "inputs": dict(body.get("inputs") or {}),
                "orders": rows(body["orders"]), "holds": rows(body["holds"]),
                "rejected": list(body["rejected"]),
                "reply": json.dumps(body.get("reply"), ensure_ascii=False, indent=1),
                "note": (body.get("reply") or {}).get("note")
                if isinstance(body.get("reply"), dict) else None}
    except (IndexError, OSError, ValueError, KeyError, TypeError):
        return None


def view(runners: dict, client, session, now) -> dict:
    return {"accounts": [{"name": name, "title": title,
                          **_account(name, runners.get(name), client, session, now)}
                         for name, title in account.ACCOUNTS.items()],
            "ranking": _ranking(), "pick": _pick(), "plan": _plan(), "start": account.START,
            "judge_after": JUDGE_AFTER}


def _account(name: str, runner, client, session, now) -> dict:
    settings, error = account.load(name)
    today = kst_day(now)
    records = [{**r, "name": _name(r["symbol"]) if r["symbol"] else "전체"}
               for r in RecordLog(account.root(name) / "log.jsonl").latest(RECORDS_SHOWN)]
    out = {"settings": settings, "error": error, "ready": runner is not None,
           "records": records, "summary": None, "holdings": None,
           "fills": None, "broken": None,
           "missed": sorted(((d, t) for d, t in settings.days.items()
                             if t.startswith("놓침")), reverse=True)}
    try:
        state = account.ledger(name).state()
    except LedgerError as e:
        out["broken"] = f"AI 장부를 읽을 수 없습니다: {e}"
        return out
    held = sorted(state.positions)
    quotes: dict[str, int] = {}
    wanted = [*held, INDEX]
    if client is not None and (held or state.fill_ids):
        try:
            quotes = feed.prices(client.get_prices(wanted), wanted)
        except Exception as e:
            log.info("AI page prices unavailable: %s", type(e).__name__)
    value = (None if set(held) - set(quotes) else
             state.cash + sum((state.positions[s].qty * quotes[s] for s in held), Decimal(0)))
    fills = sorted(state.fill_ids.values(), key=lambda f: f[5])
    count, fall, index_rate = 0, None, None
    if fills:
        first = kst_day(fills[0][5])
        days = _sessions(session, first, today)
        count = len(days)
        if value is not None:
            import pandas as pd

            past = account.values(state, [d for d in days if d < today], stored_closes)
            series = pd.concat([pd.Series([float(account.START)]), past.reset_index(drop=True),
                                pd.Series([float(value)])], ignore_index=True)
            fall = Decimal(str(account.drawdown(series)))
        opened = _index_open(first)
        if opened and INDEX in quotes:
            index_rate = Decimal(quotes[INDEX]) / opened - 1
    out["summary"] = {"value": value, "cash": state.cash,
                      "rate": None if value is None else value / account.START - 1,
                      "index_rate": index_rate, "drawdown": fall, "sessions": count}
    opened_lots = lots(state)
    holdings = []
    for symbol in held:
        position = state.positions[symbol]
        bought = opened_lots[symbol][1] if symbol in opened_lots else None
        left = None
        if bought is not None:
            passed = len(_sessions(session, bought + timedelta(days=1), today))
            hold = trader3.MAX_HOLD if name == trader3.NAME else trader.HOLD_DAYS
            left = 0 if holding_due(session, bought, today, hold) else hold - passed
        quote = quotes.get(symbol)
        holdings.append({"symbol": symbol, "name": _name(symbol), "quantity": position.qty,
                         "cost": position.cost, "price": quote, "bought": bought, "left": left,
                         "pnl": None if quote is None else position.qty * quote - position.cost})
    out["holdings"] = holdings
    out["fills"] = [{"name": _name(state.orders[f[0]].symbol), "side": state.orders[f[0]].side,
                     "quantity": f[1], "price": f[2], "at": f[5]}
                    for f in reversed(fills[-FILLS_SHOWN:])]
    return out


def _plain(value):
    """JSON-safe copy: Decimal -> number, date/datetime -> text, dataclass -> dict."""
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "__dict__"):          # a plain record object
        return {k: _plain(v) for k, v in vars(value).items() if not k.startswith("_")}
    return str(value)


def api_view(runners: dict, client, session, now, stop) -> dict:
    """The [AI 모의] page's data for the React app: the same facts, no new rules."""
    data = view(runners, client, session, now)
    accounts = []
    for a in data["accounts"]:
        s = a["settings"]
        accounts.append({
            "name": a["name"], "title": a["title"], "on": s.on, "from_day": s.from_day,
            "tripped": s.tripped, "error": a["error"], "broken": a["broken"],
            "ready": a["ready"], "summary": _plain(a["summary"]),
            "holdings": _plain(a["holdings"]), "fills": _plain(a["fills"]),
            "records": [{"at": r["at"].isoformat(), "name": r["name"], "text": r["text"]}
                        for r in a["records"]],
            "missed": [[d, t] for d, t in a["missed"]]})
    return _plain({"ok": True, "accounts": accounts, "ranking": data["ranking"],
                   "pick": data["pick"], "plan": data["plan"], "start": account.START,
                   "judge_after": JUDGE_AFTER, "stop": stop})


def register(app: FastAPI, page: Callable) -> None:
    def render(request: Request, status: int = 200, error: str | None = None):
        engine = app.state.engine
        session = engine.session if engine is not None else KrSession()
        now = engine.clock() if engine is not None else _now()
        runners = (app.state.ai or {}) if engine is not None and engine.running else {}
        return page(request, "ai.html", status, tab="home", logged_in=True,
                    stop=control.stop_info(), error=error,
                    ai=view(runners, app.state.client, session, now))

    def _now():
        from datetime import datetime

        return datetime.now(KST)

    @app.get("/ai")
    def ai_home(request: Request):
        return render(request)

    def do_switch(action: str, name: str) -> tuple[int, str | None]:
        """(status, why not): 200 done; the one place that flips an AI account."""
        runners, engine = app.state.ai, app.state.engine
        if not runners or engine is None or not engine.running:
            return 409, NOT_RUNNING
        if action not in ("on", "off") or name not in account.ACCOUNTS:
            return 400, "알 수 없는 요청입니다"
        runner = runners.get(name)
        if runner is None:
            return 409, NOT_RUNNING
        why = runner.switch(action == "on")
        return (409, why) if why is not None else (200, None)

    async def _fields(request: Request) -> tuple[str, str]:
        from urllib.parse import parse_qs

        fields = parse_qs((await request.body()).decode("utf-8", "replace"))
        return fields.get("action", [""])[0], fields.get("account", [""])[0]

    @app.post("/ai/switch")
    async def switch(request: Request):
        action, name = await _fields(request)

        def run():
            status, why = do_switch(action, name)
            if why is not None:
                return render(request, status, why)
            return RedirectResponse("/ai", status_code=303)

        return await run_in_threadpool(run)

    @app.get("/api/ai")
    async def api_ai(request: Request):
        def run():
            engine = app.state.engine
            session = engine.session if engine is not None else KrSession()
            now = engine.clock() if engine is not None else _now()
            runners = (app.state.ai or {}) if engine is not None and engine.running else {}
            return api_view(runners, app.state.client, session, now, control.stop_info())

        return JSONResponse(await run_in_threadpool(run), headers={"Cache-Control": "no-store"})

    @app.post("/api/ai/switch")
    async def api_switch(request: Request):
        # the guard has already checked: same origin, form body, the session's csrf token
        action, name = await _fields(request)
        status, why = await run_in_threadpool(do_switch, action, name)
        body = {"ok": True} if why is None else {"ok": False, "error": why}
        return JSONResponse(body, status_code=status)
