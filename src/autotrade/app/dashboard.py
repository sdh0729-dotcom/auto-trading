"""/api/dashboard: how the AI paper accounts are doing, as plain JSON for the React dashboard.
View only: it reads the ledgers and quotes the same way the [AI 모의] page does."""
from __future__ import annotations

from decimal import Decimal
from typing import Callable

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from autotrade.app import ai_web
from autotrade.app.paper.auto import stored_closes
from autotrade.app.paper.ledger import KST, LedgerError, kst_day
from autotrade.app.paper.market import KrSession
from autotrade.bot import account


def _num(value):
    """Decimal -> int when whole, else float; None stays None."""
    if value is None:
        return None
    value = Decimal(value)
    return int(value) if value == value.to_integral_value() else float(value)


def _curve(name: str, session, today, value) -> list[dict]:
    """Daily account value from the first fill; today's point is the live value."""
    try:
        state = account.ledger(name).state()
    except LedgerError:
        return []
    fills = sorted(state.fill_ids.values(), key=lambda f: f[5])
    if not fills:
        return []
    days = [d for d in ai_web._sessions(session, kst_day(fills[0][5]), today) if d < today]
    points = [{"d": d.isoformat(), "v": float(v)}
              for d, v in zip(days, account.values(state, days, stored_closes))]
    if value is not None:
        points.append({"d": today.isoformat(), "v": _num(value)})
    return points


def build(runners: dict, client, session, now) -> dict:
    today = kst_day(now)
    accounts = []
    for name, title in account.ACCOUNTS.items():
        data = ai_web._account(name, runners.get(name), client, session, now)
        summary = data["summary"] or {}
        value = summary.get("value")
        accounts.append({
            "name": name, "title": title, "on": bool(data["settings"].on),
            "broken": data["broken"], "value": _num(value), "cash": _num(summary.get("cash")),
            "rate": _num(summary.get("rate")), "index_rate": _num(summary.get("index_rate")),
            "drawdown": _num(summary.get("drawdown")), "sessions": summary.get("sessions", 0),
            "curve": _curve(name, session, today, value),
            "holdings": [{"symbol": h["symbol"], "name": h["name"], "quantity": h["quantity"],
                          "cost": _num(h["cost"]), "price": _num(h["price"]),
                          "pnl": _num(h["pnl"]), "left": h["left"]}
                         for h in data["holdings"] or []],
            "trades": [{"name": f["name"], "side": f["side"], "quantity": f["quantity"],
                        "price": _num(f["price"]), "at": f["at"].isoformat()
                        if hasattr(f["at"], "isoformat") else str(f["at"])}
                       for f in data["fills"] or []],
            "missed": [[d, t] for d, t in data["missed"]],
        })
    rated = [a for a in accounts if a["rate"] is not None and a["curve"]]
    best = max(rated, key=lambda a: a["rate"]) if rated else None
    return {"ok": True, "start": int(account.START), "judge_after": ai_web.JUDGE_AFTER,
            "asof": now.isoformat(),
            "accounts": accounts,
            "best": None if best is None else {"name": best["name"], "title": best["title"],
                                               "rate": best["rate"]}}


def register(app: FastAPI) -> None:
    @app.get("/api/dashboard")
    async def dashboard(request: Request):
        def run():
            engine = app.state.engine
            session = engine.session if engine is not None else KrSession()
            from datetime import datetime

            now = engine.clock() if engine is not None else datetime.now(KST)
            runners = (app.state.ai or {}) if engine is not None and engine.running else {}
            return build(runners, app.state.client, session, now)

        return JSONResponse(await run_in_threadpool(run),
                            headers={"Cache-Control": "no-store"})
