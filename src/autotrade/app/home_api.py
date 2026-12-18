"""/api/home: the real Toss account (view only) as plain JSON for the React app: the four
figures, the holdings, today's fills and the value history. The same cache and rules as the
old home page: nothing here orders anything."""
from __future__ import annotations

from typing import Callable

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from autotrade.app import history
from autotrade.app.account import LOADING
from autotrade.app.ai_web import _plain

OLD_AFTER_S = 90


def register(app: FastAPI, *, clock: Callable[[], float], real_cards: Callable) -> None:
    @app.get("/api/home")
    async def api_home():
        def run():
            snapshot, reason = app.state.cache.get()
            old = (snapshot is not None
                   and clock() - snapshot.taken_at.timestamp() > OLD_AFTER_S)
            body = {"ok": True, "snapshot": snapshot, "reason": reason, "old": old,
                    "loading": snapshot is None and reason in (None, LOADING),
                    "cards": real_cards(snapshot),
                    "history": [{"d": d.isoformat(), "v": v} for d, v in history.load()]}
            return JSONResponse(_plain(body), headers={"Cache-Control": "no-store"})

        return await run_in_threadpool(run)
