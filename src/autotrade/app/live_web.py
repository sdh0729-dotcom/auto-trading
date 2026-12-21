"""The live app's settings routes (`/api/live/...`), registered only in `--mode live`.

Reads change nothing. Every change that can let real money move needs the PIN (switch on,
limits, exit ratios, lift the emergency stop); switching OFF does not. All of CSRF, login
session and Host checks are `web._guard`'s. Wrong PINs are counted by one `PinGuard`."""
from __future__ import annotations

import logging
import re
from decimal import Decimal
from urllib.parse import parse_qs

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from autotrade.app.live import pin as live_pin
from autotrade.app.live import settings
from autotrade.app.paper import control
from autotrade.app.paper.engine import load_exit_rates
from autotrade.app.paper.limits import LIMIT_KEYS, load_limits

log = logging.getLogger(__name__)
INT_RE = re.compile(r"[0-9]{1,12}")
PERCENT_RE = re.compile(r"[0-9]{1,2}(\.[0-9]{1,2})?")
PIN_MESSAGES = {"wrong": "PIN이 맞지 않습니다", "locked": "PIN을 여러 번 틀려 잠시 잠겼습니다",
                "unset": "PIN이 아직 없습니다. Mac에서 `lab app set-pin --mode live`로 정해 주십시오"}


async def _fields(request: Request) -> dict[str, str]:
    parsed = parse_qs((await request.body()).decode("utf-8", "replace"))
    return {k: v[0] for k, v in parsed.items()}


def register(app: FastAPI) -> None:
    guard = live_pin.PinGuard()

    def refuse(message: str, status: int = 400):
        return JSONResponse({"ok": False, "error": message}, status_code=status)

    def need_pin(fields: dict[str, str]):
        """None when the PIN is right, else the refusing response."""
        res = guard.verify(fields.get("pin", ""))
        return None if res == "ok" else refuse(PIN_MESSAGES[res], 403)

    @app.get("/api/live/settings")
    def read():
        limits = load_limits() if settings_limits_exist() else None
        stop, take, unusable = load_exit_rates()
        state = settings.load_state()
        return {"ok": True, "enabled": state["enabled"],
                "first_order_done": state["first_order_done"], "pin_set": live_pin.has_pin(),
                "pin_locked_for": guard.locked_for(),
                "limits": (None if limits is None or limits.error else
                           {k: getattr(limits, k) for k in LIMIT_KEYS}),
                "limits_error": None if limits is None else limits.error,
                "stop": str(stop * 100), "take": str(take * 100), "rates_error": unusable,
                "stopped": control.stop_active()}

    def settings_limits_exist() -> bool:
        from autotrade.app.paper.limits import limits_path
        return limits_path().exists()

    @app.post("/api/live/enable")
    async def enable(request: Request):
        fields = await _fields(request)
        bad = need_pin(fields)
        if bad is not None:
            return bad
        settings.set_enabled(True)
        return {"ok": True}

    @app.post("/api/live/disable")
    async def disable(request: Request):
        await _fields(request)
        settings.set_enabled(False)
        return {"ok": True}

    @app.post("/api/live/limits")
    async def limits(request: Request):
        fields = await _fields(request)
        bad = need_pin(fields)
        if bad is not None:
            return bad
        values = {}
        for k in LIMIT_KEYS:
            text = fields.get(k, "").replace(",", "")
            if not INT_RE.fullmatch(text) or int(text) <= 0:
                return refuse("한도는 모두 0보다 큰 정수로 넣어 주십시오")
            values[k] = int(text)
        try:
            await run_in_threadpool(settings.write_limits, values)
        except ValueError as e:
            return refuse(str(e))
        return {"ok": True}

    @app.post("/api/live/rates")
    async def rates(request: Request):
        fields = await _fields(request)
        bad = need_pin(fields)
        if bad is not None:
            return bad
        engine = app.state.engine
        if engine is None:
            return refuse("실전 엔진이 없어 설정을 바꾸지 않았습니다", 409)
        s, t = fields.get("stop", ""), fields.get("take", "")
        if not (PERCENT_RE.fullmatch(s) and PERCENT_RE.fullmatch(t)):
            return refuse("손절 비율은 1~10%, 익절 비율은 2~30% 사이의 숫자로 넣어 주십시오")
        try:
            await run_in_threadpool(engine.set_exit_rates, Decimal(s) / 100, Decimal(t) / 100)
        except ValueError as e:
            return refuse(str(e))
        return {"ok": True}

    @app.post("/api/live/resume")
    async def resume(request: Request):
        """Lift the live emergency stop (PIN)."""
        fields = await _fields(request)
        bad = need_pin(fields)
        if bad is not None:
            return bad
        control.release_stop()
        return {"ok": True}
