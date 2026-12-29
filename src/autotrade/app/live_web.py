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

from autotrade.app.live import mirror as ai_mirror
from autotrade.app.live import pin as live_pin
from autotrade.app.live import settings
from autotrade.app.paper import control
from autotrade.app.paper.engine import load_exit_rates
from autotrade.toss.auth import TossApiError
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
    if getattr(app.state, "pin_guard", None) is None:
        app.state.pin_guard = live_pin.PinGuard()
    guard = app.state.pin_guard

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

    @app.get("/api/live/health")
    def health():
        """One look at whether the live side is working: the sync with Toss, orders whose
        answer never came, the stop flag, the AI follower. Reads only."""
        engine = getattr(app.state, "engine", None)
        out: dict = {"ok": True, "engine": engine is not None, "stopped": control.stop_active(),
                     "problems": []}
        if engine is None:
            out["problems"].append("실전 엔진이 없습니다")
            return out
        syncer = engine.syncer
        out["fresh"] = syncer.fresh()
        out["sync_problem"] = getattr(syncer, "problem", None)
        last = getattr(syncer, "last_ok", None)
        out["last_ok"] = last.isoformat() if last else None
        link = getattr(engine, "link", None)
        waiting = {}
        for kind in ("orders", "protections"):
            for state in ("unknown", "sending"):
                waiting[f"{kind}_{state}"] = len(link.find(kind, state=state)) if link else 0
        out["waiting"] = waiting
        if out["sync_problem"]:
            out["problems"].append(f"토스 동기화 문제: {out['sync_problem']}")
        elif not out["fresh"]:
            out["problems"].append("토스 동기화가 오래됐습니다")
        if waiting["orders_unknown"] or waiting["protections_unknown"]:
            out["problems"].append("응답을 못 받은 주문이 있습니다")
        if out["stopped"]:
            out["problems"].append("비상 정지가 켜져 있습니다")
        m = getattr(app.state, "mirror", None)
        if m is not None:
            current, why = m.settings()
            out["mirror"] = {"error": why, "cursors": dict(getattr(current, "cursors", {}) or {}),
                             "modes": dict(current.modes)}
            if why:
                out["problems"].append(f"AI 따라하기 설정 문제: {why}")
        return out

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

    @app.get("/api/live/mirror")
    async def mirror_read():
        m = getattr(app.state, "mirror", None)
        if m is None:
            return {"ok": True, "available": False, "accounts": {}, "holdings": [], "records": [],
                    "error": "실전 엔진이 없어 AI 따라하기를 쓸 수 없습니다"}
        current, why = m.settings()
        return {"ok": True, "available": True, "error": why,
                "live_trading_on": settings.load_state()["enabled"],
                "accounts": {a: {"mode": current.modes.get(a, "off")}
                             for a in ai_mirror.MIRRORED},
                "holdings": [{"symbol": sym, "owners": list(current.owners.get(sym, ())),
                              "qty": qty} for sym, qty in sorted(current.qty.items())],
                "records": await run_in_threadpool(m.records, 30)}

    @app.post("/api/live/mirror")
    async def mirror_set(request: Request):
        """One AI account's follow mode. Only `live` can move real money: it needs the PIN and
        is refused during the emergency stop. `watch` and `off` need nothing."""
        fields = await _fields(request)
        m = getattr(app.state, "mirror", None)
        if m is None:
            return refuse("실전 엔진이 없어 AI 따라하기를 바꾸지 않았습니다", 409)
        account, mode = fields.get("account", ""), fields.get("mode", "")
        if account not in ai_mirror.MIRRORED or mode not in ai_mirror.MODES:
            return refuse("따라 할 수 없는 계좌이거나 모르는 모드입니다")
        if mode == "live":
            bad = need_pin(fields)
            if bad is not None:
                return bad
            if control.stop_active():
                return refuse("비상 정지 중에는 실제 주문으로 켤 수 없습니다. Mac에서 해제한 뒤 "
                              "켜 주십시오", 409)
        try:
            await run_in_threadpool(m.apply, account, mode)
        except (ValueError, OSError) as e:           # a file that cannot be read is never written over
            return refuse(str(e), 409)
        note = None
        if mode == "live" and not settings.load_state()["enabled"]:
            note = "실전 매매 스위치가 꺼져 있어 주문은 그 스위치를 켠 뒤부터 나갑니다"
        return {"ok": True, "note": note}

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

    @app.get("/api/live/adoptable")
    async def adoptable():
        engine = app.state.engine
        if engine is None:
            return {"ok": True, "items": [], "note": "실전 엔진이 없습니다"}
        try:
            items = await run_in_threadpool(engine.syncer.adoptable)
        except Exception as e:                       # Toss unreachable: show nothing, not a guess
            log.warning("adoptable failed: %s", type(e).__name__)
            return {"ok": True, "items": [], "note": "토스 보유 종목을 읽지 못했습니다"}
        return {"ok": True, "note": None,
                "items": [{"symbol": h["symbol"], "name": h["name"], "quantity": h["quantity"],
                           "avg_price": str(h["avg_price"])} for h in items]}

    @app.post("/api/live/adopt")
    async def adopt(request: Request):
        """Take shares bought in the Toss app into the ledger (PIN). From then on the engine
        registers its stop/take protection on Toss for them and the auto-sell rules see them,
        so live trading must be on and the last look at Toss fresh."""
        fields = await _fields(request)
        bad = need_pin(fields)
        if bad is not None:
            return bad
        engine = app.state.engine
        if engine is None:
            return refuse("실전 엔진이 없어 가져오지 않았습니다", 409)
        if not settings.load_state()["enabled"]:
            return refuse("실전이 꺼져 있습니다. 실전 설정에서 켠 뒤 가져와 주십시오", 409)
        if not engine.syncer.fresh():
            return refuse("토스 상태를 방금 확인하지 못했습니다. 잠시 뒤 다시 해 주십시오", 409)
        symbol = fields.get("symbol", "")
        if not re.fullmatch(r"[0-9A-Z]{1,12}", symbol):
            return refuse("종목이 올바르지 않습니다")
        try:
            await run_in_threadpool(engine.syncer.adopt, symbol)
        except ValueError as e:
            return refuse(str(e), 409)
        return {"ok": True}

    @app.get("/api/live/reducible")
    async def reducible():
        engine = app.state.engine
        if engine is None:
            return {"ok": True, "items": [], "note": "실전 엔진이 없습니다"}
        try:
            items = await run_in_threadpool(engine.syncer.reducible)
        except Exception as e:
            log.warning("reducible failed: %s", type(e).__name__)
            return {"ok": True, "items": [], "note": "토스 보유 종목을 읽지 못했습니다"}
        return {"ok": True, "note": None, "items": items}

    @app.post("/api/live/reduce")
    async def reduce(request: Request):
        """Take shares the user sold in the Toss app out of the ledger (PIN)."""
        fields = await _fields(request)
        bad = need_pin(fields)
        if bad is not None:
            return bad
        engine = app.state.engine
        if engine is None:
            return refuse("실전 엔진이 없어 반영하지 않았습니다", 409)
        symbol = fields.get("symbol", "")
        if not re.fullmatch(r"[0-9A-Z]{1,12}", symbol):
            return refuse("종목이 올바르지 않습니다")
        try:
            await run_in_threadpool(engine.syncer.reduce, symbol)
        except ValueError as e:
            return refuse(str(e), 409)
        return {"ok": True}

    def us_of():
        engine = app.state.engine
        return getattr(engine, "us", None) if engine is not None else None

    @app.get("/api/live/us")
    async def us_view():
        us = us_of()
        if us is None:
            return {"ok": True, "items": [], "note": "실전 엔진이 없습니다"}
        stop, take, _ = load_exit_rates()
        try:
            items = await run_in_threadpool(us.view, stop, take)
        except Exception as e:                       # Toss unreachable or a broken record file
            log.warning("us view failed: %s", type(e).__name__)
            return {"ok": True, "items": [], "note": "해외 보유 종목을 읽지 못했습니다"}
        return {"ok": True, "note": None, "items": items,
                "stop": str(stop * 100), "take": str(take * 100)}

    @app.post("/api/live/us/protect")
    async def us_protect(request: Request):
        """Put a take-profit / stop OCO on one US holding (PIN; live on; fresh sync not needed:
        Toss is the source of truth for these shares)."""
        fields = await _fields(request)
        bad = need_pin(fields)
        if bad is not None:
            return bad
        us = us_of()
        if us is None:
            return refuse("실전 엔진이 없어 보호를 걸지 않았습니다", 409)
        if not settings.load_state()["enabled"]:
            return refuse("실전이 꺼져 있습니다. 실전 설정에서 켠 뒤 걸어 주십시오", 409)
        symbol = fields.get("symbol", "")
        if not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,9}", symbol):
            return refuse("종목이 올바르지 않습니다")
        stop, take, unusable = load_exit_rates()
        if unusable:
            return refuse(unusable, 409)
        try:
            await run_in_threadpool(us.protect, symbol, stop, take)
        except ValueError as e:
            return refuse(str(e), 409)
        return {"ok": True}

    @app.post("/api/live/us/cancel")
    async def us_cancel(request: Request):
        fields = await _fields(request)
        bad = need_pin(fields)
        if bad is not None:
            return bad
        us = us_of()
        if us is None:
            return refuse("실전 엔진이 없습니다", 409)
        symbol = fields.get("symbol", "")
        if not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,9}", symbol):
            return refuse("종목이 올바르지 않습니다")
        try:
            await run_in_threadpool(us.cancel, symbol)
        except ValueError as e:
            return refuse(str(e), 409)
        except TossApiError as e:
            return refuse(f"토스가 보호 주문 취소를 받지 않았습니다 ({e.status} {e.code}). "
                          "토스 앱에서 확인해 주십시오", 502)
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
