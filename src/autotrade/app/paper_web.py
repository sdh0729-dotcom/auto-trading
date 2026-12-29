"""The paper trading pages: `/paper`, `/orders`, `/auto`.

They show the paper ledger only (the real account is never read here) and change nothing on
GET. Request safety:
- an order (also a "sell now", and the cancel of a protective sell) is first reviewed: the
  server keeps what was shown under a new one-time token; `POST /orders/confirm` takes only
  that token, sends exactly what was reviewed (the same quantity and stop / take ratios, or
  nothing), once, and answers 303 to a result page that is safe to reload. A repeat of the
  confirm (double tap, resubmit, one still running) goes to the same result;
- a review that is unknown (e.g. the app restarted) or older than REVIEW_S sends nothing;
- without a running engine every order form is refused;
- nothing here releases the emergency stop (Mac only: `lab app resume`).
All of CSRF, session and Host checks are `web._guard`'s."""
from __future__ import annotations

import logging
import re
import secrets
import threading
import time
from datetime import datetime
from decimal import Decimal
from typing import Callable
from urllib.parse import parse_qs

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool

from autotrade.app.ai_web import _plain
from autotrade.app import basket as basket_store
from autotrade.app import portfolio, quote, stocks
from autotrade.app.live import pin as live_pin
from autotrade.data.store import app_mode
from autotrade.app.paper import auto as autosell
from autotrade.app.paper import auto_buy, control, feed
from autotrade.app.paper.engine import (NOT_RUNNING, STOP_ALERT_PREFIX,
                                        Result, load_exit_rates)
from autotrade.app.paper.ledger import KST, Ledger, LedgerError, client_order_id_for, kst_day
from autotrade.app.paper.limits import STATUS_LABELS, load_limits
from autotrade.app.paper.market import tick_size, tick_table

REVIEW_S = 300                  # an older confirm page sends nothing
KEPT_REVIEWS, KEPT_RESULTS = 50, 200
EVENTS_SHOWN = 100
STOP_REASON = "앱에서 비상 정지를 켰습니다"
SIDE_LABELS = {"BUY": "매수", "SELL": "매도"}
INCIDENT_LABELS = {"engine_error": "엔진 오류", "unprotected": "보호 없이 방치",
                   "reconcile_mismatch": "장부 불일치", "monitoring_gap": "감시 공백"}
NOT_FOUND = ("주문 결과를 찾을 수 없습니다. 확인 화면이 만료되었거나 앱이 다시 켜졌을 수 "
             "있습니다. 미체결 주문과 보유 종목을 확인한 뒤 다시 해 주십시오")
UNSURE = ("처리 중에 오류가 났습니다. 접수되었을 수 있으니 미체결 주문과 보유 종목에서 "
          "접수 여부를 확인해 주십시오")
STATUS_UNREADABLE = "엔진 상태를 읽을 수 없습니다"
STALE_REVIEW = "확인 화면이 오래되어 보내지 않았습니다. 주문을 다시 확인해 주십시오"
QUANTITY_RE = re.compile(r"[0-9]{1,6}")
PRICE_RE = re.compile(r"[0-9]{1,9}|[0-9]{1,3}(,[0-9]{3}){1,2}")
PERCENT_RE = re.compile(r"[0-9]{1,2}(\.[0-9]{1,2})?")
RECORDS_SHOWN = 100
ORDER_ID_RE = re.compile(r"paper-[0-9]{1,9}")
from autotrade.bot import account as ai_account
log = logging.getLogger(__name__)


PIN_ERRORS = {"wrong": "PIN이 맞지 않습니다", "locked": "PIN을 여러 번 틀려 잠시 잠겼습니다",
              "unset": "PIN이 아직 없습니다. Mac에서 `lab app set-pin --mode live`로 정해 주십시오"}


class Invalid(ValueError):
    """A request that is refused at review; the message is Korean and safe to show."""


async def _fields(request: Request) -> dict[str, str]:
    # the body `web._guard` already read, checked and kept
    parsed = parse_qs((await request.body()).decode("utf-8", "replace"))
    return {key: values[0] for key, values in parsed.items()}


def _keep(store: dict, key: str, value, most: int) -> None:
    """Add to a bounded store, dropping the oldest finished entries."""
    store[key] = value
    for old in [k for k, v in store.items() if v is not None and k != key]:
        if len(store) <= most:
            break
        del store[old]


def _name(symbol: str) -> str:
    stock = stocks.lookup(symbol)
    return stock["name"] if stock else symbol


def _percent(fraction: Decimal) -> str:
    return f"{(fraction * 100).normalize():f}"


def register(app: FastAPI, clock: Callable[[], float]) -> None:
    """Add the paper routes (JSON for the React app). `clock` is the app's (seconds), used for the age of a review."""
    lock = threading.Lock()
    if getattr(app.state, "pin_guard", None) is None:
        app.state.pin_guard = live_pin.PinGuard()
    pin_guard = app.state.pin_guard

    def pin_refusal(fields: dict[str, str]) -> str | None:
        """Live app only: why a change that can start real orders may not go on (PIN)."""
        if app_mode() != "live":
            return None
        res = pin_guard.verify(fields.get("pin", ""))
        return None if res == "ok" else PIN_ERRORS[res]
    reviews: dict[str, dict] = {}                 # token -> what the confirm page showed
    results: dict[str, Result | None] = {}        # handle -> outcome; None while running
    toss = stocks.TossCalls()

    # ------------------------------------------------------------ the engine and the ledger
    def report() -> dict | None:
        """`engine.status()`, or None when there is no engine or it cannot tell."""
        try:
            return None if app.state.engine is None else app.state.engine.status()
        except Exception as e:
            log.error("engine status failed: %s", type(e).__name__)
            return None

    def live():
        """(the running engine, None) or (None, why orders are refused)."""
        engine = app.state.engine
        if engine is not None and engine.running:
            return engine, None
        if engine is not None:
            return None, (report() or {}).get("message") or NOT_RUNNING
        return None, app.state.engine_note or NOT_RUNNING

    def ledger() -> Ledger:
        return app.state.engine.ledger if app.state.engine is not None else Ledger()

    def now() -> datetime:
        return (app.state.engine.clock() if app.state.engine is not None
                else datetime.now(KST))

    def state_or_error():
        try:
            return ledger().state(), None
        except LedgerError as e:
            return None, f"모의 장부를 읽을 수 없습니다: {e}"

    def prices(symbols) -> dict[str, int]:
        """Current prices for display and estimates (read only: the engine is not told)."""
        client, wanted = app.state.client, tuple(sorted(set(symbols)))
        if client is None or not wanted:
            return {}
        got = toss.run({wanted: lambda: feed.prices(client.get_prices(list(wanted)), wanted)})
        return got[wanted] or {}

    def render(request: Request, name: str, status: int = 200, tab: str = "orders",
               **context):
        """A paper page: with the engine's note, alerts, questions and the stop banner."""
        engine, note = live()
        alerts, questions = [], []
        if app.state.engine is not None:
            status_now = report()
            if status_now is None:
                alerts = [STATUS_UNREADABLE]
            else:
                # the stop has its own banner
                alerts = [a for a in status_now["alerts"]
                          if not a.startswith(STOP_ALERT_PREFIX)]
                questions = status_now["questions"] if engine is not None else []
        questions = [{**q, "name": _name(q["symbol"])} for q in questions]
        # the React app: the same handler and the same context, as data (without the form
        # token and the chart pictures)
        data = {k: v for k, v in context.items() if k != "csrf"}
        done = data.get("done")
        if done is not None:                      # a property, so not in the plain copy
            data["done_average"] = done.average_filled_price
        return JSONResponse(
            _plain({"ok": status < 400, "view": name, "live": engine is not None,
                    "note": note, "alerts": alerts, "questions": questions,
                    "stop": control.stop_info(), **data}),
            status_code=status, headers={"Cache-Control": "no-store"})

    def result_redirect(handle: str):
        return RedirectResponse(f"/orders/result/{handle}", status_code=303)

    def finished(result: Result):
        """303 to the result page of an action without a token."""
        handle = f"a-{secrets.token_hex(16)}"
        with lock:
            _keep(results, handle, result, KEPT_RESULTS)
        return result_redirect(handle)

    # ------------------------------------------------------------ the buy rules
    def buy_settings():
        buyer = app.state.buyer
        if buyer is not None:
            return buyer.settings()
        return auto_buy.load(auto_buy.default_path())

    def buy_on() -> bool:
        """A rule can buy right now: never without a running runner."""
        if app.state.buyer is None or live()[0] is None or control.stop_active():
            return False
        s, _ = buy_settings()
        return s.master and (s.golden or (s.reserve and bool(s.reservations)))

    def autobuy_view() -> dict:
        settings, broken = buy_settings()
        buyer = app.state.buyer
        wanted = buyer.basket() if buyer is not None else (basket_store.load() or [])
        records = [{**r, "name": _name(r["symbol"]) if r["symbol"] else "전체",
                    "label": auto_buy.RULE_LABELS.get(r["rule"], r["rule"])}
                   for r in (buyer.records(RECORDS_SHOWN) if buyer is not None else [])]
        return {"settings": settings, "error": broken, "records": records,
                "basket": [{"symbol": s, "name": _name(s)} for s in wanted],
                "reservations": [{**r, "name": _name(r["symbol"])}
                                 for r in settings.reservations],
                "ready": buyer is not None}

    def switch_buying_off() -> None:
        # The AI accounts are paper accounts shared by both apps: only the paper app's stop
        # switches them off (a stop of the real-money app must not end the paper study).
        for name in (ai_account.ACCOUNTS if app_mode() != "live" else ()):
            try:
                runner = (getattr(app.state, "ai", None) or {}).get(name)
                if runner is not None:
                    runner.switch_off()
                else:
                    ai_account.switch_off(name)
            except Exception as e:      # the stop is on; the runner switches off on its own
                log.error("could not switch an AI account off: %s", type(e).__name__)
        try:
            if app.state.buyer is not None:
                app.state.buyer.switch_off()
            else:
                auto_buy.switch_off()
        except Exception as e:          # the stop is on; the runner switches off on its own
            log.error("could not switch auto-buy off: %s", type(e).__name__)

    # ------------------------------------------------------------ the sell rules
    def auto_settings():
        """(settings, why the file cannot be used); the same file with or without a runner."""
        seller = app.state.auto
        if seller is not None:
            return seller.settings()
        return autosell.load(autosell.default_path())

    def auto_on(state) -> set[str]:
        """The holdings a rule can sell right now: none without a running runner."""
        if app.state.auto is None or live()[0] is None:
            return set()
        settings, _ = auto_settings()
        if not settings.master or not any(getattr(settings, r) for r in autosell.RULES):
            return set()
        held = autosell.lots(state)
        return {s for s, lot in settings.symbols.items() if s in held and held[s][0] == lot}

    def autosell_view(state) -> dict:
        settings, broken = auto_settings()
        held = {} if state is None else autosell.lots(state)
        holdings = None if state is None else [
            {"symbol": s, "name": _name(s),
             "on": s in held and settings.symbols.get(s) == held[s][0]}
            for s in sorted(state.positions)]
        seller = app.state.auto
        records = [{**r, "name": _name(r["symbol"]),
                    "label": autosell.RULE_LABELS.get(r["rule"], r["rule"])}
                   for r in (seller.records(RECORDS_SHOWN) if seller is not None else [])]
        return {"settings": settings, "error": broken, "holdings": holdings,
                "records": records,
                "ready": seller is not None}

    # ------------------------------------------------------------ views of the ledger
    def pending_view(state) -> list[dict]:
        return [{"id": o.id, "name": _name(o.symbol), "symbol": o.symbol, "side": o.side,
                 "remaining": o.remaining, "quantity": o.quantity, "price": o.price,
                 "protective": o.client_order_id.startswith("t-")}
                for o in sorted(state.open_orders(), key=lambda o: o.created_at)]

    def holdings_view(state, quotes) -> list[dict]:
        out = []
        for symbol, pos in sorted(state.positions.items()):
            protection = state.active_protection(symbol)
            quote = quotes.get(symbol)
            rates = app.state.engine.cost_rates if app.state.engine is not None else None
            pnl = (None if quote is None or rates is None
                   else rates.sell_net(symbol, pos.qty, Decimal(quote)) - pos.cost)
            out.append({
                "symbol": symbol, "name": _name(symbol), "quantity": pos.qty,
                "auto": symbol in auto_on(state),
                "avg_price": pos.avg_price, "price": quote, "pnl": pnl,
                "pnl_rate": None if pnl is None or not pos.cost else pnl / pos.cost,
                # a manual sell cancels the protection first, so only open sells hold shares
                "sellable": pos.qty - state.open_sell_quantity(symbol),
                "value": None if quote is None else pos.qty * quote,
                "status": pos.status, "label": STATUS_LABELS.get(pos.status),
                "take": protection.first.trigger_price if protection else None,
                "stop": protection.second.trigger_price if protection else None,
                # an unfilled stop's order holds the shares: it is cancelled first
                "can_sell": pos.status not in ("protected", "exiting", "stop_unfilled")})
        return out

    def current_limits():
        """The limits this app is bound by: the live app has none until the user writes them
        (the paper defaults must never apply to real money)."""
        if app_mode() == "live":
            from autotrade.app.live.engine import load_live_limits
            return load_live_limits()
        return load_limits()

    def portfolio_view(state, holdings) -> dict | None:
        """Sector weights and the review of the holdings; None = a price is unknown.
        Sectors are read from the cache file only (no network on a request)."""
        sectors = portfolio.load_sectors()
        data = [{**h, "sector": sectors.get(h["symbol"])} for h in holdings]
        cash = display_cash(state.cash)          # live: the real buying power, not the 1e9 symbol
        result = portfolio.review(data, Decimal(0) if cash is None else cash)
        if result is not None:
            for row in result["rows"]:
                row["name"] = _name(row["symbol"])
            if result["max_stock"]:
                result["max_stock"]["name"] = _name(result["max_stock"]["symbol"])
        return result

    def fills_view(state, today) -> list[dict]:
        out = []
        for order_id, quantity, price, commission, tax, at in state.fill_ids.values():
            if kst_day(at) != today:
                continue
            order = state.orders[order_id]
            out.append({"name": _name(order.symbol), "side": order.side, "at": at,
                        "quantity": quantity, "price": price, "costs": commission + tax})
        return sorted(out, key=lambda f: f["at"], reverse=True)

    cash_cache: dict = {"at": 0.0, "value": None}

    def display_cash(ledger_cash):
        """The cash shown on the pages. Paper: the paper ledger's. Live: the REAL buying power
        from Toss (the live ledger's own cash is a symbolic number that means nothing), or None
        when Toss cannot say."""
        if app_mode() != "live":
            return ledger_cash
        if time.time() - cash_cache["at"] > 15:
            try:
                client = app.state.client
                if client.account_seq is None:
                    from autotrade.app.account import resolve_account_seq
                    client.account_seq = resolve_account_seq(client)
                cash_cache["value"] = Decimal(str(client.get_buying_power("KRW")))
            except Exception as e:
                log.error("live buying power failed: %s", type(e).__name__)
                cash_cache["value"] = None
            cash_cache["at"] = time.time()
        return cash_cache["value"]

    def summary_view(state, quotes, today) -> dict:
        """Value = cash + holdings at the current price. Today's P/L = today's realized net +
        the open positions' unrealized net, as the loss limit counts it. None = unknown."""
        value = state.cash
        unrealized: Decimal | None = Decimal(0)
        rates = app.state.engine.cost_rates if app.state.engine is not None else None
        for symbol, pos in state.positions.items():
            quote = quotes.get(symbol)
            value = None if value is None or quote is None else value + pos.qty * quote
            if unrealized is None or quote is None or rates is None:
                unrealized = None
            else:
                unrealized += rates.sell_net(symbol, pos.qty, Decimal(quote)) - pos.cost
        realized = state.realized.get(today, Decimal(0))
        bought = sum((p.cost for p in state.positions.values()), Decimal(0))
        shown = display_cash(state.cash)
        if app_mode() == "live":          # holdings at their price + the real buying power
            value = None if value is None or shown is None else value - state.cash + shown
        return {"value": value, "cash": shown, "realized": realized, "bought": bought,
                "open_pnl": unrealized,
                "open_rate": None if unrealized is None or not bought else unrealized / bought,
                "pnl": None if unrealized is None else realized + unrealized}

    def usage_view(state, quotes, today, summary) -> dict:
        limits = current_limits()
        if limits.error:
            return {"error": limits.error}
        rates = app.state.engine.cost_rates if app.state.engine is not None else None
        pending: Decimal | None = Decimal(0)
        buys = state.open_orders("BUY")
        for o in buys:
            unit = None if o.price is None else Decimal(o.price)
            if unit is None and rates is not None and o.symbol in quotes:
                quote = Decimal(quotes[o.symbol])
                unit = quote + rates.slippage(o.symbol, quote)
            if pending is None or unit is None or rates is None:
                pending = None
            else:
                pending += rates.buy_amount(o.symbol, o.remaining, unit)
        invested = sum((p.cost for p in state.positions.values()), Decimal(0))
        pnl = summary["pnl"]
        return {"error": None, "limits": limits,
                "invested": None if pending is None else invested + pending,
                "bought": (None if pending is None
                           else state.bought.get(today, Decimal(0)) + pending),
                "positions": len(set(state.positions) | {o.symbol for o in buys}),
                "loss": None if pnl is None else max(Decimal(0), -pnl)}

    # ------------------------------------------------------------ 모의 홈
    def ledger_context() -> dict:
        """What the paper home shows from the ledger (None = could not be read)."""
        state, broken = state_or_error()
        context = {"ledger_error": broken, "summary": None, "holdings": None, "portfolio": None,
                   "pending": None, "fills": None, "usage": None}
        if state is not None:
            today = kst_day(now())
            quotes = prices(set(state.positions) | {o.symbol for o in state.open_orders()})
            summary = summary_view(state, quotes, today)
            holdings = holdings_view(state, quotes)
            context.update(summary=summary, holdings=holdings,
                           portfolio=portfolio_view(state, holdings),
                           pending=pending_view(state), fills=fills_view(state, today),
                           usage=usage_view(state, quotes, today, summary))
        return context

    @app.get("/api/paper")
    async def api_paper():
        """The paper home as JSON for the React app: the same numbers, view only. Orders,
        cancels and the auto rules are not here; they stay on their own pages."""
        def run():
            context = ledger_context()
            engine, note = live()
            alerts, questions = [], []
            if app.state.engine is not None:
                status_now = report()
                if status_now is None:
                    alerts = [STATUS_UNREADABLE]
                else:
                    alerts = [a for a in status_now["alerts"]
                              if not a.startswith(STOP_ALERT_PREFIX)]
                    questions = status_now["questions"] if engine is not None else []
            questions = [{**q, "name": _name(q["symbol"])} for q in questions]
            return JSONResponse(_plain({"ok": True, "live": engine is not None, "note": note,
                                        "alerts": alerts, "questions": questions,
                                        "stop": control.stop_info(), "buying": buy_on(),
                                        **context}),
                                headers={"Cache-Control": "no-store"})

        return await run_in_threadpool(run)

    # ------------------------------------------------------------ emergency stop
    def engage() -> Result:
        result = _engage()
        if control.stop_active():
            switch_buying_off()
        return result

    def _engage() -> Result:
        engine = app.state.engine
        try:
            if engine is not None:
                return engine.emergency_stop(STOP_REASON)
            control.engage_stop(STOP_REASON, now=now())
            return Result(True, "비상 정지를 켜 새 매수를 막았습니다. 이 앱에는 매매 엔진이 없어 "
                          "미체결 매수는 취소하지 못했습니다. 다른 곳에서 실행 중인 엔진의 미체결 "
                          "매수는 체결될 수 있습니다")
        except Exception as e:
            log.error("emergency stop failed: %s", type(e).__name__)
            if control.stop_active():
                return Result(False, "비상 정지는 켰지만 처리 중에 오류가 났습니다. 미체결 매수를 "
                              "확인해 주십시오")
            return Result(False, "비상 정지를 켜지 못했습니다. 다시 눌러 주십시오")

    @app.post("/api/paper/stop")
    async def api_stop(request: Request):
        """The same stop as the button on the old page (the guard checked the csrf token)."""
        result = await run_in_threadpool(engage)
        return JSONResponse({"ok": result.ok, "message": result.message},
                            status_code=200 if result.ok else 500)

    # ------------------------------------------------------------ "지금 팔까요?" — keep
    @app.post("/api/paper/answer")
    async def keep(request: Request):
        symbol = (await _fields(request)).get("symbol", "")
        engine, note = live()
        if engine is None:
            return finished(Result(False, note))
        return finished(await run_in_threadpool(engine.answer_out_of_range, symbol, False, ""))

    # ------------------------------------------------------------ 주문
    AMOUNT_HINTS = (100_000, 500_000, 1_000_000)
    FOUND_SHOWN = 12

    seen_markets: dict[str, tuple[float, dict]] = {}
    MARKET_FRESH_S = 5.0

    def market_view(symbol: str, state) -> dict:
        """Today's market numbers of `symbol` for the order screen, kept a few seconds so a
        refused review or a refresh does not ask Toss again. Each read may fail on its own:
        what was not read is None and shown as unknown."""
        with lock:
            kept = seen_markets.get(symbol)
        if kept is not None and time.monotonic() - kept[0] < MARKET_FRESH_S:
            return dict(kept[1])
        info = read_market(symbol)
        with lock:
            seen_markets[symbol] = (time.monotonic(), info)
            for old in [k for k, (at, _) in seen_markets.items()
                        if time.monotonic() - at >= MARKET_FRESH_S]:
                del seen_markets[old]
        return dict(info)

    def read_market(symbol: str) -> dict:
        client = app.state.client
        calls = {}
        if client is not None:
            calls = {("price", symbol): lambda: feed.prices(client.get_prices([symbol]),
                                                             [symbol]).get(symbol),
                     ("daily", symbol): lambda: client.get_candles(
                         symbol, "1d", count=quote.DAILY_SHOWN),
                     ("minute", symbol): lambda: client.get_candles(
                         symbol, "1m", count=quote.MINUTES_SHOWN),
                     ("limits", symbol): lambda: client.get_price_limits(symbol),
                     ("warnings", symbol): lambda: stocks._read_warnings(client, symbol)}
        got = toss.run(calls) if calls else {}
        price = got.get(("price", symbol))
        info = quote.summarize(got.get(("daily", symbol)), got.get(("minute", symbol)),
                               got.get(("limits", symbol)), price, kst_day(now()))
        info["price"], info["warnings"] = price, got.get(("warnings", symbol))
        return info

    def fee_rate(engine) -> float:
        try:
            return float(engine.cost_rates.commission)
        except Exception:
            return 0.0

    def amount_hints(engine, symbol: str, price: int | None, cash) -> list[dict]:
        """What a few round amounts buy right now (a market buy, slippage and commission
        counted), for a screen without script."""
        if engine is None or price is None:
            return []
        out = []
        for amount in AMOUNT_HINTS:
            if amount > cash:
                continue
            qty = quote.quantity_for(
                lambda n: engine.preview(symbol, "BUY", n, "MARKET", None, price)["total"],
                amount)
            if qty:
                out.append({"amount": amount, "qty": qty})
        return out

    def order_page(request: Request, symbol: str, status: int = 200, error: str | None = None,
                   side: str = "BUY", q: str = "", entered: dict | None = None):
        state, broken = state_or_error()
        stock = stocks.lookup(symbol)
        unknown = bool(symbol) and stock is None
        orderable = stock is not None and not stock["delisted"]
        engine, _ = live()
        context = {"symbol": symbol[:stocks.MAX_QUERY], "stock": stock, "unknown_symbol": unknown,
                   "error": error, "ledger_error": broken,
                   "side": "SELL" if side == "SELL" else "BUY", "q": q[:stocks.MAX_QUERY],
                   "pending": None if state is None else pending_view(state),
                   "market": None, "holding": None, "cash": None, "hints": [], "tick": None,
                   "fee": 0.0, "sellable": 0, "ticks": "",
                   "entered": {k: v for k, v in (entered or {}).items()
                               if k in ("amount", "quantity", "price", "order_type")},
                   "picker": not orderable, "found": None, "held": [], "wanted": []}
        if orderable:
            market = market_view(symbol, state)
            price = market["price"]
            held = None if state is None else state.positions.get(symbol)
            cash = None if state is None else display_cash(state.cash)
            context.update(
                market=market, cash=cash,
                holding=None if held is None else {
                    "qty": held.qty, "avg": held.avg_price,
                    "pnl": None if price is None or engine is None else
                    engine.cost_rates.sell_net(symbol, held.qty, Decimal(price)) - held.cost},
                sellable=0 if held is None or state is None
                else held.qty - state.open_sell_quantity(symbol),
                tick=None if engine is None or not (price or market["prev_close"])
                else tick_size(Decimal(price or market["prev_close"]),
                               engine.broker.product(symbol)),
                fee=fee_rate(engine),
                ticks="" if engine is None else ",".join(
                    f"{upper}:{tick}" if upper is not None
                    else f"max:{tick}" for upper, tick in
                    tick_table(engine.broker.product(symbol))),
                hints=[] if cash is None else amount_hints(engine, symbol, price, cash))
        else:
            if q:
                found = stocks.search(q, FOUND_SHOWN + 1)
                context["found"] = None if found is None else [
                    s for s in found if not s["delisted"]][:FOUND_SHOWN]
            if state is not None:
                context["held"] = [{"symbol": s, "name": _name(s), "qty": p.qty}
                                   for s, p in sorted(state.positions.items())]
            context["wanted"] = [{"symbol": s, "name": _name(s)}
                                 for s in (basket_store.load() or [])]
        return render(request, "order.html", status, **context)

    @app.get("/api/orders")
    def orders(request: Request, symbol: str = "", side: str = "", q: str = ""):
        return order_page(request, symbol.strip().upper(), side=side, q=q.strip())

    def validated(fields: dict[str, str]) -> dict:
        """What the confirm will send: {kind, symbol, side, qty, order_type, price}."""
        kind = fields.get("kind", "")
        symbol = fields.get("symbol", "").upper()
        if kind not in ("order", "sell_now", "answer"):
            raise Invalid("알 수 없는 요청입니다")
        stock = stocks.lookup(symbol)
        if stock is None:
            raise Invalid("종목을 확인할 수 없습니다. 저장된 국내 종목 코드 6자리를 넣어 주십시오")
        if stock["delisted"]:
            raise Invalid("상장폐지된 종목은 주문할 수 없습니다")
        if kind != "order":
            state = ledger().state()
            pos = state.positions.get(symbol)
            if pos is None:
                raise Invalid("팔 보유분이 없습니다")
            if kind == "answer" and pos.status != "out_of_range":
                raise Invalid("답할 질문이 없습니다")
            # the user's own open sells keep their shares
            own = sum(o.remaining for o in state.open_orders("SELL")
                      if o.symbol == symbol and not o.client_order_id.startswith("t-"))
            if pos.qty - own <= 0:
                raise Invalid("보유분 전부에 매도 주문이 걸려 있습니다. 먼저 그 주문을 "
                              "취소해 주십시오")
            return {"kind": kind, "symbol": symbol, "side": "SELL", "qty": pos.qty - own,
                    "order_type": "MARKET", "price": None}
        side, order_type = fields.get("side", ""), fields.get("order_type", "")
        if side not in SIDE_LABELS:
            raise Invalid("매수 또는 매도를 골라 주십시오")
        if order_type not in ("LIMIT", "MARKET"):
            raise Invalid("지정가 또는 시장가를 골라 주십시오")
        raw = fields.get("quantity", "")
        if not QUANTITY_RE.fullmatch(raw) or int(raw) <= 0:
            raise Invalid("수량은 1주 이상의 숫자로 넣어 주십시오")
        qty, price = int(raw), None
        raw = fields.get("price", "")
        if order_type == "LIMIT" and raw:
            if not PRICE_RE.fullmatch(raw) or int(raw.replace(",", "")) <= 0:
                raise Invalid("가격은 원 단위 숫자로 넣어 주십시오")
            price = int(raw.replace(",", ""))
        return {"kind": kind, "symbol": symbol, "side": side, "qty": qty,
                "order_type": order_type, "price": price}

    def with_amount(engine, fields: dict[str, str]) -> tuple[dict[str, str], int | None]:
        """A buy given as an amount (and no quantity): the most shares whose cost,
        commission and slippage included, stays within the amount. Also the price it was
        worked out at, which the review then uses too (it is read only once)."""
        raw = fields.get("amount", "").strip()
        if fields.get("quantity", "").strip() or not raw or fields.get("kind") != "order":
            return fields, None
        if fields.get("side") != "BUY":
            raise Invalid("금액으로는 매수만 할 수 있습니다. 매도는 수량을 넣어 주십시오")
        if not PRICE_RE.fullmatch(raw) or int(raw.replace(",", "")) <= 0:
            raise Invalid("금액은 원 단위 숫자로 넣어 주십시오")
        amount = int(raw.replace(",", ""))
        probe = validated({**fields, "quantity": "1"})
        quote_now = prices([probe["symbol"]]).get(probe["symbol"])
        if probe["order_type"] == "MARKET" and quote_now is None:
            raise Invalid("현재가를 받지 못해 금액을 수량으로 바꿀 수 없습니다. 수량을 넣어 주십시오")
        price = probe["price"] or quote_now
        if price is None:
            raise Invalid("현재가를 받지 못했습니다. 가격을 직접 넣어 주십시오")
        qty = quote.quantity_for(
            lambda n: engine.preview(probe["symbol"], "BUY", n, probe["order_type"],
                                     None if probe["order_type"] == "MARKET" else price,
                                     quote_now)["total"], amount)
        if qty < 1:
            raise Invalid("금액이 1주 값보다 작습니다")
        fixed = {"price": str(price)} if probe["order_type"] == "LIMIT" else {}
        return {**fields, **fixed, "quantity": str(qty)}, quote_now

    def prepare(engine, fields: dict[str, str]) -> tuple[dict, dict, int | None]:
        fields, read = with_amount(engine, fields)
        order = validated(fields)
        symbol = order["symbol"]
        quote = read if read is not None else prices([symbol]).get(symbol)
        if order["order_type"] == "MARKET":
            if quote is None:
                raise Invalid("현재가를 받지 못해 예상 금액을 계산할 수 없습니다. 잠시 뒤 다시 "
                              "시도해 주십시오")
        else:
            if order["price"] is None:
                if quote is None:
                    raise Invalid("현재가를 받지 못했습니다. 가격을 직접 넣어 주십시오")
                order["price"] = quote
            tick = tick_size(Decimal(order["price"]), engine.broker.product(symbol))
            if order["price"] % tick:
                raise Invalid(f"가격이 호가 단위({tick:,}원)에 맞지 않습니다")
        estimate = engine.preview(symbol, order["side"], order["qty"], order["order_type"],
                                  order["price"], quote)
        amount = fields.get("amount", "").strip()
        if (order["side"] == "BUY" and PRICE_RE.fullmatch(amount)
                and estimate["total"] > int(amount.replace(",", ""))):
            raise Invalid(f"예상 필요 금액 {estimate['total']:,}원이 입력한 금액을 넘습니다. "
                          "수량을 줄이거나 수량을 비우고 금액만 넣어 주십시오")
        return order, estimate, quote

    @app.post("/api/orders/review")
    async def review(request: Request):
        fields = await _fields(request)

        def run():
            engine, note = live()
            if engine is None:
                return order_page(request, "", 409)
            try:
                order, estimate, quote = prepare(engine, fields)
                state = engine.ledger.state()
            except Invalid as e:
                return order_page(request, fields.get("symbol", ""), 400, str(e),
                                  side=fields.get("side", ""), entered=fields)
            except LedgerError:
                return order_page(request, "", 409, "모의 장부를 읽을 수 없어 주문을 받을 수 없습니다")
            token = secrets.token_urlsafe(24)
            with lock:
                _keep(reviews, token, {**order, "rates": estimate["rates"], "at": clock()},
                      KEPT_REVIEWS)
            symbol = order["symbol"]
            blocking = any(o.symbol == symbol and o.client_order_id.startswith("t-")
                           for o in state.open_orders("SELL"))
            stop_rate, take_rate = estimate["rates"]
            return render(request, "order_confirm.html", kind="order", token=token,
                          order=order, estimate=estimate, quote=quote, stock_name=_name(symbol),
                          protective_open=order["side"] == "SELL" and blocking,
                          stop_percent=_percent(stop_rate), take_percent=_percent(take_rate))

        return await run_in_threadpool(run)

    def send(engine, order: dict, token: str) -> Result:
        if order["kind"] == "cancel":
            return engine.cancel_order(order["order_id"])
        symbol, qty = order["symbol"], order["qty"]
        if order["kind"] == "answer":
            return engine.answer_out_of_range(symbol, True, token, qty=qty)
        if order["side"] == "BUY":
            return engine.request_buy(symbol, qty, order["order_type"], order["price"], token,
                                      rates=order["rates"])
        return engine.request_sell(symbol, qty, order["order_type"], order["price"], token)

    def confirm_once(token: str, handle: str) -> None:
        """Send the reviewed order of `token`, once. Everything about it happens in this one
        thread, so its outcome is kept even when the browser has gone."""
        with lock:
            if handle in results:
                return                              # sent, or being sent
            order = reviews.pop(token, None)
            if order is None:
                return                              # nothing is sent
            engine, note = live()
            if clock() - order["at"] > REVIEW_S:
                _keep(results, handle, Result(False, STALE_REVIEW), KEPT_RESULTS)
                return
            if engine is None:
                _keep(results, handle, Result(False, note), KEPT_RESULTS)
                return
            _keep(results, handle, None, KEPT_RESULTS)
        try:
            outcome = send(engine, order, token)
        except Exception as e:
            log.error("paper order failed: %s", type(e).__name__)
            outcome = Result(False, UNSURE)
        with lock:
            results[handle] = outcome

    @app.post("/api/orders/confirm")
    async def confirm(request: Request):
        fields = await _fields(request)
        token = fields.get("token", "")
        if app_mode() == "live":                  # every real order needs the PIN
            res = pin_guard.verify(fields.get("pin", ""))
            if res != "ok":
                return JSONResponse({"ok": False, "error": PIN_ERRORS[res]}, status_code=403)
        if not token:
            return finished(Result(False, NOT_FOUND))
        handle = client_order_id_for(token)         # the order's own key: not the token
        await run_in_threadpool(confirm_once, token, handle)
        return result_redirect(handle)

    @app.get("/api/orders/result/{handle}")
    def result(request: Request, handle: str):
        with lock:
            running = handle in results and results[handle] is None
            outcome = results.get(handle)
        state, broken = state_or_error()
        order = None
        if state is not None:
            order_id = state.used_tokens.get(handle)
            if order_id is None and outcome is not None and outcome.order is not None:
                order_id = outcome.order.id
            order = state.orders.get(order_id) if order_id else None
        if outcome is not None:
            ok, text = outcome.ok, outcome.message
        elif running:
            ok, text = True, "처리 중입니다. 잠시 뒤 화면이 자동으로 갱신됩니다"
        elif order is not None:
            ok, text = True, "접수된 주문입니다. 아래는 지금 상태입니다"
        else:
            ok, text = False, NOT_FOUND
        return render(request, "order_confirm.html", kind="result", ok=ok, text=text,
                      refresh=running, done=order, ledger_error=broken,
                      stock_name=_name(order.symbol) if order is not None else None)

    @app.post("/api/orders/cancel")
    async def cancel(request: Request):
        order_id = (await _fields(request)).get("order_id", "")
        if not ORDER_ID_RE.fullmatch(order_id):
            return order_page(request, "", 400, "취소할 주문을 알 수 없습니다")

        def run():
            engine, note = live()
            if engine is None:
                return finished(Result(False, note))
            state, broken = state_or_error()
            if state is None:
                return finished(Result(False, broken))
            o = state.orders.get(order_id)
            if o is None or not o.is_open or not o.client_order_id.startswith("t-"):
                return finished(engine.cancel_order(order_id))
            # a protective sell: cancelling it leaves the shares unprotected, so it is asked
            token = secrets.token_urlsafe(24)
            with lock:
                _keep(reviews, token, {"kind": "cancel", "order_id": o.id, "at": clock()},
                      KEPT_REVIEWS)
            return render(request, "order_confirm.html", kind="cancel", token=token,
                          cancelled=o, stock_name=_name(o.symbol))

        return await run_in_threadpool(run)

    # ------------------------------------------------------------ 자동
    def event_view(event: dict, state) -> dict:
        kind = event["type"]
        order = state.orders.get(event.get("order_id", ""))
        protection = state.protections.get(event.get("protection_id", ""))
        symbol = (event.get("symbol") or (order.symbol if order else None)
                  or (protection.symbol if protection else None))
        parts = []
        if kind == "start":
            title, parts = "모의 장부 시작", [f"{int(event['cash']):,}원"]
        elif kind == "order_created":
            title = f"{SIDE_LABELS.get(event['side'], event['side'])} 주문"
            price = "시장가" if event.get("price") is None else f"{int(event['price']):,}원"
            parts = [f"{event['quantity']}주", price]
        elif kind == "order_fill":
            title = f"{SIDE_LABELS.get(order.side, order.side)} 체결"
            parts = [f"{event['quantity']}주", f"{int(event['price']):,}원"]
        elif kind in ("order_canceled", "order_rejected"):
            title = ("주문 만료" if event.get("reason") == "expired"
                     else "주문 취소" if kind == "order_canceled" else "주문 거절")
        elif kind == "protection_registered":
            title = "보호 매도 등록"
            parts = [f"{event['quantity']}주",
                     f"익절 {event['first']['trigger_price']:,}원",
                     f"손절 {event['second']['trigger_price']:,}원"]
        elif kind == "protection_triggered":
            title = "익절 발동" if event.get("leg") == "first" else "손절 발동"
        elif kind == "protection_canceled":
            title = "보호 매도 해제"
        elif kind == "protection_expired":
            title = "보호 매도 만료"
        elif kind == "position_status":
            title = "보호 상태"
            parts = [STATUS_LABELS.get(event["status"], event["status"])]
        elif kind == "position_adopted":
            title = "앱 밖 매수 반영"
            parts = [f"{event['quantity']}주", f"평균 {int(float(event.get('avg_price') or 0)):,}원"]
        elif kind == "position_reduced":
            title = "앱 밖 매도 반영"
            parts = [f"{event['quantity']}주"]
        elif kind == "incident":
            title = f"사고 기록 · {INCIDENT_LABELS.get(event['kind'], event['kind'])}"
            parts = [_detail(event.get("detail", ""))]
        else:
            title = kind
        return {"title": title, "at": datetime.fromisoformat(event["at"]),
                "name": _name(symbol) if symbol else None, "text": " · ".join(parts)}

    def _detail(detail: str) -> str:
        return re.sub(r"^\[[^\]]*\] ", "", detail)      # the once-only key is internal

    def auto_page(request: Request, status: int = 200, error: str | None = None,
                  saved: bool = False, sell_error: str | None = None,
                  sell_saved: bool = False, buy_error: str | None = None,
                  buy_saved: bool = False):
        engine = app.state.engine
        stop_rate, take_rate, unusable = load_exit_rates(
            engine.settings_path if engine is not None else None)
        # the events first: the state read after them knows every order they name, even
        # when the engine writes in between
        try:
            raw = ledger().events(EVENTS_SHOWN)
        except LedgerError:
            raw = None                  # `state_or_error` says why
        state, broken = state_or_error()
        protections = events = incidents = None
        if state is not None:
            if raw is not None:
                events = [event_view(e, state) for e in raw]
            protections = [{"name": _name(p.symbol), "record": p}
                           for p in state.protections.values() if p.active]
            incidents = [{"label": INCIDENT_LABELS.get(i.kind, i.kind), "at": i.at,
                          "detail": _detail(i.detail)}
                         for i in reversed(state.incidents[-EVENTS_SHOWN:])]
        return render(request, "auto.html", status, tab="auto", error=error, saved=saved,
                      unusable=unusable, stop_percent=_percent(stop_rate),
                      take_percent=_percent(take_rate), limits=current_limits(),
                      ledger_error=broken, protections=protections, events=events,
                      incidents=incidents, autosell=autosell_view(state),
                      sell_error=sell_error, sell_saved=sell_saved,
                      autobuy=autobuy_view(), buy_error=buy_error, buy_saved=buy_saved)

    @app.get("/api/auto")
    def auto(request: Request, saved: str = ""):
        return auto_page(request, saved=saved == "1", sell_saved=saved == "sell",
                         buy_saved=saved == "buy")

    @app.post("/api/auto")
    async def save_ratios(request: Request):
        fields = await _fields(request)

        def run():
            engine, _ = live()
            if engine is None:
                return auto_page(request, 409, "매매 엔진이 없어 설정을 바꾸지 않았습니다")
            why = pin_refusal(fields)
            if why:
                return auto_page(request, 403, why)
            stop_text, take_text = fields.get("stop", ""), fields.get("take", "")
            if not (PERCENT_RE.fullmatch(stop_text) and PERCENT_RE.fullmatch(take_text)):
                return auto_page(request, 400, "손절 비율은 1~10%, 익절 비율은 2~30% 사이의 "
                                 "숫자로 넣어 주십시오")
            try:
                engine.set_exit_rates(Decimal(stop_text) / 100, Decimal(take_text) / 100)
            except ValueError as e:
                return auto_page(request, 400, str(e))
            return RedirectResponse("/auto?saved=1", status_code=303)

        return await run_in_threadpool(run)

    @app.post("/api/auto/sell")
    async def save_sell_rules(request: Request):
        fields = await _fields(request)

        def refused(status: int, why: str):
            return auto_page(request, status, sell_error=why)

        def run():
            engine, _ = live()
            seller = app.state.auto
            if engine is None or seller is None:
                return refused(409, "매매 엔진이 없어 자동 매도 설정을 바꾸지 않았습니다")
            if "master" in fields or any(rule in fields for rule in autosell.RULES):
                why = pin_refusal(fields)            # switching a rule on needs the PIN
                if why:
                    return refused(403, why)
            percent, days = fields.get("trail_percent", ""), fields.get("hold_days", "")
            if not (PERCENT_RE.fullmatch(percent) and days.isascii() and days.isdigit()
                    and len(days) <= 3):
                return refused(400, "비율은 숫자로, 보유 기간은 정수로 넣어 주십시오")
            state, broken = state_or_error()
            if state is None:
                return refused(409, broken)
            held = autosell.lots(state)
            new = autosell.Settings(
                master="master" in fields,
                **{rule: rule in fields for rule in autosell.RULES},
                trail_percent=Decimal(percent), hold_days=int(days),
                symbols={s: lot for s, (lot, _) in held.items() if f"symbol_{s}" in fields})
            try:
                ok, pairs = seller.apply(new, agreed=fields.get("agreed", ""))
            except ValueError as e:
                return refused(400, str(e))
            if ok:
                return RedirectResponse("/auto?saved=sell", status_code=303)
            rows = [{"name": _name(s), "label": autosell.RULE_LABELS[r]} for s, r in pairs]
            hidden = {k: v for k, v in fields.items() if k not in ("csrf", "agreed", "pin")}
            return render(request, "auto_confirm.html", tab="auto", rows=rows, hidden=hidden,
                          agreed=seller.signature(pairs))

        return await run_in_threadpool(run)

    @app.post("/api/auto/buy")
    async def save_buy_rules(request: Request):
        fields = await _fields(request)

        def refused(status: int, why: str):
            return auto_page(request, status, buy_error=why)

        def done():
            return RedirectResponse("/auto?saved=buy", status_code=303)

        def run():
            engine, _ = live()
            buyer = app.state.buyer
            if engine is None or buyer is None:
                return refused(409, "매매 엔진이 없어 자동 매수 설정을 바꾸지 않았습니다")
            action = fields.get("action", "")
            if action == "cancel":
                buyer.cancel(fields.get("id", ""))
                return done()
            if action == "reserve":
                why = pin_refusal(fields)
                if why:
                    return refused(403, why)
                qty = fields.get("quantity", "")
                if not (qty.isascii() and qty.isdigit() and len(qty) <= 4):
                    return refused(400, "수량은 정수로 넣어 주십시오")
                why = buyer.reserve(fields.get("symbol", ""), int(qty))
                return done() if why is None else refused(400, why)
            if action != "save":
                return refused(400, "알 수 없는 요청입니다")
            amount = fields.get("amount", "").replace(",", "")
            if not (amount.isascii() and amount.isdigit() and len(amount) <= 9):
                return refused(400, "1회 매수 금액은 원 단위 정수로 넣어 주십시오")
            if "master" in fields and control.stop_active():
                return refused(409, "비상 정지 중에는 자동 매수를 켤 수 없습니다. Mac에서 "
                               "해제한 뒤 켜 주십시오")
            if "master" in fields or any(rule in fields for rule in auto_buy.RULES):
                why = pin_refusal(fields)
                if why:
                    return refused(403, why)
            if app_mode() == "live" and "master" in fields:   # one auto buy may not exceed the live per-order limit
                limits = current_limits()
                if limits.error or int(amount) > limits.per_order:
                    return refused(400, "1회 매수 금액이 실전 1회 한도를 넘거나 한도가 없습니다. "
                                   "실전 설정에서 한도를 먼저 정해 주십시오")
            try:
                buyer.apply(auto_buy.Settings(
                    master="master" in fields, amount=int(amount),
                    **{rule: rule in fields for rule in auto_buy.RULES}))
            except ValueError as e:
                return refused(400, str(e))
            return done()

        return await run_in_threadpool(run)
