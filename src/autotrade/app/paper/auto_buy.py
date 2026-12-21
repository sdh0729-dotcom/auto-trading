"""Opt-in buy rules on the user's paper account: a reservation for the next session and a
golden cross over the basket.

Everything is off until the user switches it on; a missing or broken file means off. The
rules only ever call `Engine.request_buy`, so limits, warnings, the emergency stop and the
protective sells are the engine's own. A buy is valid for one day only. Every order is
written down before it is sent (`auto-orders.txt`), so the live-readiness count can leave
the automatic buys out."""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Callable

import pandas as pd

from autotrade.app import basket as basket_store
from autotrade.app.paper import control, feed
from autotrade.app.paper.auto import RETRY_AFTER, RecordLog, previous_session, stored_closes
from autotrade.app.paper.broker import PaperBroker
from autotrade.app.paper.ledger import client_order_id_for, kst_day
from autotrade.data.store import app_dir

RULES = ("reserve", "golden")
RULE_LABELS = {"reserve": "예약 매수", "golden": "골든크로스", "master": "자동 매수"}
AMOUNT_RANGE = (1_000, 10_000_000)       # the engine's own per-order limit applies too
MAX_QTY = 1_000
MAX_RESERVATIONS = 10
SHORT, LONG = 5, 20
UNREADABLE = "자동 매수 설정 파일(auto-buy.json)을 읽을 수 없어 모두 꺼 두었습니다"
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    master: bool = False
    reserve: bool = False
    golden: bool = False
    amount: int = 50_000
    golden_from: str | None = None          # the first day the golden cross may act on
    reservations: tuple = ()                # {"id", "symbol", "qty", "day"}
    plan: dict | None = None                # {"day", "symbols"}: the day's golden candidates


def default_path() -> Path:
    return app_dir() / "auto-buy.json"


def default_orders_path() -> Path:
    return app_dir() / "auto-orders.txt"


def auto_orders(path: str | Path | None = None) -> set[str]:
    """The client order ids of every automatic buy sent. Raises when the file is there and
    cannot be read: counting those buys as the user's would be wrong."""
    try:
        text = Path(path or default_orders_path()).read_text(encoding="utf-8")
    except FileNotFoundError:
        return set()
    return {line.strip() for line in text.splitlines() if line.strip()}


def check(settings: Settings) -> None:
    low, high = AMOUNT_RANGE
    if type(settings.amount) is not int or not low <= settings.amount <= high:
        raise ValueError(f"1회 매수 금액은 {low:,}~{high:,}원입니다")


def _parse(body) -> Settings:
    switches = {name: body[name] for name in ("master", *RULES)}
    if not all(isinstance(v, bool) for v in switches.values()):
        raise ValueError("switch")
    for r in body["reservations"]:
        date.fromisoformat(r["day"])
        if not (isinstance(r["id"], str) and isinstance(r["symbol"], str)
                and type(r["qty"]) is int and 0 < r["qty"] <= MAX_QTY):
            raise ValueError("reservation")
    if body["golden_from"] is not None:
        date.fromisoformat(body["golden_from"])
    plan = body["plan"]
    if plan is not None:
        date.fromisoformat(plan["day"])
        if not all(isinstance(s, str) for s in plan["symbols"]):
            raise ValueError("plan")
    out = Settings(**switches, amount=body["amount"], golden_from=body["golden_from"],
                   reservations=tuple(dict(r) for r in body["reservations"]), plan=plan)
    check(out)
    return out


def load(path: str | Path) -> tuple[Settings, str | None]:
    """(settings, why the file cannot be used). Anything unusable is everything off."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return Settings(), None
    except OSError:
        return Settings(), UNREADABLE
    try:
        return _parse(json.loads(text)), None
    except Exception:
        return Settings(), UNREADABLE


def save(path: str | Path, settings: Settings) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    body = {**asdict(settings), "reservations": list(settings.reservations)}
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")  # 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def switch_off(path: str | Path | None = None) -> bool:
    """The master switch off (emergency stop, resume). True when it was on."""
    path = Path(path or default_path())
    settings, error = load(path)
    if error or not settings.master:
        return False
    save(path, replace(settings, master=False, golden_from=None))
    return True


def next_open_day(session, now: datetime) -> date:
    """The day of the next session that has not opened yet."""
    day = kst_day(now)
    today = session.for_day(day)
    if today is not None and now < today.open:
        return day
    day += timedelta(days=1)
    while session.for_day(day) is None:
        day += timedelta(days=1)
    return day


def golden_due(closes: pd.Series | None, previous: date) -> bool | None:
    """The 5-day line went over the 20-day line on `previous`. None when the stored bars do
    not reach that day or are too few to tell."""
    if closes is None:
        return None
    closes = closes[closes.index <= pd.Timestamp(previous)].dropna()
    if len(closes) <= LONG or closes.index[-1].date() != previous:
        return None
    gap = closes.rolling(SHORT).mean() - closes.rolling(LONG).mean()
    return bool(gap.iloc[-1] > 1e-9 and gap.iloc[-2] <= 1e-9)


class AutoBuyer:
    def __init__(self, engine, *, path: str | Path | None = None,
                 log_path: str | Path | None = None, orders_path: str | Path | None = None,
                 closes: Callable[[str], pd.Series | None] = stored_closes,
                 basket: Callable[[], list[str] | None] = basket_store.load):
        from autotrade.app.live.broker import TossBroker

        if not isinstance(engine.broker, (PaperBroker, TossBroker)):
            raise TypeError("auto-buy works on the paper or the live broker only")
        self.engine = engine
        self.path = Path(path) if path is not None else default_path()
        self.orders_path = (Path(orders_path) if orders_path is not None
                            else default_orders_path())
        self._log = RecordLog(log_path if log_path is not None
                              else app_dir() / "auto-log.jsonl")
        self._closes, self._basket = closes, basket
        self._lock = threading.RLock()          # a switch-off waits for a running step
        self._retry: dict[str, datetime] = {}
        self._failed: set[str] = set()

    def settings(self) -> tuple[Settings, str | None]:
        return load(self.path)

    def basket(self) -> list[str]:
        return self._basket() or []

    def records(self, n: int) -> list[dict]:
        return [r for r in self._log.latest(500) if r["rule"] in RULE_LABELS][:n]

    def _record(self, symbol: str, rule: str, text: str) -> None:
        self._log.add(self.engine.clock(), symbol, rule, text)

    # ------------------------------------------------------------ switching
    def apply(self, new: Settings) -> None:
        """Save the switches and the amount; reservations and the day's plan stay. A golden
        cross newly on acts from the next session that has not opened yet."""
        check(new)
        with self._lock:
            old, _ = load(self.path)
            since = None
            if new.master and new.golden:
                since = old.golden_from if old.master and old.golden else None
                since = since or next_open_day(self.engine.session,
                                               self.engine.clock()).isoformat()
            save(self.path, replace(old, master=new.master, reserve=new.reserve,
                                    golden=new.golden, amount=new.amount, golden_from=since))

    def switch_off(self) -> bool:
        with self._lock:
            return switch_off(self.path)

    def reserve(self, symbol: str, qty: int) -> str | None:
        """None when reserved, else why not."""
        with self._lock:
            settings, error = load(self.path)
            if error:
                return error
            if symbol not in self.basket():
                return "바구니에 담은 종목만 예약할 수 있습니다"
            if type(qty) is not int or not 0 < qty <= MAX_QTY:
                return f"수량은 1~{MAX_QTY}주입니다"
            if len(settings.reservations) >= MAX_RESERVATIONS:
                return f"예약은 {MAX_RESERVATIONS}건까지입니다"
            day = next_open_day(self.engine.session, self.engine.clock())
            entry = {"id": uuid.uuid4().hex[:12], "symbol": symbol, "qty": qty,
                     "day": day.isoformat()}
            save(self.path, replace(settings,
                                    reservations=(*settings.reservations, entry)))
            return None

    def cancel(self, reservation_id: str) -> None:
        with self._lock:
            settings, error = load(self.path)
            if not error:
                self._drop(settings, reservation_id)

    def _drop(self, settings: Settings, reservation_id: str) -> Settings:
        out = replace(settings, reservations=tuple(
            r for r in settings.reservations if r["id"] != reservation_id))
        save(self.path, out)
        return out

    # ------------------------------------------------------------ the loop
    def step(self) -> None:
        with self._lock:
            try:
                self._step()
            except Exception as e:
                self._error(e)

    def _error(self, e: Exception) -> None:
        sig = f"{type(e).__name__}: {e}"[:200]
        log.warning("auto-buy failed: %s", type(e).__name__)
        if sig in self._failed:
            return
        self._failed.add(sig)
        try:
            self.engine.ledger.append({"type": "incident", "kind": "engine_error",
                                       "detail": f"자동 매수: {sig}"})
        except Exception as again:
            log.warning("auto-buy could not record an incident: %s", type(again).__name__)

    def _step(self) -> None:
        settings, error = load(self.path)
        if error or not self.engine.running:
            return
        if settings.master and control.stop_active():
            switch_off(self.path)
            self._record("", "master", "비상 정지로 자동 매수를 껐습니다. 다시 하려면 직접 켜 주십시오")
            return
        now = self.engine.clock()
        today = kst_day(now)
        for r in settings.reservations:
            if date.fromisoformat(r["day"]) < today:
                self._record(r["symbol"], "reserve",
                             f"{r['day']} 예약 {r['qty']}주가 만료되었습니다(그날 사지 못했습니다)")
                settings = self._drop(settings, r["id"])
        if not settings.master or self.engine.session.phase(now) != "continuous":
            return
        if settings.reserve:
            for r in settings.reservations:
                if r["day"] == today.isoformat() and self._buy(
                        "reserve", r["symbol"], r["qty"], f"reserve-{r['id']}", now):
                    settings = self._drop(settings, r["id"])
        if (settings.golden and settings.golden_from
                and today >= date.fromisoformat(settings.golden_from)):
            self._golden(settings, today, now)

    def _golden(self, settings: Settings, today: date, now: datetime) -> None:
        basket = self._basket()
        if basket is None:
            self._record("", "golden", "바구니 파일을 읽을 수 없어 사지 않았습니다")
            return
        if settings.plan is None or settings.plan["day"] != today.isoformat():
            settings = replace(settings, plan={"day": today.isoformat(),
                                               "symbols": list(basket)})
            save(self.path, settings)
        previous = previous_session(self.engine.session, today)
        for symbol in settings.plan["symbols"]:
            if symbol not in basket:
                continue
            key = f"golden-{symbol}-{today:%Y%m%d}"
            state = self.engine.ledger.state()
            if client_order_id_for(f"auto-buy-{key}") in state.used_tokens:
                continue
            due = golden_due(self._closes(symbol), previous)
            if due is None:
                self._record(symbol, "golden",
                             "저장된 일봉이 직전 거래일까지 없어 판단하지 않았습니다")
                continue
            if not due:
                continue
            if state.held(symbol) or any(o.symbol == symbol for o in state.open_orders()):
                self._record(symbol, "golden", "이미 보유했거나 주문이 있어 사지 않았습니다")
                continue
            try:
                price = feed.prices(self.engine.client.get_prices([symbol]), [symbol])[symbol]
            except Exception as e:                  # a network hiccup: tried again
                log.warning("auto-buy could not read a price: %s", type(e).__name__)
                self._record(symbol, "golden", "현재가를 받지 못해 아직 사지 못했습니다")
                continue
            quantity = self._quantity(symbol, price, settings.amount)
            if quantity < 1:
                self._record(symbol, "golden", "1회 금액으로 1주를 살 수 없어 사지 않았습니다")
                continue
            self._buy("golden", symbol, quantity, key, now)

    def _quantity(self, symbol: str, price: int, amount: int) -> int:
        """The most shares whose cost, as the engine's limits reckon it (slippage and
        commission), stays within `amount`."""
        costs = self.engine._rates
        unit = Decimal(price) + costs.slippage(symbol, Decimal(price))
        quantity = int(amount // unit)
        while quantity and costs.buy_amount(symbol, quantity, unit) > amount:
            quantity -= 1
        return quantity

    def _write_down(self, client_order_id: str) -> None:
        if client_order_id in auto_orders(self.orders_path):
            return
        self.orders_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.orders_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, (client_order_id + "\n").encode("ascii"))
            os.fsync(fd)
        finally:
            os.close(fd)

    def _buy(self, rule: str, symbol: str, quantity: int, key: str, now: datetime) -> bool:
        """True when this buy is done with (sent now or earlier)."""
        token = f"auto-buy-{key}"
        client_order_id = client_order_id_for(token)
        if client_order_id in self.engine.ledger.state().used_tokens:
            return True
        if now < self._retry.get(token, now):
            return False
        self._write_down(client_order_id)             # before it is sent
        result = self.engine.request_buy(symbol, quantity, "MARKET", None, token)
        if result.ok:
            self._retry.pop(token, None)
            self._record(symbol, rule, f"{quantity}주 시장가 매수: {result.message}")
            return True
        self._retry[token] = now + RETRY_AFTER
        self._record(symbol, rule, f"사지 못했습니다: {result.message}")
        return False

    def run(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            self.step()
            try:
                delay = self.engine.interval()
            except Exception as e:
                self._error(e)
                delay = 60
            stop_event.wait(delay)
