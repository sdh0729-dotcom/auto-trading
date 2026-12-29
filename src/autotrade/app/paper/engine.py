"""The paper trading engine: the one thread that watches prices, fills, protects, replays
missed minutes and reconciles. A held position is never silently left unprotected or
unwatched: every way it can be is either fixed in the next cycle or recorded (an alert for
the app, and an incident in the ledger when it is one of the "오류 0건" kinds).

One engine per data directory: `acquire()` takes `flock` on `data/app/paper/engine.lock`;
a second one raises `EngineBusy` (`매매 엔진이 다른 곳에서 실행 중입니다`) and refuses
orders. All public methods share one re-entrant lock with `step()`.

Each cycle (`step`, every 10 s in continuous trading and the closing auction, 60 s otherwise):
1. reconcile at start, once per KST day and on resuming after a pause longer than
   `RESUME_AFTER`: `mismatches(state)` → `reconcile_mismatch`;
2. the day's price limits for every watched symbol (a position, an open order or an active
   protection), retried every cycle until known; still missing from one minute after the
   open → alert + `engine_error` incident (an unfillable stop is never silent);
3. replay / new 1-minute bars per symbol, oldest first, from the symbol's cursor (the end of
   the last bar checked, persisted in `engine.json`) to the last FINAL minute: a bar counts
   only `BAR_GRACE` after its end, and the auction bars (15:30, 15:31) only from close + 30
   minutes (the non-NXT 15:30 bar may change until 16:00), both in one go, so a revised 15:30
   bar is never sent after 15:31. Older bars are never sent again. Gaps (`monitoring_gap`,
   the cursor then moves past them): a continuous minute missing BEFORE the last returned
   bar (a hole that will not be filled) unless a live price was applied for the symbol in
   that minute (saved in `live_minutes`: a minute without a trade or in a halt, evaluated
   live, counted as `no_trade_minutes`, no incident), a missing minute AFTER it once it is older than
   `GAP_AFTER` (until then it may only be late: the cursor waits before it and live prices
   stay off for the symbol), every missing minute of a STALLED feed (the first missing
   minute after the newest bar is older than `GAP_AFTER` (never judged from the old cursor,
   so a new session's late first bar is waited for), or the same day's outage goes on: live
   prices then take over, so stops and manual sells still work), a `StaleBar`, or a fetch
   failing for `GAP_AFTER`. One incident
   per outage episode per symbol and KST day (`gap_open` in the sidecar; the episode ends
   when a bar is applied); later minutes of the episode only add to the day's coverage;
4. `end_of_day(d)` once every watched symbol's bars of `d` are through and close + 30 min;
5. live prices (one `get_prices` call): recorded as quotes; applied with `on_price` only in
   continuous trading and only for symbols whose bars are up to date (bars before prices).
   A live price at or above a WATCHING take-profit trigger is NOT applied: the take-profit
   then comes from that minute's bar, where a stop touched in the same minute wins (a live
   poll could see the high before a stop that happened earlier in the minute);
6. protection for every position (see `_protect`): OCO for `held − open sells` with the
   buy's stop / take, expiring in 3 months, re-registered when the quantity changes and
   renewed 7 days before expiry; `current=` is always the engine's fetched price (also in
   the auction); out of range → `out_of_range` (보호 없음 + question), retried only when the
   price is back inside; refused → `protection_failed`, retried every cycle (buys stay
   blocked by `check_buy`);
7. `unprotected` incident: a position countable as unprotected for more than 60 s of
   continuous trading (checked before and after step 6, so downtime after a fill counts),
   counted from the latest of `Position.lost_at` (the ledger time its protection situation
   last changed: a protection ended, a flag was set, or the user's own sell closed),
   its last buy fill and the ledger start. Ruling: after an unfilled TRIGGERED stop expires,
   the position is unprotected from that expiry on.

Not incidents (by the definition): `out_of_range`, `stop_unfilled` / expired triggered stops,
`exiting`, shares under the user's own open sell order. Conservative choices are listed in
the Task 5 report.
"""
from __future__ import annotations

import calendar
import json
import fcntl
import hashlib
import logging
import os
import threading
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Callable

from autotrade.app.paper import control, feed
from autotrade.app.paper.broker import BrokerError, PaperBroker, StaleBar
from autotrade.app.paper.coverage import (MINUTE, EngineFile, continuous_minutes,
                                          continuous_seconds, floor_minute)
from autotrade.app.paper.ledger import Ledger, LedgerError, State, TokenReused, kst_day
from autotrade.app.paper.limits import CostRates, Limits, check_buy, load_limits
from autotrade.app.paper.market import (KrSession, can_register, protection_prices,
                                        round_to_tick, tick_size, ticks_below)
from autotrade.app.paper.types import ConditionalRequest, Leg, Order, OrderRequest
from autotrade.data.store import app_dir

log = logging.getLogger(__name__)

BUSY_MESSAGE = "매매 엔진이 다른 곳에서 실행 중입니다"
NOT_RUNNING = "매매 엔진이 실행 중이 아닙니다"
WATCH_NOTE = ("모의 자동 매도는 Mac과 앱이 켜져 있을 때만 감시합니다"
              "(실전의 토스 서버 감시와 다릅니다)")
STOP_NOTE = "손절은 지정가라 급락하면 체결되지 않거나 손실이 더 클 수 있습니다"
STOP_ALERT_PREFIX = "비상 정지 중"       # the pages show the stop as a banner of its own
RATES_CHANGED = "손절·익절 설정이 바뀌어 다시 확인해 주십시오. 주문은 보내지 않았습니다"
QUANTITY_CHANGED = "보유 수량이 바뀌어 다시 확인해 주십시오. 주문은 보내지 않았습니다"

FAST, SLOW = 10, 60                     # seconds between cycles
BAR_GRACE = timedelta(seconds=20)       # a 1-minute bar is final this long after its end
AUCTION_SETTLE = timedelta(minutes=30)  # the non-NXT 15:30 bar may change until 16:00
GAP_AFTER = timedelta(minutes=3)        # failing candle fetches become a gap after this
QUOTE_AGE = timedelta(seconds=60)       # a quote older than this is not used
LIMITS_GRACE = timedelta(minutes=1)     # missing day limits are an incident from open + 1 min
RESUME_AFTER = timedelta(minutes=2)    # a longer pause between cycles: reconcile again
UNPROTECTED_LIMIT = 60                  # seconds of continuous trading
RENEW_DAYS = 7
LIMITS_KEEP_DAYS = 30                   # stored day limits kept for replays
EXPIRE_MONTHS = 3
PAGE, MAX_PAGES = 200, 30
DEFAULT_STOP, DEFAULT_TAKE = Decimal("0.03"), Decimal("0.06")
STOP_RANGE = (Decimal("0.01"), Decimal("0.10"))
TAKE_RANGE = (Decimal("0.02"), Decimal("0.30"))
COUNTABLE = ("unprotected", "partially_protected", "protection_failed")


def _ceil_won(x: Decimal) -> int:
    return int(x.to_integral_value(rounding=ROUND_CEILING))


class EngineBusy(RuntimeError):
    """Another engine holds the engine lock."""


@dataclass(frozen=True)
class Result:
    """What a user request came to. `message` is Korean and safe to show."""
    ok: bool
    message: str
    order: Order | None = None
    code: str | None = None


def lock_path_default() -> Path:
    return app_dir() / "paper" / "engine.lock"


def settings_path_default() -> Path:
    return app_dir() / "settings.json"


def load_exit_rates(path: str | Path | None = None) -> tuple[Decimal, Decimal, str | None]:
    """(stop, take, why the file cannot be used) from `data/app/settings.json`. A missing file
    is the defaults; a file that cannot be used is the defaults too, with the reason: new buys
    are then refused (`request_buy`), never made with ratios the user did not choose."""
    try:
        p = Path(path) if path is not None else settings_path_default()
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or set(raw) != {"stop", "take"} or not all(
                isinstance(v, str) for v in raw.values()):
            raise ValueError("stop and take must both be given as text")
        stop, take = Decimal(raw["stop"]), Decimal(raw["take"])
        _check_rates(stop, take)
    except FileNotFoundError:
        return DEFAULT_STOP, DEFAULT_TAKE, None
    except (OSError, ValueError, ArithmeticError, RuntimeError) as e:
        return (DEFAULT_STOP, DEFAULT_TAKE,
                "손절·익절 설정 파일(settings.json)을 읽을 수 없어 새 매수를 막았습니다. "
                f"자동 탭에서 다시 저장해 주십시오({type(e).__name__})")
    return stop, take, None


def _check_rates(stop: Decimal, take: Decimal) -> None:
    if not stop.is_finite() or not STOP_RANGE[0] <= stop <= STOP_RANGE[1]:
        raise ValueError("손절 비율은 1~10% 사이여야 합니다")
    if not take.is_finite() or not TAKE_RANGE[0] <= take <= TAKE_RANGE[1]:
        raise ValueError("익절 비율은 2~30% 사이여야 합니다")


def add_months(day: date, months: int) -> date:
    m = day.month - 1 + months
    y, m = day.year + m // 12, m % 12 + 1
    return date(y, m, min(day.day, calendar.monthrange(y, m)[1]))


def _stored_name(symbol: str) -> str | None:
    """The stored Korean name of a stock (the same cached list the pages use), or None."""
    from autotrade.app.stocks import lookup
    found = lookup(symbol)
    return found["name"] if found else None


def _labels(codes: list[str]) -> list[str]:
    """Korean labels of warning codes; every code refuses a buy (unknown ones too)."""
    from autotrade.app.stocks import VI_LABEL, WARNING_LABELS
    return list(dict.fromkeys(VI_LABEL if c.startswith("VI_")
                              else WARNING_LABELS.get(c, f"기타 유의사항 ({c})") for c in codes))


def mismatches(state: State) -> list[str]:
    """Ways the ledger's positions, orders and protections disagree (Korean, one per line).
    The ledger refuses most of these on write; this is the start-up / daily cross-check."""
    out: list[str] = []
    active: dict[str, list[str]] = {}
    protective: set[str] = set()
    for p in state.protections.values():
        if not p.active:
            continue
        active.setdefault(p.symbol, []).append(p.id)
        held = state.held(p.symbol)
        if held == 0:
            out.append(f"{p.symbol}: 보유가 없는데 보호 {p.id}가 살아 있습니다")
        elif p.status == "WATCHING" and p.quantity > held:
            out.append(f"{p.symbol}: 보호 {p.id} 수량 {p.quantity}주가 보유 {held}주보다 많습니다")
        if p.status == "ORDERED":
            protective.add(p.order_id or "")
            o = state.orders.get(p.order_id or "")
            if o is None or not o.is_open:
                out.append(f"{p.symbol}: 발동된 보호 {p.id}의 매도 주문이 열려 있지 않습니다")
    for sym, ids in active.items():
        if len(ids) > 1:
            out.append(f"{sym}: 보호가 {len(ids)}개 살아 있습니다({', '.join(ids)})")
    for o in state.open_orders("SELL"):
        if o.client_order_id.startswith("t-") and o.id not in protective:
            out.append(f"{o.symbol}: 보호에서 나온 매도 주문 {o.id}에 발동 기록이 없습니다")
    for sym in sorted({o.symbol for o in state.open_orders("SELL")}):
        if state.open_sell_quantity(sym) > state.held(sym):
            out.append(f"{sym}: 미체결 매도 {state.open_sell_quantity(sym)}주가 "
                       f"보유 {state.held(sym)}주보다 많습니다")
    for sym, pos in state.positions.items():
        if pos.qty <= 0:
            out.append(f"{sym}: 보유 수량이 {pos.qty}주입니다")
    if state.cash < 0:
        out.append(f"모의 현금이 음수입니다({state.cash}원)")
    return out


class Engine:
    LABEL = "모의"                  # what the user's messages call this ledger

    def __init__(self, broker: PaperBroker, ledger: Ledger, client, session: KrSession,
                 clock: Callable[[], datetime], sleep: Callable[[float], object], *,
                 state_path: str | Path | None = None, lock_path: str | Path | None = None,
                 rates: CostRates | None = None, limits_loader=load_limits,
                 settings_path: str | Path | None = None,
                 names: Callable[[str], str | None] | None = None):
        self.broker, self.ledger, self.client, self.session = broker, ledger, client, session
        self.clock, self.sleep = clock, sleep
        self.lock_path = Path(lock_path) if lock_path is not None else lock_path_default()
        self.file = EngineFile(state_path)
        self.settings_path = (Path(settings_path) if settings_path is not None
                              else settings_path_default())
        self._rates = rates or CostRates.from_market(broker.costs.market,
                                                     broker.costs.product_of)
        self._limits_loader = limits_loader
        self._names = names if names is not None else _stored_name
        self._lock = threading.RLock()
        self._fd: int | None = None
        self._busy = False
        self._quotes: dict[str, tuple[int, datetime]] = {}
        self._fail_since: dict[str, datetime] = {}
        self._alerts: dict[str, str] = {}
        self._errors: dict[str, str] = {}
        self._acknowledged: set[str] = set()
        self._reconciled: date | None = None
        self._days: dict = {}
        self._last_step: datetime | None = None
        for sym, day, lo, up in self.file.all_limits():
            try:
                broker.set_price_limits(sym, day, lower=lo, upper=up)
            except ValueError:
                continue
        if self.file.error:
            self._alerts["file"] = self.file.error
        self._snapshot()

    def _name(self, symbol: str) -> str:
        """`이름 (코드)` for the pages; the code alone when no stored name is known."""
        try:
            name = self._names(symbol)
        except Exception:
            name = None
        return f"{name} ({symbol})" if name and name != symbol else symbol

    # --- the engine lock ------------------------------------------------------------------

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            self._busy = True
            raise EngineBusy(BUSY_MESSAGE) from None
        self._fd, self._busy = fd, False

    def release(self) -> None:
        with self._lock:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None

    @property
    def running(self) -> bool:
        return self._fd is not None

    def _refusal(self) -> Result:
        return Result(False, BUSY_MESSAGE if self._busy else NOT_RUNNING, code="engine-busy")

    # --- the loop -------------------------------------------------------------------------

    def interval(self) -> int:
        return FAST if self.session.phase(self.clock()) in ("continuous", "auction") else SLOW

    def run(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            try:
                self.step()
            except EngineBusy:
                return
            except Exception as e:                    # never let the thread die
                with self._lock:
                    self._engine_error("cycle", e)
                    try:                              # the cycle never reached its save
                        self._save()
                    except Exception as save_error:
                        log.warning("paper engine could not save its record: %s",
                                    type(save_error).__name__)
            else:
                with self._lock:
                    self._cleared("cycle")           # a repeat is recorded again
            try:
                delay = self.interval()
            except Exception as e:
                with self._lock:
                    self._engine_error("interval", e)
                delay = SLOW
            try:
                self.sleep(delay)
            except Exception as e:
                with self._lock:
                    self._engine_error("sleep", e)
                stop_event.wait(SLOW)                 # never spin without waiting

    def step(self) -> None:
        with self._lock:
            if not self.running:
                raise EngineBusy(BUSY_MESSAGE if self._busy else NOT_RUNNING)
            self._cycle()

    def _cycle(self) -> None:
        now = self.clock()
        state = self._state()
        if state is None:
            return
        prev = self.file.last_step
        self._reconcile(state, now, prev)
        symbols = self._watched(state)
        for sym in symbols:
            self._guard(f"limits:{sym}", lambda s=sym: self._limits_today(s, now))
        fresh = {sym: self._guard(f"bars:{sym}", lambda s=sym: self._catch_up(s, now, state))
                 for sym in symbols}
        self._guard("close", lambda: self._close_days(now, state, symbols))
        self._guard("prices", lambda: self._live(symbols, fresh))
        self._watch_unprotected(self.ledger.state(), now)
        for sym in sorted(self.ledger.state().positions):
            self._guard(f"protect:{sym}", lambda s=sym: self._protect(s))
        state = self.ledger.state()
        self._watch_unprotected(state, now)
        self.file.drop_cursors(self._watched(state))
        self.file.prune_limits(kst_day(now) - timedelta(days=LIMITS_KEEP_DAYS))
        self.file.step_done(now, in_session=self.session.phase(now) == "continuous")
        self._save()

    def _save(self) -> None:
        self.file.save()
        self._snapshot()

    def _snapshot(self) -> None:
        """What `status()` and `coverage()` read without the engine lock (a cycle may be
        waiting on the network)."""
        self._days = json.loads(json.dumps(self.file.data["days"]))
        self._last_step = self.file.last_step

    def _state(self) -> State | None:
        try:
            state = self.ledger.state()
        except LedgerError as e:
            self._alerts["ledger"] = f"{self.LABEL} 장부를 읽을 수 없어 감시를 멈췄습니다: {e}"
            return None
        self._alerts.pop("ledger", None)
        return state

    def _guard(self, where: str, fn: Callable[[], object]):
        try:
            out = fn()
        except Exception as e:
            self._engine_error(where, e)
            return None
        self._cleared(where)
        return out

    def _cleared(self, where: str) -> None:
        if self._errors.pop(where, None) is not None and not self._errors:
            self._alerts.pop("error", None)

    def _engine_error(self, where: str, e: Exception) -> None:
        sig = f"{type(e).__name__}: {e}"[:300]
        log.warning("paper engine error in %s: %s", where, type(e).__name__)
        self.file.mark_error(self.clock())            # every time: the report reads the days
        if self._errors.get(where) == sig:
            return                                    # the same error again: one incident
        self._errors[where] = sig
        self._alerts["error"] = f"매매 엔진 오류({where}): {sig}"
        self._incident("engine_error", f"{where}: {sig}")

    def _incident(self, kind: str, detail: str, key: str | None = None) -> None:
        """Dated now (never back-dated); `key` makes it once-only across restarts."""
        if key is not None:
            detail = f"[{key}] {detail}"
            try:
                if any(i.detail.startswith(f"[{key}]") for i in self.ledger.state().incidents):
                    return
            except LedgerError:
                pass
        try:
            self.ledger.append({"type": "incident", "kind": kind, "detail": detail})
        except Exception as e:
            self.file.mark_error(self.clock())
            self._alerts[f"incident:{kind}"] = (f"사고 기록({kind})을 장부에 쓰지 못했습니다: "
                                                f"{detail} ({type(e).__name__})")

    @staticmethod
    def _watched(state: State) -> set[str]:
        return (set(state.positions) | {o.symbol for o in state.open_orders()}
                | {p.symbol for p in state.protections.values() if p.active})

    # --- reconcile ------------------------------------------------------------------------

    def _reconcile(self, state: State, now: datetime, prev: datetime | None) -> None:
        """At start, on each new KST day and on resuming after a pause (sleep, a stopped
        app): what changed meanwhile is checked before anything is applied."""
        today = kst_day(now)
        resumed = prev is not None and now - prev > RESUME_AFTER
        if self._reconciled == today and not resumed:
            return
        self._reconciled = today
        for text in mismatches(state):
            self._incident("reconcile_mismatch", text, key=f"reconcile {today} {text}")

    # --- day price limits -----------------------------------------------------------------

    def _ensure_limits(self, symbol: str, day: date) -> bool:
        if self.broker.price_limits(symbol, day) is not None:
            return True
        stored = self.file.limits(symbol, day)
        if stored is not None:
            self.broker.set_price_limits(symbol, day, lower=stored[0], upper=stored[1])
            return True
        if day != kst_day(self.clock()):
            return False                              # never today's limits for another day
        try:
            lim = feed.price_limits(self.client.get_price_limits(symbol), day)
        except Exception as e:
            log.info("price limits for %s unavailable: %s", symbol, type(e).__name__)
            return False
        if lim is None:
            return False
        self.broker.set_price_limits(symbol, day, lower=lim[0], upper=lim[1])
        self.file.set_limits(symbol, day, lim[0], lim[1])
        return True

    def _limits_missing(self, symbol: str, day: date) -> None:
        self._alerts[f"limits:{symbol}"] = (
            f"{self._name(symbol)} {day:%m-%d} 가격 제한폭을 받지 못했습니다. 손절 주문이 체결되지 않을 수 "
            "있어 계속 다시 받습니다.")
        self._incident("engine_error", f"{symbol} {day} 가격 제한폭을 받지 못해 손절 체결을 "
                       "평가할 수 없습니다", key=f"limits {symbol} {day}")

    def _limits_today(self, symbol: str, now: datetime) -> None:
        today = kst_day(now)
        d = self.session.for_day(today)
        if d is None:
            return
        if self._ensure_limits(symbol, today):
            self._alerts.pop(f"limits:{symbol}", None)
        elif now >= d.open + LIMITS_GRACE:
            self._limits_missing(symbol, today)

    # --- bars -----------------------------------------------------------------------------

    def _target(self, now: datetime) -> datetime:
        """The END of the last bar that is final now."""
        t = floor_minute(now - BAR_GRACE)
        d = self.session.for_day(kst_day(now))
        if d is not None and t > d.continuous_end and now < d.close + AUCTION_SETTLE + BAR_GRACE:
            t = d.continuous_end
        return t

    def _watch_start(self, state: State, symbol: str, now: datetime) -> datetime:
        times = [o.created_at for o in state.open_orders() if o.symbol == symbol]
        times += [p.created_at for p in state.protections.values()
                  if p.active and p.symbol == symbol]
        if symbol in state.positions:
            last = PaperBroker._last_buy_fill(state, symbol)
            if last is not None:
                times.append(last)
        return min(times) if times else now

    def _cursor(self, symbol: str, state: State, now: datetime) -> datetime:
        cursor = self.file.cursor(symbol)
        if cursor is None:
            cursor = floor_minute(self._watch_start(state, symbol, now))
            self.file.set_cursor(symbol, cursor)
        return cursor

    def _catch_up(self, symbol: str, now: datetime, state: State) -> bool:
        """Apply the final bars after the symbol's cursor. True when the bars are up to date
        (live prices may then be applied)."""
        target = self._target(now)
        cursor = self._cursor(symbol, state, now)
        if cursor >= target:
            return True
        key = f"bars:{symbol}"
        try:
            got = self._fetch(symbol, cursor, target)
        except Exception as e:
            first = self._fail_since.setdefault(symbol, now)
            self._alerts[key] = f"{self._name(symbol)} 1분봉을 받지 못해 감시가 늦어지고 있습니다(다시 시도 중)."
            if now - first < GAP_AFTER:
                return False
            self._gap(symbol, continuous_minutes(self.session, cursor, target),
                      f"1분봉 조회 실패 {type(e).__name__}")
            self.file.set_cursor(symbol, target)
            self.file.prune_live(symbol, target)
            self._fail_since.pop(symbol, None)
            return True
        self._fail_since.pop(symbol, None)
        have = {b.end for b in got}
        last_seen = max(have) if have else cursor
        absent = [m for m in continuous_minutes(self.session, cursor, target) if m not in have]
        # holes before the last returned bar will not be filled: gaps now. Minutes after it
        # may just be late (published after the grace): wait for them, prices stay off, and
        # only a minute older than GAP_AFTER becomes a gap. A STALLED feed (the newest bar
        # minute after the newest bar older than GAP_AFTER, or an outage already open with no bar since) is not waited
        # for: its minutes are gaps at once and live prices take over (stops, manual sells).
        # Decided on the FIRST missing minute after the newest bar, never on the old cursor:
        # across a session boundary (overnight, a weekend) the cursor is old but the first
        # minute of the new session is not.
        trailing = [m for m in absent if m > last_seen]
        first = trailing[0] if trailing else None
        open_day = self.file.data["gap_open"].get(symbol)
        stalled = first is not None and (
            first <= now - GAP_AFTER
            or (not have and open_day == kst_day(first).isoformat()
                and first - MINUTE <= cursor))      # the same outage goes on
        if stalled:
            missing, waiting = list(absent), []
        else:
            missing = [m for m in absent if m < last_seen or m <= now - GAP_AFTER]
            waiting = [m for m in absent if m > last_seen and m > now - GAP_AFTER]
        upto = waiting[0] - MINUTE if waiting else target
        done = cursor
        applied: datetime | None = None
        stale: list[datetime] = []
        checked: set[date] = set()
        try:
            for bar in got:
                if bar.end > upto:
                    break
                if self.session.usable_bar(bar.end) is not None:
                    day = kst_day(bar.end)
                    if day not in checked:
                        checked.add(day)
                        if not self._ensure_limits(symbol, day):
                            self._limits_missing(symbol, day)
                    try:
                        self.broker.on_bar(symbol, bar)
                    except StaleBar:
                        stale.append(bar.end)
                    else:
                        self.file.count(day, symbol, "bars")
                        applied = bar.end
                done = bar.end
            done = upto
        finally:
            # an interior minute (bars on both sides) with no bar of its own had no trade
            # (or a halt); when a live price was applied for the symbol in it, it WAS
            # evaluated: no gap. Only the saved live minutes count (never the day's counter).
            live = self.file.live_minutes(symbol)
            quiet = sorted(m for m in missing if m <= done and m < last_seen and m in live)
            gaps = sorted({m for m in missing + stale if m <= done} - set(quiet))
            for m in quiet:
                self.file.count(kst_day(m), symbol, "no_trade_minutes")
            self._gap(symbol, gaps, "1분봉 없음")
            if applied is not None and (not gaps or applied > gaps[-1]):
                self.file.data["gap_open"].pop(symbol, None)   # a bar after it: outage over
            self.file.set_cursor(symbol, done)
            self.file.prune_live(symbol, done)
        if waiting:
            self._alerts[key] = (f"{self._name(symbol)} {waiting[0]:%H:%M} 1분봉이 아직 오지 않아 기다리는 "
                                 "중입니다(그동안 현재가로는 판단하지 않습니다).")
            return False
        self._alerts.pop(key, None)
        return True

    def _fetch(self, symbol: str, cursor: datetime, target: datetime) -> list:
        """Bars with cursor < end <= target, oldest first (paging back with `before`,
        inclusive, as the minute collector does)."""
        out = {}
        before = target
        for _ in range(MAX_PAGES):
            span = int((before - cursor) / MINUTE) + 1      # wall minutes bound the bars
            page = self.client.get_candles(symbol, "1m", before=before,
                                           count=max(2, min(PAGE, span)))
            got = feed.bars(page)
            for b in got:
                if cursor < b.end <= target:
                    out[b.end] = b
            nb = page.next_before
            if not got or nb is None or got[0].end <= cursor:
                break
            if nb >= before:
                raise feed.FeedError("candle paging does not move back")
            before = nb
        return [out[k] for k in sorted(out)]

    def _gap(self, symbol: str, minutes: list[datetime], reason: str) -> None:
        if not minutes:
            return
        per_day: dict[date, int] = {}
        for m in minutes:
            per_day[kst_day(m)] = per_day.get(kst_day(m), 0) + 1
        opened = self.file.data["gap_open"]
        for day, n in sorted(per_day.items()):
            self.file.count(day, symbol, "gap_minutes", n)
            if opened.get(symbol) == day.isoformat():
                continue                  # the same outage goes on: counted, not re-reported
            chunk = [m for m in minutes if kst_day(m) == day]
            first, last = chunk[0], chunk[-1]
            self._incident("monitoring_gap",
                           f"{symbol} {first:%m-%d %H:%M}~{last:%H:%M} 정규장 {n}분을 감시하지 "
                           f"못했습니다({reason}, 그 분에 1분봉도 현재가 판단도 없음). "
                           "이어지는 분은 일별 기록에 더해집니다.")
            opened[symbol] = day.isoformat()

    # --- the close ------------------------------------------------------------------------

    def _close_days(self, now: datetime, state: State, symbols: set[str]) -> None:
        today = kst_day(now)
        last = self.file.eod
        if last is not None:
            d = last + timedelta(days=1)
        else:
            d = kst_day(state.start_at) if state.start_at is not None else today
        while d <= today:
            day = self.session.for_day(d)
            if day is not None:
                if now < day.close + AUCTION_SETTLE + BAR_GRACE:
                    return
                need = day.close + MINUTE              # both auction bars sent
                for sym in symbols:
                    cur = self.file.cursor(sym)
                    if cur is None or cur < need:
                        return
                self.broker.end_of_day(d)
            self.file.eod = d
            d += timedelta(days=1)

    # --- live prices ----------------------------------------------------------------------

    def _live(self, symbols: set[str], fresh: dict[str, object]) -> None:
        if not symbols:
            return
        try:
            answer = self.client.get_prices(sorted(symbols))
            at = self.clock()
            got = feed.prices(answer, symbols)
        except Exception as e:
            self._alerts["prices"] = f"현재가를 받지 못했습니다(다시 시도 중, {type(e).__name__})."
            return
        self._alerts.pop("prices", None)
        for sym in symbols:
            if sym in got:
                self._alerts.pop(f"price:{sym}", None)
            else:
                self._alerts[f"price:{sym}"] = (f"{self._name(sym)} 현재가가 응답에 없어 이 종목의 현재가 "
                                                "판단과 보호 등록을 기다립니다.")
        for sym, price in got.items():
            self._quotes[sym] = (price, at)
        if self.session.phase(at) != "continuous":
            return
        state = self.ledger.state()
        for sym, price in sorted(got.items()):
            if fresh.get(sym) is True:
                self._apply_price(sym, price, at, state)

    def _apply_price(self, symbol: str, price: int, at: datetime, state: State) -> None:
        p = state.active_protection(symbol)
        if p is not None and p.status == "WATCHING" and price >= p.first.trigger_price:
            return                                    # take-profit only from bars
        self.broker.on_price(symbol, price, at)
        self.file.count(kst_day(at), symbol, "live")
        self.file.mark_live(symbol, floor_minute(at) + MINUTE)    # the bar END it falls in

    def _fetch_quote(self, symbol: str) -> int | None:
        """A fresh price right before an order, recorded with its fetch time."""
        try:
            got = feed.prices(self.client.get_prices([symbol]), [symbol])
            at = self.clock()
        except Exception:
            return None
        price = got.get(symbol)
        if price is None:
            return None
        self._quotes[symbol] = (price, at)
        if self.session.phase(at) == "continuous":
            self._apply_price(symbol, price, at, self.ledger.state())
        return price

    def _quote(self, symbol: str, now: datetime) -> int | None:
        q = self._quotes.get(symbol)
        if q is None or not timedelta(0) <= now - q[1] <= QUOTE_AGE:
            return None
        return q[0]

    # --- protection -----------------------------------------------------------------------

    def _exit_rates(self, symbol: str) -> tuple[Decimal, Decimal]:
        v = self.file.data["exits"].get(symbol)
        if v:
            return Decimal(v["stop"]), Decimal(v["take"])
        return self.exit_rates()

    def _rates_changed(self, symbol: str, pos, protection) -> bool:
        """True when a held protection no longer matches the exit rates in force (the live
        engine remakes it; the paper engine keeps each position's own buy-time rates)."""
        return False

    def set_exit_rates(self, stop: Decimal, take: Decimal) -> None:
        """Stop / take fractions for NEW buys (the 자동 tab): stop 1–10%, take 2–30%. Stored
        in `data/app/settings.json` (mode 0600, tmp + fsync + rename)."""
        stop, take = Decimal(stop), Decimal(take)
        _check_rates(stop, take)
        with self._lock:
            path = self.settings_path
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            body = json.dumps({"stop": str(stop), "take": str(take)}).encode("utf-8")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.fchmod(fd, 0o600)
                os.write(fd, body)
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp, path)

    def exit_rates(self) -> tuple[Decimal, Decimal]:
        return load_exit_rates(self.settings_path)[:2]

    def _flag(self, state: State, symbol: str, status: str) -> None:
        pos = state.positions.get(symbol)
        if pos is not None and pos.flag != status:
            self.ledger.append({"type": "position_status", "symbol": symbol, "status": status})

    def _protect(self, symbol: str) -> None:
        """Make the protection match the holding (see module doc, step 6)."""
        state = self.ledger.state()
        pos = state.positions.get(symbol)
        key = f"protect:{symbol}"
        if pos is None or pos.status in ("exiting", "stop_unfilled"):
            self._alerts.pop(key, None)
            return
        p = state.active_protection(symbol)
        if p is not None and p.status != "WATCHING":
            return
        want = pos.qty - state.open_sell_quantity(symbol)
        if want <= 0:
            self._alerts.pop(key, None)
            return
        now = self.clock()
        today = kst_day(now)
        renew = p is not None and (p.expire_date - today).days <= RENEW_DAYS
        if (p is not None and p.quantity == want and pos.flag is None and not renew
                and not self._rates_changed(symbol, pos, p)):
            self._alerts.pop(key, None)
            return
        quote = self._quote(symbol, now)
        if quote is None:
            self._alerts[key] = f"{self._name(symbol)} 현재가가 없어 보호 매도 등록을 기다립니다."
            return
        stop, take = self._exit_rates(symbol)
        limits = self.broker.price_limits(symbol, today)
        try:
            prices = protection_prices(pos.avg_price, self.broker.product(symbol), stop, take,
                                       limits[0] if limits else None)
        except ValueError as e:
            self._flag(state, symbol, "protection_failed")
            self._alerts[key] = f"{self._name(symbol)} 보호 매도 등록 실패: 가격을 정할 수 없습니다({e})."
            return
        if not can_register(prices, quote):
            if p is None or p.quantity != want or pos.flag is not None:
                self._flag(state, symbol, "out_of_range")
            self._alerts.pop(key, None)
            return                                    # a still-valid protection is kept
        if p is not None:
            self.broker.cancel_conditional(p.id)
        cid = "e-" + hashlib.sha256(
            f"{symbol}:{want}:{state.seq}:{now.isoformat()}".encode()).hexdigest()[:32]
        req = ConditionalRequest(symbol=symbol, quantity=want, client_order_id=cid,
                                 expire_date=add_months(today, EXPIRE_MONTHS),
                                 first=Leg("SELL", prices.take_trigger, prices.take_price),
                                 second=Leg("SELL", prices.stop_trigger, prices.stop_price))
        try:
            rec = self.broker.place_conditional(req, current=quote)
        except BrokerError as e:
            status = "out_of_range" if e.field == "price_range" else "protection_failed"
            self._flag(self.ledger.state(), symbol, status)
            if status == "protection_failed":
                self._alerts[key] = (f"{self._name(symbol)} 보호 매도 등록 실패: {e.message} — 매 주기 다시 "
                                     "시도하며 그동안 새 매수를 막습니다.")
            return
        if rec.status != "WATCHING":
            raise RuntimeError(f"protection {rec.id} is {rec.status} after registration")
        self._alerts.pop(key, None)
        self._acknowledged.discard(symbol)

    # --- unprotected incident -------------------------------------------------------------

    def _watch_unprotected(self, state: State, now: datetime) -> None:
        """The clock of an unprotected episode starts at the latest of: the time the position
        last changed its protection situation (`Position.lost_at`: a protection ended, a flag
        was set, or the user's own sell order closed while shares are held), its last buy fill,
        the ledger start. Leaving a non-countable state (out of range, the user's own sell,
        exiting) therefore restarts the clock. Countable seconds ADD UP per position and KST
        day while it is not protected (out of range / refused flapping still reaches 60 s);
        the record ends when the position is protected again or gone. Ruling: after an unfilled TRIGGERED stop
        expires (at the close), the position counts as unprotected from that expiry: nothing
        protects it then."""
        recs = self.file.data["unprotected"]
        today = kst_day(now).isoformat()
        for sym in list(recs):
            if sym not in state.positions or state.positions[sym].status == "protected":
                del recs[sym]                         # the episode is over
        for sym, pos in state.positions.items():
            if pos.status == "protected":
                continue
            user_sell = any(o.symbol == sym and not o.client_order_id.startswith("t-")
                            for o in state.open_orders("SELL"))
            countable = pos.status in COUNTABLE and not user_sell
            rec = recs.get(sym)
            if rec is not None and rec.get("day") != today:   # count per KST day
                rec.update(day=today, acc=0.0, reported=False)
            if not countable:
                if rec is not None and rec.get("since"):
                    since = datetime.fromisoformat(rec["since"])
                    end = (pos.lost_at if pos.lost_at is not None and since < pos.lost_at <= now
                           else now)
                    rec["acc"] = rec.get("acc", 0.0) + continuous_seconds(self.session, since, end)
                    rec["since"] = None               # kept: flapping still adds up
                continue
            if rec is None or not rec.get("since"):
                cands = [x for x in (pos.lost_at, PaperBroker._last_buy_fill(state, sym),
                                     state.start_at) if x is not None]
                start = max(cands) if cands else now
                if rec is None:
                    rec = recs[sym] = {"day": today, "acc": 0.0, "reported": False,
                                       "first": start.isoformat()}
                rec["since"] = start.isoformat()
            if rec.get("reported"):
                continue
            since = datetime.fromisoformat(rec["since"])
            first = datetime.fromisoformat(rec.get("first") or rec["since"])
            total = rec.get("acc", 0.0) + continuous_seconds(self.session, since, now)
            if total > UNPROTECTED_LIMIT:
                self._incident("unprotected",
                               f"{sym} 보유분이 정규장 {int(total)}초 동안 보호 없이 있었습니다"
                               f"(시작 {first:%m-%d %H:%M:%S})",
                               key=f"unprotected {sym} {today} {first.isoformat()}")
                rec["reported"] = True

    # --- user requests --------------------------------------------------------------------

    def _bars_ready(self, symbol: str, now: datetime) -> bool:
        state = self.ledger.state()
        if symbol not in self._watched(state):
            return True
        return self._catch_up(symbol, now, state) is True

    def request_buy(self, symbol: str, qty: int, order_type: str, price: int | None,
                    token: str, *, rates: tuple[Decimal, Decimal] | None = None,
                    limits: Limits | None = None) -> Result:
        """`rates`: the (stop, take) the user reviewed; when the setting is no longer that,
        nothing is sent. `limits`: the limits this one buy is checked against instead of the
        saved ones (the AI mirror derives its own from the account)."""
        with self._lock:
            if not self.running:
                return self._refusal()
            try:
                req = OrderRequest(symbol=symbol, side="BUY", order_type=order_type,
                                   quantity=qty, price=price if order_type == "LIMIT" else None)
            except (TypeError, ValueError) as e:
                return Result(False, f"주문 내용이 올바르지 않습니다: {e}", code="invalid-request")
            stop, take, unusable = load_exit_rates(self.settings_path)
            if unusable:
                return Result(False, unusable, code="invalid-request")
            if rates is not None and rates != (stop, take):     # under the settings' lock
                return Result(False, RATES_CHANGED, code="invalid-request")
            now = self.clock()
            try:
                codes = feed.warning_codes(self.client.get_warnings(symbol))
            except Exception:
                return Result(False, "유의 종목 여부를 확인할 수 없어 매수를 막았습니다.",
                              code="stock-restricted")
            if codes:
                return Result(False, f"유의 종목이라 매수를 막았습니다({', '.join(_labels(codes))}).",
                              code="stock-restricted")
            self._ensure_limits(symbol, kst_day(now))
            try:
                if not self._bars_ready(symbol, now):
                    return Result(False, "1분봉 감시가 늦어져 지금은 주문을 받을 수 없습니다. "
                                  "잠시 뒤 다시 시도해 주십시오.", code="invalid-request")
            except LedgerError as e:
                return Result(False, f"{self.LABEL} 장부를 읽을 수 없어 주문을 받을 수 없습니다: {e}")
            quote = self._fetch_quote(symbol)
            if quote is None:
                return Result(False, "현재가를 받지 못해 주문을 받을 수 없습니다.",
                              code="invalid-request")
            held = self.ledger.state().active_protection(symbol)
            if (order_type == "MARKET" and held is not None and held.status == "WATCHING"
                    and quote >= held.first.trigger_price):
                return Result(False, "현재가가 이 종목의 익절 감시 가격 이상이라 시장가 매수를 받지 "
                              "않습니다(익절은 1분봉으로 판단합니다). 지정가로 주문해 주십시오.",
                              code="invalid-request")
            unit = (Decimal(price) if order_type == "LIMIT"
                    else Decimal(quote) + self._rates.slippage(symbol, Decimal(quote)))
            now = self.clock()
            quotes = {s: q[0] for s, q in self._quotes.items() if self._quote(s, now)}
            limits = limits if limits is not None else self._limits_loader()
            try:
                order = self.broker.place(
                    req, token=token,
                    check=lambda s: check_buy(s, symbol, qty, unit, quotes, limits, now,
                                              costs=self._rates))
            except BrokerError as e:
                return Result(False, e.message, code=e.code)
            except TokenReused:
                return Result(False, "이 주문 확인은 이미 다른 주문에 쓰였습니다.",
                              code="invalid-request")
            except LedgerError as e:
                return Result(False, f"{self.LABEL} 장부 오류로 주문을 받을 수 없습니다: {e}")
            self.file.data["exits"][symbol] = {"stop": str(stop), "take": str(take)}
            if order.filled_quantity:
                self._guard(f"protect:{symbol}", lambda: self._protect(symbol))
            self._save()
            return Result(True, f"{self.LABEL} 매수가 체결되었습니다." if order.status == "FILLED"
                          else f"{self.LABEL} 매수 주문을 접수했습니다.", order)

    def request_sell(self, symbol: str, qty: int, order_type: str, price: int | None,
                     token: str) -> Result:
        """Cancel the symbol's WATCHING protection, sell, then protect what is left (also
        when the sell is refused)."""
        with self._lock:
            if not self.running:
                return self._refusal()
            try:
                req = OrderRequest(symbol=symbol, side="SELL", order_type=order_type,
                                   quantity=qty, price=price if order_type == "LIMIT" else None)
            except (TypeError, ValueError) as e:
                return Result(False, f"주문 내용이 올바르지 않습니다: {e}", code="invalid-request")
            now = self.clock()
            if self.session.phase(now) != "continuous":     # before touching the protection
                return Result(False, BrokerError("order-hours-closed").message,
                              code="order-hours-closed")
            try:
                if not self._bars_ready(symbol, now):
                    return Result(False, "1분봉 감시가 늦어져 지금은 주문을 받을 수 없습니다. "
                                  "잠시 뒤 다시 시도해 주십시오.", code="invalid-request")
                state = self.ledger.state()
                if any(o.symbol == symbol for o in state.open_orders("BUY")):
                    raise BrokerError("opposite-pending-order-exists")
                if not state.open_sell_quantity(symbol) and qty > state.held(symbol):
                    raise BrokerError("invalid-request", "매도 가능 수량이 부족합니다"
                                      f"(가능 {state.held(symbol)}주).", field="quantity")
                p = state.active_protection(symbol)
                if p is not None and p.status == "WATCHING":
                    self.broker.cancel_conditional(p.id)
            except BrokerError as e:
                return Result(False, e.message, code=e.code)
            except LedgerError as e:
                return Result(False, f"{self.LABEL} 장부를 읽을 수 없어 주문을 받을 수 없습니다: {e}")
            self._fetch_quote(symbol)
            try:
                order = self.broker.place(req, token=token)
                result = Result(True, f"{self.LABEL} 매도가 체결되었습니다." if order.status == "FILLED"
                                else f"{self.LABEL} 매도 주문을 접수했습니다.", order)
            except BrokerError as e:
                result = Result(False, e.message, code=e.code)
            except TokenReused:
                result = Result(False, "이 주문 확인은 이미 다른 주문에 쓰였습니다.",
                                code="invalid-request")
            except LedgerError as e:
                result = Result(False, f"{self.LABEL} 장부 오류로 주문을 받을 수 없습니다: {e}")
            self._guard(f"protect:{symbol}", lambda: self._protect(symbol))
            self._save()
            return result

    def cancel_order(self, order_id: str) -> Result:
        with self._lock:
            if not self.running:
                return self._refusal()
            try:
                order = self.broker.cancel(order_id)
            except BrokerError as e:
                return Result(False, e.message, code=e.code)
            except LedgerError as e:
                return Result(False, f"{self.LABEL} 장부 오류로 취소하지 못했습니다: {e}")
            self._guard(f"protect:{order.symbol}", lambda: self._protect(order.symbol))
            return Result(True, "주문을 취소했습니다.", order)

    def answer_out_of_range(self, symbol: str, sell: bool, token: str, *,
                            qty: int | None = None) -> Result:
        """The user's answer to "the price is outside the range: sell now?". Selling sells
        everything at market; keeping leaves it 보호 없음 until the price is back inside.
        `qty`: the quantity the user reviewed; when selling would now mean another one,
        nothing is sold."""
        with self._lock:
            if not self.running:
                return self._refusal()
            state = self.ledger.state()
            pos = state.positions.get(symbol)
            if pos is None or pos.status != "out_of_range":
                return Result(False, "답할 질문이 없습니다.")
            if not sell:
                self._acknowledged.add(symbol)
                return Result(True, "팔지 않고 둡니다. 가격이 범위 안으로 돌아오면 보호 매도를 "
                              "겁니다.")
            # everything but the user's own open sells: `request_sell` cancels a smaller
            # WATCHING protection first, so its shares are sold too
            rest = pos.qty - state.open_sell_quantity(symbol)
            if qty is not None and rest != qty:
                return Result(False, QUANTITY_CHANGED, code="invalid-request")
            return self.request_sell(symbol, rest, "MARKET", None, token)

    def emergency_stop(self, reason: str = "앱에서 비상 정지를 켰습니다") -> Result:
        """Engage the stop flag (first, without waiting for a cycle), then cancel every open
        buy. Protective sells stay. (Paper has no buy conditionals to cancel.) The flag is set
        before taking the engine lock, so it never waits for a running cycle; the cancels then
        run under the engine lock. It also works when this engine is not the running one."""
        control.engage_stop(reason, now=self.clock())
        with self._lock:
            canceled, failed = [], []
            try:
                buys = self.ledger.state().open_orders("BUY")
            except LedgerError as e:
                return Result(False, f"정지는 켰지만 장부를 읽지 못해 미체결 매수를 취소하지 "
                              f"못했습니다: {e}")
            for o in buys:
                try:
                    self.broker.cancel(o.id)
                    canceled.append(o.id)
                except Exception as e:
                    failed.append(f"{o.id}({type(e).__name__})")
            if failed:
                return Result(False, f"정지는 켰지만 미체결 매수 {', '.join(failed)}를 취소하지 "
                              "못했습니다.")
            return Result(True, f"비상 정지를 켰습니다. 미체결 매수 {len(canceled)}건을 "
                          "취소했고 보호 매도(손절·익절)는 남겨 두었습니다.")

    # --- for the pages --------------------------------------------------------------------

    @property
    def cost_rates(self) -> CostRates:
        return self._rates

    def _slipped(self, symbol: str, side: str, quote: int) -> int:
        """`quote` moved against the order by the configured slippage ticks (the paper fill's
        rule, from this engine's own rates so any broker works)."""
        product = self.broker.product(symbol)
        if side == "BUY":
            p = round_to_tick(Decimal(quote), product, "up")
            for _ in range(self._rates.slippage_ticks):
                p += tick_size(Decimal(p), product)
            return p
        return ticks_below(round_to_tick(Decimal(quote), product, "down"),
                           self._rates.slippage_ticks, product)

    @staticmethod
    def _cap(limits, side: str, price: int) -> int:
        if limits is None:
            return price
        return min(price, limits[1]) if side == "BUY" else max(price, limits[0])

    def _sell_tax(self, symbol: str) -> Decimal:
        rates = self._rates.sell_tax
        return Decimal(str(rates.get(self.broker.product(symbol), rates["stock"])))

    def preview(self, symbol: str, side: str, qty: int, order_type: str, price: int | None,
                quote: int | None) -> dict:
        """What an order would come to, for the review screen. Reads only: nothing is
        recorded or applied. A market order is estimated at `quote` ± the slippage the paper
        fill uses; the protective prices assume that unit price is the average fill."""
        b = self.broker
        today = kst_day(self.clock())
        limits = b.price_limits(symbol, today)
        if order_type == "LIMIT":
            unit = price
        else:
            unit = self._cap(limits, side, self._slipped(symbol, side, quote))
        gross = qty * unit
        commission = _ceil_won(Decimal(gross) * self._rates.commission)
        tax = (_ceil_won(Decimal(gross) * (self._sell_tax(symbol) + self._rates.sec_fee))
               if side == "SELL" else 0)
        out = {"unit": unit, "gross": gross, "commission": commission, "tax": tax,
               "total": gross + commission if side == "BUY" else gross - commission - tax,
               "protection": None, "rates": self.exit_rates()}
        if side == "BUY":
            try:
                out["protection"] = protection_prices(Decimal(unit), b.product(symbol),
                                                      *out["rates"],
                                                      limits[0] if limits else None)
            except ValueError:
                pass
        return out

    def coverage(self, day: date) -> dict:
        """Per symbol {"bars", "live", "gap_minutes", "no_trade_minutes"} and "_engine" {"steps", "first",
        "last", "session_minutes", "errors"} for a KRX day."""
        return dict(self._days.get(day.isoformat(), {}))

    def status(self) -> dict:
        """A snapshot for the pages; never waits for a running cycle."""
        now = self.clock()
        alerts = list(dict(self._alerts).values())
        questions = []
        try:
            state = self.ledger.state()
        except LedgerError as e:
            state = None
            alerts.append(f"{self.LABEL} 장부를 읽을 수 없습니다: {e}")
        if state is not None:
            for sym, pos in sorted(state.positions.items()):
                if pos.status == "stop_unfilled":
                    alerts.append(f"{self._name(sym)} 손절 주문 미체결 — 자동으로 시장가 매도하지 않습니다. "
                                  "직접 판단해 주십시오.")
                elif pos.status in ("unprotected", "partially_protected") and (
                        state.sellable(sym) <= 0 and state.open_sell_quantity(sym) > 0):
                    alerts.append(f"{self._name(sym)} 보유분 전부에 매도 주문이 걸려 있어 보호 매도를 걸지 "
                                  "않았습니다. 매도 주문을 취소하면 엔진이 보호 매도를 겁니다.")
                elif pos.status == "unprotected":
                    alerts.append(f"{self._name(sym)} 보호 없음 — 엔진이 보호 매도를 다시 겁니다.")
                elif pos.status == "out_of_range" and sym not in self._acknowledged:
                    questions.append({"symbol": sym, "text": (
                        f"{self._name(sym)} 현재가가 손절·익절 감시 가격 범위 밖이라 보호 매도를 걸지 "
                        "못했습니다(보호 없음). 지금 팔까요?")})
        info = control.stop_info()
        if info is not None:
            alerts.append(f"{STOP_ALERT_PREFIX}: {info['reason']}")
        last = self._last_step
        return {"running": self.running,
                "message": None if self.running else (BUSY_MESSAGE if self._busy
                                                       else NOT_RUNNING),
                "last_step_at": last,
                "alerts": alerts,
                "questions": questions,
                "notes": [WATCH_NOTE, STOP_NOTE],
                "coverage_today": self.coverage(kst_day(now))}


__all__ = ["Engine", "EngineBusy", "Result", "mismatches", "add_months", "load_exit_rates",
           "BUSY_MESSAGE", "STOP_ALERT_PREFIX", "RATES_CHANGED", "QUANTITY_CHANGED",
           "NOT_RUNNING", "WATCH_NOTE", "STOP_NOTE"]
