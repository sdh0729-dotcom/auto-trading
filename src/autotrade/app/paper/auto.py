"""Opt-in sell rules on the user's paper account: trailing stop, dead cross, holding period.

Everything is off until the user switches it on (master switch, rule switch, and the
holding itself); a missing or broken settings file means off. The rules only ever call
`Engine.request_sell`, so the engine's own limits, sessions and protection handling apply.
A holding is switched on as one *lot* (the buy that opened it): sold and bought again, it is
off. Signals use only closes dated before today."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Callable

import pandas as pd

from autotrade.app.paper import feed
from autotrade.app.paper.broker import PaperBroker
from autotrade.app.paper.ledger import State, client_order_id_for, kst_day
from autotrade.data.store import app_dir, load_bars

RULES = ("trailing", "dead_cross", "holding")
RULE_LABELS = {"trailing": "트레일링 스탑", "dead_cross": "데드크로스", "holding": "보유 기간"}
TRAIL_RANGE = (Decimal("2"), Decimal("15"))
HOLD_RANGE = (1, 60)
SHORT, LONG = 5, 20
RETRY_AFTER = timedelta(seconds=300)    # a refused sell takes the protection off and on again
UNKNOWN = ("현재가나 일봉을 확인할 수 없어, 켜면 바로 팔리는지 알 수 없습니다. 저장하지 않았습니다. "
           "잠시 뒤 다시 시도해 주십시오")
NO_PRICE = "현재가를 받지 못해 판단하지 않았습니다"
UNREADABLE = "자동 매도 설정 파일(auto.json)을 읽을 수 없어 모두 꺼 두었습니다"
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    master: bool = False
    trailing: bool = False
    dead_cross: bool = False
    holding: bool = False
    trail_percent: Decimal = Decimal("5")
    hold_days: int = 20
    symbols: dict[str, str] = field(default_factory=dict)      # symbol -> lot
    marks: dict[str, dict] = field(default_factory=dict)       # "symbol:rule" -> since, peak


def default_path() -> Path:
    return app_dir() / "auto.json"


def default_log_path() -> Path:
    return app_dir() / "auto-log.jsonl"


def check(settings: Settings) -> None:
    low, high = TRAIL_RANGE
    if not (settings.trail_percent.is_finite() and low <= settings.trail_percent <= high):
        raise ValueError(f"트레일링 스탑 비율은 {low}~{high}%입니다")
    if not HOLD_RANGE[0] <= settings.hold_days <= HOLD_RANGE[1]:
        raise ValueError(f"보유 기간은 {HOLD_RANGE[0]}~{HOLD_RANGE[1]}거래일입니다")


def _parse(body) -> Settings:
    switches = {name: body[name] for name in ("master", *RULES)}
    if not all(isinstance(v, bool) for v in switches.values()):
        raise ValueError("switch")
    days, symbols, marks = body["hold_days"], body["symbols"], body["marks"]
    if type(days) is not int or not isinstance(body["trail_percent"], str):
        raise ValueError("number")
    if not all(isinstance(v, str) for v in symbols.values()):
        raise ValueError("symbols")
    for mark in marks.values():
        date.fromisoformat(mark["since"])
        if mark["peak"] is not None and type(mark["peak"]) is not int:
            raise ValueError("peak")
    out = Settings(**switches, trail_percent=Decimal(body["trail_percent"]), hold_days=days,
                   symbols=dict(symbols), marks={k: dict(v) for k, v in marks.items()})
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
    body = {"master": settings.master, **{r: getattr(settings, r) for r in RULES},
            "trail_percent": str(settings.trail_percent), "hold_days": settings.hold_days,
            "symbols": settings.symbols, "marks": settings.marks}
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


def lots(state: State) -> dict[str, tuple[str, date]]:
    """symbol -> (lot, buy day) of what is held: the fill that took it from nothing."""
    held: dict[str, int] = {}
    opened: dict[str, tuple[str, date]] = {}
    for fill_id, (order_id, quantity, _, _, _, at) in state.fill_ids.items():
        order = state.orders[order_id]
        before = held.get(order.symbol, 0)
        if order.side == "BUY":
            if before == 0:
                stamp = at if isinstance(at, str) else at.isoformat()
                day = datetime.fromisoformat(stamp) if isinstance(at, str) else at
                opened[order.symbol] = (f"{fill_id}|{stamp}", kst_day(day))
            held[order.symbol] = before + quantity
        else:
            held[order.symbol] = before - quantity
    return {s: opened[s] for s in state.positions if s in opened}


def previous_session(session, day: date) -> date:
    d = day - timedelta(days=1)
    while session.for_day(d) is None:
        d -= timedelta(days=1)
    return d


def holding_due(session, opened: date, today: date, days: int) -> bool:
    count, d = 0, opened + timedelta(days=1)
    while d <= today and count < days:
        count += session.for_day(d) is not None
        d += timedelta(days=1)
    return count >= days


def trailing_due(price: int, peak: int, percent: Decimal) -> bool:
    return Decimal(price) <= Decimal(peak) * (1 - percent / 100)


def dead_cross_due(closes: pd.Series | None, previous: date, since: date) -> bool | None:
    """The 5-day line is under the 20-day line, and it crossed down on `since` or later.
    None when the stored bars do not reach `previous` or are too few to tell."""
    if closes is None:
        return None
    closes = closes[closes.index <= pd.Timestamp(previous)].dropna()
    if len(closes) <= LONG or closes.index[-1].date() != previous:
        return None
    gap = (closes.rolling(SHORT).mean() - closes.rolling(LONG).mean()).iloc[LONG - 1:]
    below = gap < -1e-9
    if not below.iloc[-1]:
        return False
    crossed = below & ~below.shift(1, fill_value=True)
    return bool(crossed.any()) and crossed[crossed].index[-1].date() >= since


def stored_closes(symbol: str) -> pd.Series | None:
    bars = load_bars("kr", symbol)
    return None if bars is None else bars["close"].sort_index()


class RecordLog:
    """What the automatic rules did or skipped, one JSON line each; the same thing on the
    same day is written once."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._noted: set[tuple] = set()

    def add(self, now: datetime, symbol: str, rule: str, text: str) -> None:
        key = (kst_day(now), symbol, rule, text)
        if key in self._noted:
            return
        self._noted.add(key)
        line = json.dumps({"at": now.isoformat(), "symbol": symbol, "rule": rule,
                           "text": text}, ensure_ascii=False)
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, (line + "\n").encode("utf-8"))
        finally:
            os.close(fd)

    def latest(self, n: int) -> list[dict]:
        """The latest `n`, newest first. A line that cannot be read is left out."""
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for line in reversed(lines):
            try:
                row = json.loads(line)
                out.append({"at": datetime.fromisoformat(row["at"]),
                            "symbol": row["symbol"], "rule": row["rule"],
                            "text": row["text"]})
            except Exception:
                continue
            if len(out) >= n:
                break
        return out


def _active(settings: Settings, held: dict[str, tuple[str, date]]) -> list[tuple[str, str]]:
    if not settings.master:
        return []
    return [(symbol, rule) for symbol, lot in sorted(settings.symbols.items())
            if symbol in held and held[symbol][0] == lot
            for rule in RULES if getattr(settings, rule)]


class AutoSeller:
    def __init__(self, engine, *, path: str | Path | None = None,
                 log_path: str | Path | None = None,
                 closes: Callable[[str], pd.Series | None] = stored_closes):
        from autotrade.app.live.broker import TossBroker

        if not isinstance(engine.broker, (PaperBroker, TossBroker)):
            raise TypeError("auto-sell works on the paper or the live broker only")
        self.engine = engine
        self.path = Path(path) if path is not None else default_path()
        self._log = RecordLog(log_path if log_path is not None else default_log_path())
        self._closes = closes
        self._lock = threading.RLock()          # a switch-off waits for a running step
        self._retry: dict[str, datetime] = {}
        self._failed: set[str] = set()

    def settings(self) -> tuple[Settings, str | None]:
        return load(self.path)

    # ------------------------------------------------------------ switching
    def _prices(self, symbols) -> dict[str, int]:
        wanted = sorted(set(symbols))
        if not wanted:
            return {}
        return feed.prices(self.engine.client.get_prices(wanted), wanted)

    def _marked(self, new: Settings) -> tuple[Settings, dict, dict]:
        """`new` with the holdings that are gone dropped and one mark per active pair."""
        held = lots(self.engine.ledger.state())
        old, _ = load(self.path)
        symbols = {s: lot for s, lot in new.symbols.items()
                   if s in held and held[s][0] == lot}
        new = replace(new, symbols=symbols)
        pairs = _active(new, held)
        before = set(_active(old, held))
        try:
            prices = self._prices(s for s, r in pairs if r == "trailing")
        except Exception:
            prices = {}
        since = previous_session(self.engine.session, kst_day(self.engine.clock()))
        marks = {}
        for symbol, rule in pairs:
            key = f"{symbol}:{rule}"
            if (symbol, rule) in before and key in old.marks:
                marks[key] = old.marks[key]
            else:
                marks[key] = {"since": since.isoformat(),
                              "peak": prices.get(symbol) if rule == "trailing" else None}
        return replace(new, marks=marks), held, prices

    def _due(self, settings: Settings, symbol: str, rule: str, mark: dict,
             held: dict, price: int | None, today: date) -> bool | None:
        if rule == "trailing":
            if price is None or mark["peak"] is None:
                return False
            return trailing_due(price, mark["peak"], settings.trail_percent)
        if rule == "holding":
            return holding_due(self.engine.session, held[symbol][1], today,
                               settings.hold_days)
        return dead_cross_due(self._closes(symbol),
                              previous_session(self.engine.session, today),
                              date.fromisoformat(mark["since"]))

    def _immediate(self, new: Settings, held: dict, prices: dict) -> list[tuple[str, str]]:
        """Raises ValueError when a pair that is newly on (or has a new percent) cannot be
        judged now: it could sell later without the user ever having been asked."""
        today = kst_day(self.engine.clock())
        old, _ = load(self.path)
        before = set(_active(old, held))
        pairs = []
        for s, r in _active(new, held):
            changed = (s, r) not in before
            if r == "trailing":
                changed = not changed and new.trail_percent != old.trail_percent
                unknown = prices.get(s) is None
            due = self._due(new, s, r, new.marks[f"{s}:{r}"], held, prices.get(s), today)
            if r != "trailing":
                unknown = due is None
            if changed and unknown:
                raise ValueError(UNKNOWN)
            if due:
                pairs.append((s, r))
        return pairs

    def immediate(self, new: Settings) -> list[tuple[str, str]]:
        """The (symbol, rule) pairs that would sell as soon as `new` is switched on."""
        with self._lock:
            return self._immediate(*self._marked(new))

    @staticmethod
    def signature(pairs) -> str:
        return ",".join(f"{s}:{r}" for s, r in sorted(pairs))

    def apply(self, new: Settings, agreed: str = "") -> tuple[bool, list[tuple[str, str]]]:
        """Save `new`. When something would sell right away and the user has not agreed to
        exactly that, nothing is saved."""
        check(new)
        with self._lock:
            marked, held, prices = self._marked(new)
            pairs = self._immediate(marked, held, prices)
            if pairs and agreed != self.signature(pairs):
                return False, pairs
            save(self.path, marked)
            return True, pairs

    # ------------------------------------------------------------ the records
    def _record(self, symbol: str, rule: str, text: str) -> None:
        self._log.add(self.engine.clock(), symbol, rule, text)

    def records(self, n: int) -> list[dict]:
        # the buy rules write to the same file
        return [r for r in self._log.latest(500) if r["rule"] in RULE_LABELS][:n]

    # ------------------------------------------------------------ the loop
    def step(self) -> None:
        with self._lock:
            try:
                self._step()
            except Exception as e:
                self._error(e)

    def _error(self, e: Exception) -> None:
        sig = f"{type(e).__name__}: {e}"[:200]
        log.warning("auto-sell failed: %s", type(e).__name__)
        if sig in self._failed:
            return
        self._failed.add(sig)
        try:
            self.engine.ledger.append({"type": "incident", "kind": "engine_error",
                                       "detail": f"자동 매도: {sig}"})
        except Exception as again:
            log.warning("auto-sell could not record an incident: %s", type(again).__name__)

    def _step(self) -> None:
        settings, error = load(self.path)
        if error or not self.engine.running:
            return
        state = self.engine.ledger.state()
        held = lots(state)
        symbols = {s: lot for s, lot in settings.symbols.items()
                   if s in held and held[s][0] == lot}
        if symbols != settings.symbols:                       # sold: switched off for good
            marks = {k: v for k, v in settings.marks.items() if k.split(":")[0] in symbols}
            settings = replace(settings, symbols=symbols, marks=marks)
            save(self.path, settings)
        now = self.engine.clock()
        pairs = _active(settings, held)
        if not pairs or self.engine.session.phase(now) != "continuous":
            return
        today = kst_day(now)
        try:
            prices = self._prices(s for s, r in pairs if r == "trailing")
        except Exception as e:              # a network hiccup is not an engine error
            log.warning("auto-sell could not read prices: %s", type(e).__name__)
            prices = {}
        marks, done = dict(settings.marks), set()
        for symbol, rule in pairs:
            key = f"{symbol}:{rule}"
            mark = marks.get(key) or {"since": previous_session(self.engine.session,
                                                                today).isoformat(),
                                      "peak": None}
            price = prices.get(symbol)
            if rule == "trailing" and price is None:
                self._record(symbol, rule, NO_PRICE)
            elif rule == "trailing":
                mark = {**mark, "peak": max(price, mark["peak"] or price)}
            marks[key] = mark
            if marks != settings.marks:
                settings = replace(settings, marks=dict(marks))
                save(self.path, settings)
            if symbol in done:
                continue
            due = self._due(settings, symbol, rule, mark, held, price, today)
            if due is None:
                self._record(symbol, rule, "저장된 일봉이 직전 거래일까지 없어 판단하지 않았습니다")
            elif due:
                done.add(symbol)
                self._sell(symbol, rule, held[symbol][0], today, now)

    def _sell(self, symbol: str, rule: str, lot: str, today: date, now: datetime) -> None:
        state = self.engine.ledger.state()
        quantity = state.held(symbol) - state.open_sell_quantity(symbol)
        if quantity <= 0:
            self._record(symbol, rule, "이미 매도 주문이 걸려 있어 새로 팔지 않았습니다")
            return
        if any(o.symbol == symbol for o in state.open_orders("BUY")):
            # the broker would refuse, after the protection had been taken off
            self._record(symbol, rule, "미체결 매수 주문이 있어 팔지 않았습니다")
            return
        digest = hashlib.sha1(lot.encode()).hexdigest()[:8]
        token = f"auto-{rule}-{symbol}-{today:%Y%m%d}-{digest}"
        if client_order_id_for(token) in state.used_tokens:
            return                                    # this day's order was already made
        if now < self._retry.get(symbol, now):
            return
        result = self.engine.request_sell(symbol, quantity, "MARKET", None, token)
        if result.ok:
            self._retry.pop(symbol, None)
            self._record(symbol, rule, f"{quantity}주 시장가 매도: {result.message}")
        else:
            self._retry[symbol] = now + RETRY_AFTER
            self._record(symbol, rule, f"팔지 못했습니다: {result.message}")

    def run(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            self.step()
            try:
                delay = self.engine.interval()
            except Exception as e:
                self._error(e)
                delay = 60
            stop_event.wait(delay)
