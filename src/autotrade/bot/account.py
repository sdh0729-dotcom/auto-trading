"""One AI paper account's files under `data/bot/accounts/<name>/`: settings, its own ledger,
its log, and its value history. No orders here (see `bot.trader`). The user's paper ledger and
files are never read or written."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Callable

import pandas as pd

from autotrade.app.paper.ledger import Ledger, State, kst_day
from autotrade.bot import paths
from autotrade.disclosure.store import write_json

START = 5_000_000
ACCOUNTS = {"ai1": "AI-1 (모델)", "ai2": "AI-2 (모델+Claude)", "ai3": "AI-3 (Claude 매수·매도)",
            "ai4": "AI-4 (거래량 급증)", "ai5": "AI-5 (모델+손절)",
            "ai6": "AI-6 (거래량 급증+손절·트레일링)",
            "d1": "D-1 (수급 돌파)", "d2": "D-2 (공시 눌림)", "d3": "D-3 (낙폭 반등)",
            "d4": "D-4 (뮤즈 추천)", "d5": "D-5 (클로드 판단)"}
DAY_NAMES = ("d1", "d2", "d3", "d4", "d5")          # same-day accounts (bot.daytrader)
UNREADABLE = "AI 계좌 설정 파일을 읽을 수 없어 꺼 두었습니다"


def root(name: str = "ai1") -> Path:
    return paths.bot_root() / "accounts" / name


def settings_path(name: str = "ai1") -> Path:
    return root(name) / "settings.json"


def ledger(name: str = "ai1", clock: Callable[[], datetime] | None = None) -> Ledger:
    return Ledger(root(name) / "ledger.jsonl", clock=clock, starting_cash=START)


@dataclass(frozen=True)
class Settings:
    on: bool = False
    from_day: str | None = None             # the first session it may buy on
    peak_from: str | None = None            # the drawdown peak is counted from here
    tripped: str | None = None              # why the drawdown stop holds the buying
    days: dict = field(default_factory=dict)    # session -> what the day's buying did
    base: int | None = None                 # AI-4: the value its profit is counted from (None: START)
    liquidate: str | None = None            # AI-4: why it is selling everything now
    liquidate_from: str | None = None       # AI-4: the session that began it


def _parse(body) -> Settings:
    if not isinstance(body["on"], bool):
        raise ValueError("on")
    for key in ("from_day", "peak_from"):
        if body[key] is not None:
            date.fromisoformat(body[key])
    if body["tripped"] is not None and not isinstance(body["tripped"], str):
        raise ValueError("tripped")
    days = body["days"]
    if not all(isinstance(v, str) for v in days.values()):
        raise ValueError("days")
    base, liquidate = body.get("base"), body.get("liquidate")
    if base is not None and (isinstance(base, bool) or not isinstance(base, int)):
        raise ValueError("base")
    if liquidate is not None and not isinstance(liquidate, str):
        raise ValueError("liquidate")
    since = body.get("liquidate_from")
    if since is not None:
        date.fromisoformat(since)
    return Settings(body["on"], body["from_day"], body["peak_from"], body["tripped"], dict(days),
                    base, liquidate, since)


def load(name: str = "ai1") -> tuple[Settings, str | None]:
    """(settings, why the file cannot be used). Anything unusable is off."""
    try:
        text = settings_path(name).read_text(encoding="utf-8")
    except FileNotFoundError:
        return Settings(), None
    except OSError:
        return Settings(), UNREADABLE
    try:
        return _parse(json.loads(text)), None
    except Exception:
        return Settings(), UNREADABLE


def save(settings: Settings, name: str = "ai1") -> None:
    write_json(settings_path(name), asdict(settings))


def switch_off(name: str = "ai1") -> bool:
    """New buys off (emergency stop, resume, the screen). True when it was on."""
    settings, error = load(name)
    if error or not settings.on:
        return False
    save(replace(settings, on=False, from_day=None), name)
    return True


def switch_off_all() -> bool:
    """Every account's new buys off: what every stop does. One that cannot be written does
    not keep the others on; the error is raised after all were tried."""
    was_on, failed = False, None
    for name in ACCOUNTS:
        try:
            was_on = switch_off(name) or was_on
        except OSError as e:
            failed = e
    if failed is not None:
        raise failed
    return was_on


def values(state: State, days: list[date],
           closes: Callable[[str], pd.Series | None]) -> pd.Series:
    """The account's value at the end of each day: cash after the fills up to it, plus the
    holdings at their last stored close (the fill price where none is stored yet)."""
    fills = sorted(state.fill_ids.values(), key=lambda f: f[5])
    stored: dict[str, pd.Series | None] = {}
    out = []
    for day in days:
        cash = float(state.start_cash)
        held: dict[str, int] = {}
        last_fill: dict[str, tuple[date, float]] = {}
        for order_id, quantity, price, commission, tax, at in fills:
            if kst_day(at) > day:
                continue
            order = state.orders[order_id]
            sign = 1 if order.side == "BUY" else -1
            cash -= sign * quantity * float(price) + float(commission) + float(tax)
            held[order.symbol] = held.get(order.symbol, 0) + sign * quantity
            last_fill[order.symbol] = (kst_day(at), float(price))
        value = cash
        for symbol, quantity in held.items():
            if not quantity:
                continue
            if symbol not in stored:
                stored[symbol] = closes(symbol)
            series = stored[symbol]
            known = None if series is None else series[series.index <= pd.Timestamp(day)].dropna()
            filled_on, price = last_fill[symbol]
            if known is not None and len(known) and known.index[-1].date() >= filled_on:
                price = float(known.iloc[-1])
            value += quantity * price
        out.append(value)
    return pd.Series(out, index=pd.DatetimeIndex([pd.Timestamp(d) for d in days]), dtype=float)


def drawdown(series: pd.Series) -> float:
    """The largest fall from an earlier peak, 0..1."""
    if not len(series):
        return 0.0
    return float((1 - series / series.cummax()).max())
