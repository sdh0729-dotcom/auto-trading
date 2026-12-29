"""Weekly scorecard of the three AI paper accounts beside KODEX200 (read only).

Everything comes from the ledgers and the stored daily bars: no price feed, no order, nothing
sent out. Figures are value at the last stored close against the 5,000,000 start, the same
KODEX200 window (first fill day's open to the last close), the deepest fall from a peak, and the
trade and missed-day counts. Before 60 sessions the figures do not mean anything; the real-money
gates are in docs/superpowers/specs/2026-12-11-real-money-criteria.md."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable

import pandas as pd

from autotrade.app.paper.auto import stored_closes
from autotrade.app.paper.ledger import LedgerError, kst_day
from autotrade.bot import account
from autotrade.data.store import data_root, load_bars

INDEX = "069500"
JUDGE_AFTER = 60                 # sessions before the figures mean anything
CRITERIA = "docs/superpowers/specs/2026-12-11-real-money-criteria.md"


@dataclass(frozen=True)
class Row:
    name: str
    title: str
    start: date | None = None
    sessions: int = 0
    value: float | None = None
    rate: float | None = None
    index_rate: float | None = None
    excess: float | None = None
    drawdown: float | None = None
    buys: int = 0
    sells: int = 0
    missed: int = 0
    broken: str | None = None
    base: int | None = None            # AI-4: the value its +25% is counted from
    liquidate: str | None = None       # AI-4: selling everything now


def measure(name: str, title: str, state, settings: account.Settings,
            index: pd.DataFrame | None, closes: Callable[[str], pd.Series | None],
            today: date) -> Row:
    missed = sum(1 for t in settings.days.values() if str(t).startswith("놓침"))
    fills = sorted(state.fill_ids.values(), key=lambda f: f[5])
    extra = {"base": settings.base, "liquidate": settings.liquidate}
    if not fills:
        return Row(name, title, missed=missed, **extra)
    first = kst_day(fills[0][5])
    buys = sum(1 for f in fills if state.orders[f[0]].side == "BUY")
    sells = len(fills) - buys
    days = ([] if index is None else
            [d for d in index.index.date if first <= d <= today])
    if not days:
        days = [first]
    values = account.values(state, days, closes)
    start = float(state.start_cash)
    value = float(values.iloc[-1])
    series = pd.concat([pd.Series([start]), values.reset_index(drop=True)], ignore_index=True)
    index_rate = None
    if index is not None:
        opened = index[index.index.date == first]
        if len(opened) and days[-1] in set(index.index.date):
            last = index[index.index.date == days[-1]]
            index_rate = float(last["close"].iloc[0]) / float(opened["open"].iloc[0]) - 1
    rate = value / start - 1
    return Row(name, title, start=first, sessions=len(days), value=value, rate=rate,
               index_rate=index_rate,
               excess=None if index_rate is None else rate - index_rate,
               drawdown=account.drawdown(series), buys=buys, sells=sells, missed=missed, **extra)


def collect(today: date, closes: Callable[[str], pd.Series | None] = stored_closes,
            index: pd.DataFrame | None = None) -> list[Row]:
    if index is None:
        index = load_bars("kr", INDEX)
    rows = []
    for name, title in account.ACCOUNTS.items():
        settings, _ = account.load(name)
        try:
            state = account.ledger(name).state()
        except LedgerError as e:
            rows.append(Row(name, title, broken=str(e)))
            continue
        rows.append(measure(name, title, state, settings, index, closes, today))
    return rows


def _pct(x: float | None, signed: bool = False) -> str:
    return "-" if x is None else f"{x * 100:+.1f}%" if signed else f"{x * 100:.1f}%"


def _pp(x: float | None) -> str:
    return "-" if x is None else f"{x * 100:+.1f}%p"


def render(rows: list[Row], today: date) -> str:
    lines = [f"AI 모의 계좌 주간 성적표 ({today.isoformat()} 기준, KODEX200과 같은 기간 비교)",
             f"※ {JUDGE_AFTER}거래일 전의 숫자는 판단에 쓰지 않습니다. 실돈 기준: {CRITERIA}", ""]
    for r in rows:
        if r.broken:
            lines.append(f"{r.title}: 장부를 읽을 수 없습니다 ({r.broken})")
        elif r.start is None:
            lines.append(f"{r.title}: 아직 매수가 없습니다 (놓친 날 {r.missed})")
        else:
            early = " [판단 전]" if r.sessions < JUDGE_AFTER else ""
            lines.append(
                f"{r.title}: {r.start.isoformat()} 시작 · {r.sessions}거래일{early}\n"
                f"  평가 {r.value:,.0f}원 · 수익 {_pct(r.rate, True)} · "
                f"KODEX200 {_pct(r.index_rate, True)} · 차이 {_pp(r.excess)} · "
                f"최대 낙폭 {_pct(r.drawdown)}\n"
                f"  매수 {r.buys}건 · 매도 {r.sells}건 · 놓친 날 {r.missed}"
                + (f"\n  수익 달성 기준 {r.base:,}원" if r.base else "")
                + (f" · {r.liquidate}" if r.liquidate else ""))
    return "\n".join(lines) + "\n"


def write(today: date) -> Path:
    text = render(collect(today), today)
    try:
        from autotrade.bot import ladder

        text += "\n" + ladder.section(today)
    except Exception as e:                      # the scorecard itself never depends on this
        text += f"\n구조 비교(기록)를 만들지 못했습니다 ({type(e).__name__})\n"
    out = data_root() / "logs"
    out.mkdir(parents=True, exist_ok=True)
    for name in (f"weekly-{today.isoformat()}.txt", "weekly-latest.txt"):
        tmp = out / f".{name}.tmp"              # whole file or the old one, never half
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out / name)
    return out / "weekly-latest.txt"
