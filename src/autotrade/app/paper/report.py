"""The paper report: what each day came to and whether phase 2 has passed.

Pure: it takes the ledger events, the engine's sidecar data, the KRX session clock and the
time, and changes nothing.

The pass rule (global constraints "오류 0건"; controller ruling on which days count). Each KRX
trading day since the paper ledger started is:
- `reset`: it has an incident, or the engine's record of it holds gap minutes or errors (a
  repeating error is one incident in the ledger), watched or not. The streak starts over;
- `counted`: else, cycles ran in at least 50% of its continuous-trading minutes and its bars
  were processed (`eod`: every minute with a position or pending order was then evaluated live
  or replayed, since there are no gap minutes). Clean replay is not a failure;
- `skipped`: else (clean and processed, but not watched enough). Neither counted nor a reset;
- `unprocessed`: its bars could have been processed (close + 30 minutes passed) and were not.
  What happened in it is unknown, so while there is such a day the verdict is held: never a
  pass;
- `pending`: today, until its bars can be processed. Not counted yet.

An incident is dated when it was written. One written on a non-trading day counts against the
next trading day, and ends the streak at once. A qualifying buy is a filled BUY order of a
counted day of the streak whose shares got a protection (registered after its last fill, while
still held). Phase 2 passes with 10 counted days since the last reset holding at least 5
qualifying buys.

Unfilled stops (a stop order that did not fill when it triggered) are shown, not incidents.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from autotrade.app.paper.coverage import continuous_minutes
from autotrade.app.paper.engine import AUCTION_SETTLE, BAR_GRACE
from autotrade.app.paper.ledger import KST, Ledger, kst_day
from autotrade.app.paper.market import KrSession

PASS_DAYS, PASS_BUYS = 10, 5
LIVE_PERCENT = 50                          # of the continuous-trading minutes
SHOWN_DETAILS = 20
KIND_LABELS = {"engine_error": "엔진 오류", "unprotected": "보호 없이 방치",
               "reconcile_mismatch": "장부 불일치", "monitoring_gap": "감시 공백"}
WEEKDAYS = "월화수목금토일"
STATUS_TEXT = {"counted": "세는 날", "reset": "처음부터 다시", "skipped": "건너뜀",
               "pending": "진행 중", "unprocessed": "아직 처리 전", "closed": "휴장일"}
HELD = ("판정 보류: 앱이 아직 처리하지 않은 거래일이 있습니다. 앱을 켜고 장 마감 처리가 끝난 뒤 "
        "다시 확인해 주십시오")
RULE = ("Mac과 앱이 장 시간의 절반 이상 켜져 있던 날만 세고, 오류·감시 공백이 있으면 "
        "처음부터 다시 셉니다")


@dataclass
class DayRow:
    day: date
    trading: bool
    status: str = "closed"                 # counted|reset|skipped|unprocessed|pending|closed
    why: str = ""                          # the reason, in Korean
    incidents: dict = field(default_factory=dict)
    buys: int = 0
    protected_buys: int = 0
    auto_buys: int = 0                     # sent by a rule: not part of the verdict
    protections: int = 0
    unfilled_stops: int = 0
    gap_minutes: int = 0
    no_trade_minutes: int = 0              # no bar (no trade, a halt) but watched live: fine
    errors: int = 0
    in_streak: bool = False                # one of the days counted since the last reset


@dataclass
class Report:
    now: datetime
    days: list[DayRow]
    streak: int
    buys: int
    passed: bool
    details: list[tuple]                   # (at, kind, detail), oldest first
    unprocessed: bool = False              # a trading day awaits processing: no verdict


def read_events(ledger: Ledger) -> list[dict]:
    """Every ledger event, oldest first (the whole file is checked: LedgerError)."""
    return ledger.events(sys.maxsize)[::-1]


def _at(event: dict) -> datetime:
    return datetime.fromisoformat(event["at"]).astimezone(KST)


@dataclass
class _Facts:
    incidents: list = field(default_factory=list)            # (at, kind, detail)
    buys: dict = field(default_factory=dict)                 # order id -> first fill day
    protected: set = field(default_factory=set)              # order ids
    protections: Counter = field(default_factory=Counter)    # per day
    unfilled: Counter = field(default_factory=Counter)       # per day


def _facts(events: list[dict]) -> _Facts:
    f = _Facts()
    orders: dict[str, tuple[str, str]] = {}      # order id -> (symbol, side)
    held: Counter = Counter()
    waiting: dict[str, set] = {}                 # symbol -> filled buys without protection
    protection_symbol: dict[str, str] = {}
    triggered: dict[str, date] = {}              # stop order id -> trigger day
    filled_at: set = set()                       # (order id, at) of every fill
    for e in events:
        kind = e["type"]
        if kind == "incident":
            f.incidents.append((_at(e), e["kind"], re.sub(r"^\[[^\]]*\] ", "",
                                                          e.get("detail", ""))))
        elif kind == "order_created":
            orders[e["order_id"]] = (e["symbol"], e["side"])
        elif kind == "order_fill":
            oid = e["order_id"]
            symbol, side = orders[oid]
            filled_at.add((oid, e["at"]))
            if side == "BUY":
                held[symbol] += e["quantity"]
                f.buys.setdefault(oid, _at(e).date())
                waiting.setdefault(symbol, set()).add(oid)
                f.protected.discard(oid)         # a later fill needs its own protection
            else:
                held[symbol] -= e["quantity"]
                if held[symbol] <= 0:
                    waiting.pop(symbol, None)
        elif kind == "protection_registered":
            protection_symbol[e["protection_id"]] = e["symbol"]
            f.protections[_at(e).date()] += 1
            f.protected |= waiting.pop(e["symbol"], set())
        elif kind == "protection_triggered":
            oid = f"paper-{e['seq']}"            # the ledger's id for the triggered order
            orders[oid] = (protection_symbol[e["protection_id"]], "SELL")
            if e["leg"] == "second":
                triggered[oid] = e["at"]
    for oid, at in triggered.items():
        if (oid, at) not in filled_at:
            f.unfilled[datetime.fromisoformat(at).astimezone(KST).date()] += 1
    return f


def _judge(row: DayRow, carried: bool, engine_data: dict, session: KrSession,
           now: datetime) -> None:
    """Set a trading day's status and why. `carried`: an incident or error of the non-trading
    days before it counts against it."""
    day = row.day
    bad = []
    if row.incidents:
        bad.append("사고 " + ", ".join(f"{KIND_LABELS.get(k, k)} {n}건"
                                     for k, n in sorted(row.incidents.items())))
    if row.errors:
        bad.append(f"엔진 오류 {row.errors}회")
    if row.gap_minutes:
        bad.append(f"감시하지 못한 분 {row.gap_minutes}분")
    if carried:
        bad.append("앞선 휴장일에 기록된 사고·오류")
    if bad:
        row.status, row.why = "reset", ", ".join(bad)
        return
    hours = session.for_day(day)
    cover = engine_data.get("days", {}).get(day.isoformat(), {}).get("_engine", {})
    expected = len(continuous_minutes(session, hours.open, hours.continuous_end))
    minutes = cover.get("session_minutes", 0)
    eod = engine_data.get("eod")
    watched = minutes * 100 >= expected * LIVE_PERCENT
    processed = eod is not None and date.fromisoformat(eod) >= day
    seen = f"정규장 {expected}분 중 {minutes}분 감시"
    if processed and watched:
        row.status, row.why = "counted", seen
    elif processed:
        row.status = "skipped"
        row.why = f"{seen}(절반 미만)" if cover else "앱이 감시한 기록 없음"
    elif now < hours.close + AUCTION_SETTLE + BAR_GRACE:       # only today can be
        row.status, row.why = "pending", f"{seen}, 장 마감 처리 전"
    else:
        row.status = "unprocessed"
        row.why = f"{seen}, 앱을 켜면 처리합니다" if cover else "앱을 켜면 처리합니다"


def build_report(events: list[dict], engine_data: dict, session: KrSession,
                 now: datetime, auto_orders: frozenset | set = frozenset()) -> Report:
    """`auto_orders`: client order ids of the buys the automatic rules sent. The verdict
    counts the user's own buys only."""
    now = now.astimezone(KST)
    if not events:
        return Report(now, [], 0, 0, False, [])
    facts = _facts(events)
    automatic = {e["order_id"] for e in events
                 if e["type"] == "order_created" and e["client_order_id"] in auto_orders}
    auto_days = Counter(d for o, d in facts.buys.items() if o in automatic)
    facts.buys = {o: d for o, d in facts.buys.items() if o not in automatic}
    first, today = kst_day(_at(events[0])), now.date()
    incidents: dict[date, Counter] = {}
    for at, kind, _ in facts.incidents:
        incidents.setdefault(at.date(), Counter())[kind] += 1

    days: list[DayRow] = []
    run: list[DayRow] = []                  # the counted days since the last reset
    carried = False                         # from non-trading days, not yet given to a day
    day = first
    while day <= today:
        trading = session.for_day(day) is not None
        row = DayRow(day, trading, incidents=dict(incidents.get(day, {})),
                     buys=sum(1 for d in facts.buys.values() if d == day),
                     protected_buys=sum(1 for o, d in facts.buys.items()
                                        if d == day and o in facts.protected),
                     auto_buys=auto_days[day],
                     protections=facts.protections[day],
                     unfilled_stops=facts.unfilled[day])
        per_symbol = engine_data.get("days", {}).get(day.isoformat(), {})
        row.gap_minutes = sum(v.get("gap_minutes", 0) for k, v in per_symbol.items()
                              if k != "_engine")
        row.no_trade_minutes = sum(v.get("no_trade_minutes", 0) for k, v in per_symbol.items()
                                   if k != "_engine")
        row.errors = per_symbol.get("_engine", {}).get("errors", 0)
        if trading:
            _judge(row, carried, engine_data, session, now)
            carried = False
            if row.status == "reset":
                run = []
            elif row.status == "counted":
                run.append(row)
        else:
            carried = carried or bool(row.incidents or row.errors or row.gap_minutes)
        if trading or row.incidents or row.errors:
            days.append(row)
        day += timedelta(days=1)
    if carried:                             # e.g. written on the weekend: ends it now
        run = []
    for row in run:
        row.in_streak = True
    buys = sum(r.protected_buys for r in run)
    eod = engine_data.get("eod")
    done = date.fromisoformat(eod) if eod else None
    # also a day already marked `reset`: processing it may still add to later days
    unprocessed = any(
        r.trading and (done is None or done < r.day)
        and now >= session.for_day(r.day).close + AUCTION_SETTLE + BAR_GRACE for r in days)
    passed = not unprocessed and len(run) >= PASS_DAYS and buys >= PASS_BUYS
    return Report(now, days, len(run), buys, passed,
                  sorted(facts.incidents, key=lambda i: i[0]), unprocessed)


def _day(day: date) -> str:
    return f"{day:%m-%d}({WEEKDAYS[day.weekday()]})"


def _line(row: DayRow) -> str:
    if row.trading:
        parts = [_day(row.day), f"{STATUS_TEXT[row.status]}({row.why})"]
    else:
        parts = [_day(row.day), "휴장일(여기의 사고·오류는 다음 거래일에 셉니다)"]
        if row.incidents:
            parts.append("사고: " + ", ".join(f"{KIND_LABELS.get(k, k)} {n}"
                                            for k, n in sorted(row.incidents.items())))
    parts.append(f"매수 {row.buys}건(보호 {row.protected_buys}건)")
    if row.auto_buys:
        parts.append(f"자동 매수 {row.auto_buys}건(판정 제외)")
    parts.append(f"보호 등록 {row.protections}회")
    parts.append(f"손절 미체결 {row.unfilled_stops}건")
    if row.no_trade_minutes:
        parts.append(f"거래 없던 분 {row.no_trade_minutes}분(현재가로 감시함, 공백 아님)")
    if row.in_streak:
        parts.append("[합계에 포함]")
    return " · ".join(parts)


def render(report: Report) -> str:
    out = [f"모의 운용 보고 ({report.now:%Y-%m-%d %H:%M} 기준)", ""]
    if not report.days:
        out.append("모의 장부에 아직 기록이 없습니다. 첫 모의 주문을 한 날부터 셉니다.")
    else:
        out.extend(_line(row) for row in report.days)
    if report.details:
        out += ["", f"사고 내용(최근 {SHOWN_DETAILS}건까지)"]
        out.extend(f"  {at:%m-%d %H:%M} {KIND_LABELS.get(kind, kind)}: {detail}"
                   for at, kind, detail in report.details[-SHOWN_DETAILS:])
    out += ["",
            f"세는 거래일(마지막으로 처음부터 다시 센 뒤) {report.streak} / {PASS_DAYS}",
            f"그 날들의 보호 매도가 걸린 모의 매수 {report.buys} / {PASS_BUYS}",
            HELD if report.unprocessed
            else "판정: 통과" if report.passed else "판정: 아직 통과가 아닙니다"]
    if report.passed:
        out.append("통과해도 실전 주문은 켜지지 않습니다. 실전 주문 기능은 아직 없습니다.")
    out += ["",
            f"기준: {RULE}.",
            "건너뛴 날은 세지도, 처음부터 다시 세지도 않습니다. 그 날의 매수는 세지 않습니다.",
            "손절 미체결은 사고가 아닙니다."]
    return "\n".join(out)


__all__ = ["DayRow", "Report", "build_report", "read_events", "render", "PASS_DAYS",
           "PASS_BUYS"]
