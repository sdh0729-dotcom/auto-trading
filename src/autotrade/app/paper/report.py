"""The paper report: what each day came to and whether phase 2 has passed.

Pure: it takes the ledger events, the engine's sidecar data, the KRX session clock and the
time, and changes nothing.

The pass rule (global constraints "오류 0건", made precise here, never looser):
- a KRX trading day is CONFIRMED (`covered`) when the engine's first cycle that day was at or
  before the open, its last at or after close + 30 minutes (when the day's bars are final),
  cycles ran in at least 90% of the continuous-trading minutes, and the day's bars were
  processed (`eod`). Today is `pending` until then: neither counted nor a break;
- the streak is the run of consecutive confirmed, clean KRX days, from the day the paper
  ledger started. A day is not clean when an incident is attributed to it, or the engine's
  record of it holds gap minutes or errors (a repeating error is one incident in the ledger).
  An unconfirmed day breaks the streak too;
- an incident is dated when it was written. One written on a non-trading day counts against
  the next trading day, and ends the streak at once;
- a qualifying buy is a filled BUY order of a streak day whose shares got a protection
  (registered after its last fill, while still held);
- phase 2 passes with a streak of 10 days holding at least 5 qualifying buys.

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
COVERED_PERCENT = 90                       # of the continuous-trading minutes
PENDING_MARGIN = timedelta(minutes=5)      # today stays "pending" this long after settling
SHOWN_DETAILS = 20
KIND_LABELS = {"engine_error": "엔진 오류", "unprotected": "보호 없이 방치",
               "reconcile_mismatch": "장부 불일치", "monitoring_gap": "감시 공백"}
WEEKDAYS = "월화수목금토일"


@dataclass
class DayRow:
    day: date
    trading: bool
    status: str = "closed"                 # covered | uncovered | pending | closed
    why: str = ""                          # why it is not confirmed
    incidents: dict = field(default_factory=dict)
    buys: int = 0
    protected_buys: int = 0
    protections: int = 0
    unfilled_stops: int = 0
    gap_minutes: int = 0
    errors: int = 0
    counted: bool = False                  # part of the current streak


@dataclass
class Report:
    now: datetime
    days: list[DayRow]
    streak: int
    buys: int
    passed: bool
    details: list[tuple]                   # (at, kind, detail), oldest first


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


def _judge(row: DayRow, engine_data: dict, session: KrSession, now: datetime) -> None:
    """Set the day's status (covered / uncovered / pending) and why."""
    day = row.day
    hours = session.for_day(day)
    cover = engine_data.get("days", {}).get(day.isoformat(), {}).get("_engine", {})
    settled = hours.close + AUCTION_SETTLE + BAR_GRACE
    eod = engine_data.get("eod")
    expected = len(continuous_minutes(session, hours.open, hours.continuous_end))
    why = []
    if not cover:
        why.append("앱이 감시한 기록 없음")
    else:
        if datetime.fromisoformat(cover["first"]) > hours.open:
            why.append(f"장 시작({hours.open:%H:%M}) 뒤에 켜짐")
        if datetime.fromisoformat(cover["last"]) < settled:
            why.append(f"{settled:%H:%M} 전에 꺼짐")
        minutes = cover.get("session_minutes", 0)
        if minutes * 100 < expected * COVERED_PERCENT:
            why.append(f"정규장 {expected}분 중 {minutes}분만 감시")
    if eod is None or date.fromisoformat(eod) < day:
        why.append("장 마감 처리 전")
    if not why:
        row.status = "covered"
    elif day == now.astimezone(KST).date() and now < settled + PENDING_MARGIN:
        row.status = "pending"
    else:
        row.status, row.why = "uncovered", ", ".join(why)


def build_report(events: list[dict], engine_data: dict, session: KrSession,
                 now: datetime) -> Report:
    now = now.astimezone(KST)
    if not events:
        return Report(now, [], 0, 0, False, [])
    facts = _facts(events)
    first, today = kst_day(_at(events[0])), now.date()
    incidents: dict[date, Counter] = {}
    for at, kind, _ in facts.incidents:
        incidents.setdefault(at.date(), Counter())[kind] += 1

    days: list[DayRow] = []
    run: list[DayRow] = []                  # the confirmed clean days of the streak
    unattributed = False                    # an incident not yet given to a trading day
    day = first
    while day <= today:
        trading = session.for_day(day) is not None
        row = DayRow(day, trading, incidents=dict(incidents.get(day, {})),
                     buys=sum(1 for d in facts.buys.values() if d == day),
                     protected_buys=sum(1 for o, d in facts.buys.items()
                                        if d == day and o in facts.protected),
                     protections=facts.protections[day],
                     unfilled_stops=facts.unfilled[day])
        per_symbol = engine_data.get("days", {}).get(day.isoformat(), {})
        row.gap_minutes = sum(v.get("gap_minutes", 0) for k, v in per_symbol.items()
                              if k != "_engine")
        row.errors = per_symbol.get("_engine", {}).get("errors", 0)
        unattributed = unattributed or bool(row.incidents)
        if trading:
            _judge(row, engine_data, session, now)
            dirty = unattributed or row.gap_minutes or row.errors
            unattributed = False
            if dirty or row.status == "uncovered":
                run = []
            elif row.status == "covered":
                run.append(row)
        if trading or row.incidents:
            days.append(row)
        day += timedelta(days=1)
    if unattributed:                        # e.g. written on the weekend: ends it now
        run = []
    for row in run:
        row.counted = True
    buys = sum(r.protected_buys for r in run)
    return Report(now, days, len(run), buys, len(run) >= PASS_DAYS and buys >= PASS_BUYS,
                  sorted(facts.incidents, key=lambda i: i[0]))


def _day(day: date) -> str:
    return f"{day:%m-%d}({WEEKDAYS[day.weekday()]})"


def _line(row: DayRow) -> str:
    if not row.trading:
        state = "휴장일"
    elif row.status == "covered":
        state = "확인됨"
    elif row.status == "pending":
        state = "진행 중"
    else:
        state = f"확인 안 됨({row.why})"
    parts = [_day(row.day), state]
    if row.incidents:
        parts.append("사고: " + ", ".join(f"{KIND_LABELS.get(k, k)} {n}"
                                        for k, n in sorted(row.incidents.items())))
    else:
        parts.append("사고 없음")
    parts.append(f"매수 {row.buys}건(보호 {row.protected_buys}건)")
    parts.append(f"보호 등록 {row.protections}회")
    parts.append(f"손절 미체결 {row.unfilled_stops}건")
    if row.gap_minutes:
        parts.append(f"감시 못 한 시간 {row.gap_minutes}분")
    if row.errors:
        parts.append(f"엔진 오류 발생 {row.errors}회")
    if row.counted:
        parts.append("[연속에 포함]")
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
            f"연속 무사고 거래일 {report.streak} / {PASS_DAYS}",
            f"그 기간의 보호 매도가 걸린 모의 매수 {report.buys} / {PASS_BUYS}",
            "판정: 통과" if report.passed else "판정: 아직 통과가 아닙니다"]
    if report.passed:
        out.append("통과해도 실전 주문은 켜지지 않습니다. 실전 주문 기능은 아직 없습니다.")
    out += ["",
            "기준: 앱이 장 시작 전부터 장 마감 30분 뒤까지 켜져 있고 정규장 시간의 90% 이상을 "
            "감시한 날만 '확인됨'입니다.",
            "사고가 있거나 확인 안 된 거래일이 끼면 0일부터 다시 셉니다. 손절 미체결은 사고가 "
            "아닙니다."]
    return "\n".join(out)


__all__ = ["DayRow", "Report", "build_report", "read_events", "render", "PASS_DAYS",
           "PASS_BUYS"]
