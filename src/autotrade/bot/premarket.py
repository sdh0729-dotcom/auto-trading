"""d2's list: the stocks with a good filing from before today's open.

DART gives a filing's DAY, not its time. "Before the open" is therefore: filed today (the
list is read at the first step of the session) plus yesterday's filings that were not on the
list d2 saved yesterday when its day ended (about 11:50) (filed after that). Without that saved list only today's
filings count, and the account says so. Titles are matched, never read as instructions.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

INCLUDE = [re.compile(p) for p in (
    r"단일판매[ㆍ·]?공급계약체결", r"자기주식취득(신탁계약체결)?결정", r"무상증자결정",
    r"신규시설투자", r"특허권취득", r"기술이전", r"잠정\)?실적|영업\(잠정\)실적",
    r"현금[ㆍ·]?현물배당결정|현금배당결정", r"타법인주식및출자증권취득결정")]
EXCLUDE = [re.compile(p) for p in (
    r"유상증자결정", r"유무상증자결정", r"(전환사채권|신주인수권부사채권|교환사채권)발행결정",
    r"철회", r"정정")]
KINDS = ("B", "I")                    # 주요사항보고, 거래소공시


def classify_title(title: str) -> str | None:
    """The matched kind, or None. Exclusions win; a title starting with `[` is a correction."""
    t = re.sub(r"\s+", "", str(title))
    if t.startswith("[") or any(p.search(t) for p in EXCLUDE):
        return None
    for p in INCLUDE:
        if p.search(t):
            return p.pattern
    return None


def fetch_day(dart, day: date) -> list[dict]:
    rows = []
    for kind in KINDS:
        rows += dart.list_day(day, kind)
    return rows


def _symbol(row: dict) -> str | None:
    code = str(row.get("stock_code") or "").strip()
    return code if re.fullmatch(r"\d{6}", code) else None


def candidates(dart, today: date, previous: date, seen: set[str] | None) -> list[dict]:
    """[{symbol, title, rcept_no}] with one (the first) good filing per stock."""
    rows = fetch_day(dart, today)
    if seen is not None:
        rows += [r for r in fetch_day(dart, previous) if r.get("rcept_no") not in seen]
    out: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: str(r.get("rcept_no"))):
        sym = _symbol(r)
        if sym and sym not in out and classify_title(r.get("report_nm", "")):
            out[sym] = {"symbol": sym, "title": str(r["report_nm"]), "rcept_no": r["rcept_no"]}
    return list(out.values())


def seen_path(root: Path, day: date) -> Path:
    return root / f"seen-{day.isoformat()}.json"


def save_seen(root: Path, dart, day: date) -> None:
    ids = sorted({str(r["rcept_no"]) for r in fetch_day(dart, day)})
    root.mkdir(parents=True, exist_ok=True)
    seen_path(root, day).write_text(json.dumps(ids), encoding="utf-8")


def load_seen(root: Path, day: date) -> set[str] | None:
    try:
        return set(json.loads(seen_path(root, day).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None
