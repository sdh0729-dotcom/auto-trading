"""AI summaries of a stock's latest filings: 호재 / 악재 / 중립 plus one line.

Two sources, never a price:
1. data/kr/filing-reads/reads.jsonl (what Claude made of each new DART filing, written by the
   daily job): used first, read only.
2. Gemini, only when the user presses the summary button (a POST with the CSRF token), only for
   filings without a read, and the answer is kept in data/app/filing-summaries.json so the same
   filing is never asked twice. What leaves this Mac: the company name, its code, and the
   filing's title (public DART text). No Toss or KRX price, change, score, rank, holding or
   amount is ever put in a prompt. The key is read from the environment variable
   GEMINI_API_KEY only; it is never logged, stored or shown. At most DAILY_LIMIT calls a day,
   each with a timeout; a failure shows only "요약 실패".

The library (`google-genai`, optional extra `gemini`) is imported only when a call is made;
without it or without the key the button is off and says why."""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from datetime import date
from pathlib import Path
from typing import Callable

from autotrade.data.store import data_root

# One place for the model (the mini app's choice, see its backend/services/claude_ai.py).
GEMINI_MODEL = "models/gemini-3.5-flash"
KEY_ENV = "GEMINI_API_KEY"
DAILY_LIMIT = 50
TIMEOUT_S = 20
SHOWN = 5                       # filings summarized per stock
LINE_CHARS = 120
DISCLAIMER = "이 요약은 AI가 만든 참고 정보이며 투자 권유가 아닙니다"
LABELS = {1: "호재", 0: "중립", -1: "악재"}
ANSWER_RE = re.compile(r"\s*(?:\[\s*(호재|악재|중립)\s*\]|(호재|악재|중립)\s*[:：\-])\s*(\S.*)", re.S)
log = logging.getLogger(__name__)
_lock = threading.Lock()
_reads_cache: tuple[tuple, dict[str, dict]] | None = None


def reads_path() -> Path:
    return data_root() / "kr" / "filing-reads" / "reads.jsonl"


def cache_path() -> Path:
    return data_root() / "app" / "filing-summaries.json"


def one_line(text: str) -> str:
    """The first sentence of `text`, cut to LINE_CHARS."""
    text = " ".join(str(text).split())
    first = re.split(r"(?<=[.!?。])\s+", text, maxsplit=1)[0] if text else ""
    first = first or text
    return first if len(first) <= LINE_CHARS else first[:LINE_CHARS - 1] + "…"


# ---------------------------------------------------------------- Claude's reads (existing)
def load_reads() -> dict[str, dict]:
    """filing_id -> the read record; {} without the file. Re-read only when it changes."""
    global _reads_cache
    path = reads_path()
    try:
        stat = path.stat()
    except OSError:
        return {}
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    with _lock:
        if _reads_cache is not None and _reads_cache[0] == key:
            return _reads_cache[1]
    found: dict[str, dict] = {}
    try:
        for line in path.read_text("utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and isinstance(rec.get("filing_id"), str):
                found[rec["filing_id"]] = rec
    except OSError:
        return {}
    with _lock:
        _reads_cache = (key, found)
    return found


def from_read(rec: dict) -> dict | None:
    if rec.get("direction") not in LABELS or isinstance(rec.get("direction"), bool):
        return None
    facts = rec.get("key_facts") if isinstance(rec.get("key_facts"), list) else []
    text = rec.get("reason") if isinstance(rec.get("reason"), str) and rec["reason"].strip() \
        else (facts[0] if facts and isinstance(facts[0], str) else "")
    if not text:
        return None
    conf = rec.get("confidence")
    return {"label": LABELS[rec["direction"]], "line": one_line(text), "source": "claude",
            "confidence": conf if isinstance(conf, int) and 1 <= conf <= 5 else None}


# ---------------------------------------------------------------- Gemini results (local file)
def _load_cache() -> dict:
    try:
        raw = json.loads(cache_path().read_text("utf-8"))
    except (OSError, ValueError):
        return {"summaries": {}, "calls": {}}
    if not isinstance(raw, dict):
        return {"summaries": {}, "calls": {}}
    summaries = raw.get("summaries") if isinstance(raw.get("summaries"), dict) else {}
    calls = raw.get("calls") if isinstance(raw.get("calls"), dict) else {}
    return {"summaries": summaries, "calls": calls}


def _save_cache(data: dict) -> None:
    p = cache_path()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.", suffix=".tmp")   # 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def calls_today(today: date) -> int:
    value = _load_cache()["calls"].get(today.isoformat(), 0)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _stored(filing_id: str) -> dict | None:
    got = _load_cache()["summaries"].get(filing_id)
    if (isinstance(got, dict) and got.get("label") in LABELS.values()
            and isinstance(got.get("line"), str)):
        return {"label": got["label"], "line": got["line"], "source": "gemini",
                "confidence": None}
    return None


# ---------------------------------------------------------------- Gemini call
def status(today: date, ask: Callable | None = None) -> tuple[bool, str]:
    """(can ask Gemini now, why not). `ask` is a test double: then no key or library is needed."""
    if ask is None:
        if not os.environ.get(KEY_ENV):
            return False, "키 없음: 환경변수 GEMINI_API_KEY가 없어 요약 만들기는 꺼져 있습니다"
        try:
            import google.genai  # noqa: F401
        except ImportError:
            return False, "라이브러리 없음: `uv sync --extra gemini` 뒤에 켜집니다"
    if calls_today(today) >= DAILY_LIMIT:
        return False, f"하루 {DAILY_LIMIT}건 한도를 다 썼습니다"
    return True, ""


def _gemini_ask(prompt: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ[KEY_ENV],
                          http_options=types.HttpOptions(timeout=TIMEOUT_S * 1000))
    answer = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return (answer.text or "").strip()


def prompt_for(name: str, symbol: str, title: str) -> str:
    """The whole text that is sent: public facts only (company, code, filing title)."""
    return ("다음 DART 공시 제목을 투자자 관점에서 호재, 악재, 중립 중 하나로 분류하고 한 줄로 "
            "요약하세요. 투자 권유 표현은 쓰지 마세요. 제목에 없는 사실은 지어내지 마세요. "
            "형식: [호재|악재|중립] 한 줄 요약\n\n"
            f"회사: {name} ({symbol})\n공시 제목: {title}")


def parse_answer(text: str) -> tuple[str, str] | None:
    found = ANSWER_RE.fullmatch(text or "")
    if not found:
        return None
    line = one_line(found.group(3))
    return (found.group(1) or found.group(2), line) if line else None


def summarize_missing(filings: list[dict], name: str, symbol: str, today: date,
                      ask: Callable[[str], str] | None = None) -> dict:
    """Ask Gemini about the filings (dicts with filing_id and title) that have neither a read
    nor a stored summary. Returns {"done", "failed", "stopped": None | reason}. A call is
    counted before it is made (a failure counts too) and stops at DAILY_LIMIT."""
    ok, why = status(today, ask)
    if not ok:
        return {"done": 0, "failed": 0, "stopped": why}
    reads = load_reads()
    done = failed = 0
    stopped = None
    for f in filings[:SHOWN]:
        fid = f.get("filing_id")
        if not fid or (fid in reads and from_read(reads[fid])) or _stored(fid):
            continue
        with _lock:
            data = _load_cache()
            used = data["calls"].get(today.isoformat(), 0)
            if not isinstance(used, int) or isinstance(used, bool):
                used = 0
            if used >= DAILY_LIMIT:
                stopped = f"하루 {DAILY_LIMIT}건 한도를 다 썼습니다"
                break
            data["calls"] = {today.isoformat(): used + 1}      # older days are dropped
            _save_cache(data)
        try:
            parsed = parse_answer((ask or _gemini_ask)(prompt_for(name, symbol, f["title"])))
        except Exception as e:
            log.warning("a filing summary failed: %s", type(e).__name__)   # never the message
            parsed = None
        if parsed is None:
            failed += 1
            continue
        with _lock:
            data = _load_cache()
            data["summaries"][fid] = {"label": parsed[0], "line": parsed[1],
                                      "at": today.isoformat()}
            _save_cache(data)
        done += 1
    return {"done": done, "failed": failed, "stopped": stopped}


# ---------------------------------------------------------------- what the page shows
def panel(filings: list[dict] | None, today: date, ask: Callable | None = None) -> dict | None:
    """{"items": [{title, filed_date, summary or None}], "missing": n, "can_ask", "why"}
    for the latest SHOWN filings; None when the filings could not be read."""
    if filings is None:
        return None
    reads = load_reads()
    items, missing = [], 0
    for f in filings[:SHOWN]:
        fid = f.get("filing_id") or ""
        rec = reads.get(fid)
        summary = (from_read(rec) if rec else None) or _stored(fid)
        missing += summary is None and bool(fid)
        items.append({"title": f.get("title"), "filed_date": f.get("filed_date"),
                      "summary": summary})
    can, why = status(today, ask)
    return {"items": items, "missing": missing, "can_ask": can and missing > 0, "why": why,
            "left": max(0, DAILY_LIMIT - calls_today(today))}
