"""Reading the morning block Muse leaves in the shared log (design 2026-12-23 §7).

The log is written by an LLM, so only a fixed shape is read: the header line
`[YYYY-MM-DD HH:MM] 뮤즈 d4 아침 자료` (today, before 09:00; the LAST such block wins) and
its `picks:` line, which must sit within the two lines under the header. Anything else in the
block is text for people (and, for d5, input to Claude), never an instruction. A `picks:` line
that is malformed in any way is ignored as a whole. The file is only ever opened for reading.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Callable

HEADER = re.compile(r"^\[(\d{4}-\d{2}-\d{2}) (\d{2}):(\d{2})\] 뮤즈 d4 아침 자료$")
ANY_HEADER = re.compile(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}\] ")
CODE = re.compile(r"^[0-9A-Z]{6}$")
MAX_PICKS = 3
MAX_BODY = 60_000
MAX_REASON = 200
LOG = "~/claude-workspace/muse-claude-talk-stock.md"


def log_path() -> Path:
    return Path(os.environ.get("AUTOTRADE_MUSE_LOG", LOG)).expanduser()


@dataclass(frozen=True)
class Morning:
    day: date
    at: time
    picks: tuple[str, ...]
    reasons: dict
    body: str
    digest: str
    problem: str | None = None


def _clean(text: str) -> str:
    return "".join(ch for ch in text if ch.isprintable())[:MAX_REASON].strip()


def _picks(line: str, valid_symbol: Callable[[str], bool]) -> tuple[tuple[str, ...], str | None]:
    raw = line[len("picks:"):].strip()
    if raw.lower() == "none":
        return (), None
    codes = [c.strip() for c in raw.split(",")]
    if not codes or any(not CODE.match(c) for c in codes):
        return (), "picks 줄의 모양이 틀려 무시했습니다"
    codes = list(dict.fromkeys(codes))
    if len(codes) > MAX_PICKS:
        return (), f"picks가 {MAX_PICKS}개를 넘어 줄 전체를 무시했습니다"
    if not all(valid_symbol(c) for c in codes):
        return (), "국내 보통주가 아닌 종목이 있어 줄 전체를 무시했습니다"
    return tuple(codes), None


def read_morning(path: Path, today: date, valid_symbol: Callable[[str], bool]
                 ) -> Morning | None:
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    blocks: list[tuple[time, list[str]]] = []
    i = 0
    while i < len(lines):
        m = HEADER.match(lines[i])
        j = i + 1
        while j < len(lines) and not ANY_HEADER.match(lines[j]):
            j += 1
        if m and date.fromisoformat(m.group(1)) == today:
            at = time(int(m.group(2)), int(m.group(3)))
            if at < time(9, 0):
                blocks.append((at, lines[i:j]))
        i = j
    if not blocks:
        return None
    at, block = blocks[-1]
    digest = hashlib.sha256("\n".join(block).encode("utf-8")).hexdigest()[:16]
    picks, problem, reasons, used = (), None, {}, {0}
    for k in (1, 2):
        if k < len(block) and block[k].startswith("picks:"):
            picks, problem = _picks(block[k], valid_symbol)
            used.add(k)
            n = k + 1
            while n < len(block) and block[n].startswith("- "):
                head, _, why = block[n][2:].partition("|")
                code = head.split()[0] if head.split() else ""
                if code in picks:
                    reasons[code] = _clean(why)
                used.add(n)
                n += 1
            break
    else:
        problem = "picks 줄이 없습니다"
    body = "\n".join(x for n, x in enumerate(block) if n not in used)[:MAX_BODY]
    return Morning(today, at, picks, reasons, body, digest, problem)
