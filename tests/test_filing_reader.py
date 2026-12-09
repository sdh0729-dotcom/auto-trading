"""Daily filing reader: which filings are read, what leaves the Mac, what is kept."""
from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import pytest

from autotrade.disclosure import reader


def filings(rows):
    return pd.DataFrame(rows, columns=["filing_id", "symbol", "corp_code", "filed_date", "title",
                                       "kind", "filer", "remark"])


def row(fid, day="2026-12-08", title="단일판매ㆍ공급계약체결", filer="가나다전자"):
    return (fid, "000001", "0001", pd.Timestamp(day), title, "I", filer, "")


def zipped(text, style="<style>.x{color:red}</style>"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.xml", f"<DOCUMENT>{style}<P>{text}</P></DOCUMENT>".encode("utf-8"))
    return buf.getvalue()


class FakeDart:
    def __init__(self, bodies):
        self.bodies, self.asked = bodies, []

    def document(self, rcept):
        self.asked.append(rcept)
        if self.bodies.get(rcept) is None:
            raise RuntimeError("no body")
        return zipped(self.bodies[rcept])


class FakeClaude:
    """Stands in for the `claude` CLI: records every prompt it is sent."""

    def __init__(self, fail=()):
        self.prompts, self.fail = [], set(fail)

    def __call__(self, prompt, model):
        self.prompts.append((prompt, model))
        if any(f in prompt for f in self.fail):
            raise RuntimeError("claude failed")
        return {"reply": {"direction": 1, "confidence": 4, "key_facts": ["공급계약"],
                          "reason": "대규모 계약"}, "cost": 0.001}


def test_targets_skip_done_corrections_old_days_and_cap():
    f = filings([row("1"), row("2"), row("3", day="2026-12-01"),
                 row("4", title="[기재정정]단일판매ㆍ공급계약체결"), row("5")])
    got = reader.targets(f, done={"2"}, since=pd.Timestamp("2026-12-08"), limit=10)
    assert list(got["filing_id"]) == ["1", "5"]
    assert list(reader.targets(f, set(), pd.Timestamp("2026-12-08"), limit=1)["filing_id"]) == ["1"]


def test_body_text_drops_styles_tags_and_masks_the_company_and_cuts_length():
    text = reader.body_text(FakeDart({"1": "가나다전자 는 계약을 체결했다 " + "가" * 9000}), "1", "가나다전자")
    assert "color:red" not in text and "<" not in text and "가나다전자" not in text
    assert text.startswith("[회사]") and len(text) == reader.BODY_CHARS


def test_read_writes_one_record_per_filing_and_sends_no_company_name(tmp_path):
    claude = FakeClaude()
    out = reader.read_new(filings([row("1"), row("2")]), FakeDart({"1": "가나다전자 계약", "2": "본문"}),
                          tmp_path, since=pd.Timestamp("2026-12-08"), ask=claude)
    lines = [json.loads(x) for x in (tmp_path / "reads.jsonl").read_text("utf-8").splitlines()]
    assert out == {"read": 2, "failed": 0, "left": 0}
    assert {r["filing_id"] for r in lines} == {"1", "2"}
    first = next(r for r in lines if r["filing_id"] == "1")
    assert (first["direction"], first["confidence"], first["model"]) == (1, 4, reader.MODEL)
    assert first["title"] and first["filed_date"] == "2026-12-08" and "cost" in first
    assert all("가나다전자" not in p for p, _ in claude.prompts)
    assert all(m == reader.MODEL for _, m in claude.prompts)


def test_a_filing_is_read_once_and_a_failed_one_is_asked_again(tmp_path):
    f = filings([row("1"), row("2")])
    dart = FakeDart({"1": "본문 하나", "2": "본문 둘"})
    since = pd.Timestamp("2026-12-08")
    first = reader.read_new(f, dart, tmp_path, since, ask=FakeClaude(fail=["본문 둘"]))
    assert first["read"] == 1 and first["failed"] == 1
    second = reader.read_new(f, dart, tmp_path, since, ask=FakeClaude())
    assert second["read"] == 1 and second["failed"] == 0
    ids = [json.loads(x)["filing_id"] for x in (tmp_path / "reads.jsonl").read_text("utf-8").splitlines()]
    assert sorted(ids) == ["1", "2"]
    third = reader.read_new(f, dart, tmp_path, since, ask=FakeClaude())
    assert third["read"] == 0


def test_the_per_run_limit_leaves_the_rest_for_the_next_run(tmp_path):
    f = filings([row(str(i)) for i in range(5)])
    dart = FakeDart({str(i): "본문" for i in range(5)})
    out = reader.read_new(f, dart, tmp_path, pd.Timestamp("2026-12-08"), ask=FakeClaude(), limit=3)
    assert out == {"read": 3, "failed": 0, "left": 2}


def test_a_missing_body_counts_as_failed_not_read(tmp_path):
    out = reader.read_new(filings([row("1")]), FakeDart({"1": None}), tmp_path,
                          pd.Timestamp("2026-12-08"), ask=FakeClaude())
    assert out["read"] == 0 and out["failed"] == 1
    assert not (tmp_path / "reads.jsonl").exists()


def test_the_start_day_is_kept_on_the_first_run_and_never_moves(tmp_path):
    f = filings([row("1", day="2026-12-07"), row("2", day="2026-12-08")])
    assert reader.start_day(tmp_path, f).isoformat()[:10] == "2026-12-08"      # the newest day
    (tmp_path / "start.txt").write_text("2026-12-08")
    later = filings([row("3", day="2026-12-10")])
    assert reader.start_day(tmp_path, later).isoformat()[:10] == "2026-12-08"


def test_the_direction_is_checked_against_the_schema():
    assert reader.SCHEMA["properties"]["direction"]["enum"] == [-1, 0, 1]
    with pytest.raises(ValueError):
        reader.check({"direction": 2, "confidence": 3, "key_facts": [], "reason": "x"})
