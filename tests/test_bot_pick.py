"""`lab bot pick`: what Claude is given, what of its answer is kept, and when it is not asked.
The CLI and DART are fakes; the score file, filings and AI-2 ledger are real files."""
from __future__ import annotations

import json
import os
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from autotrade.bot import account, paths, pick
from autotrade.config import repo_root
from autotrade.disclosure import store

TODAY = date(2026, 12, 2)
ASOF = date(2026, 12, 1)
# in rank order, which is the reverse of the code order
CODES = ["000005", "000004", "000003", "000002", "000001"]


class Dart:
    def corp_codes(self):
        return pd.DataFrame({"corp_code": [f"c{c}" for c in CODES],
                             "stock_code": CODES,
                             "corp_name": [f"다트{c[-1]}" for c in CODES]})


class Claude:
    def __init__(self, reply=None, error=None):
        self.reply = reply if reply is not None else {"buys": [], "skips": []}
        self.error, self.prompts = error, []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return {"reply": self.reply, "models": [pick.MODEL], "cost_usd": 0.01}


def score_file(codes=CODES, asof=ASOF):
    path = paths.scores_dir() / f"{asof.isoformat()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"asof": asof.isoformat(), "version": paths.VERSION, "top": [
        {"rank": i + 1, "symbol": s, "name": f"저장{s}", "score": 0.987654 - i / 100}
        for i, s in enumerate(codes)]}), encoding="utf-8")


def filing(symbol, day, title, n):
    return {"filing_id": f"{n}", "symbol": symbol, "corp_code": f"c{symbol}",
            "filed_date": day, "title": title, "kind": "B", "filer": "홍길동제출인",
            "remark": "비고값"}


@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADE_DATA", str(tmp_path / "data"))
    score_file()
    store.append_filings("kr", pd.DataFrame([
        filing("000001", date(2026, 11, 30), "자기주식취득결정", 1),
        filing("000001", date(2026, 6, 1), "아주오래된공시", 2),
        filing("000002", TODAY, "오늘나온공시", 3),
        filing("000003", date(2026, 11, 2), "유상증자결정", 4)]))
    account.save(account.Settings(on=True, from_day=TODAY.isoformat()), "ai2")


def run(claude, **kwargs):
    return pick.run(TODAY, call=claude, dart=Dart(), **kwargs)


def test_only_names_codes_titles_and_dates_in_code_order():
    claude = Claude()
    run(claude)
    prompt = claude.prompts[0]
    assert [prompt.index(f"다트{n}") for n in "12345"] == sorted(
        prompt.index(f"다트{n}") for n in "12345")
    assert "2026-11-30 자기주식취득결정" in prompt and "유상증자결정" in prompt
    for hidden in ("저장0", "0.98", "0.97", "홍길동제출인", "비고값", "아주오래된공시",
                   "오늘나온공시", "rank", "score", "순위"):
        assert hidden not in prompt


def test_the_answer_is_checked_before_it_is_kept():
    account.ledger("ai2").append({"type": "incident", "kind": "engine_error", "detail": "x"})
    claude = Claude({"buys": [{"symbol": "000002", "reason": "가"},
                              {"symbol": "999999", "reason": "후보 밖"},
                              {"symbol": "000002", "reason": "중복"},
                              {"symbol": "000004", "reason": "x" * 999},
                              {"symbol": "000001", "reason": "다"},
                              {"symbol": "000003", "reason": "네 번째"},
                              "not a row"],
                     "skips": [{"symbol": "000005", "reason": "공시"},
                               {"symbol": "999999", "reason": "?"}]})
    out = run(claude)
    assert [b["symbol"] for b in out["buys"]] == ["000002", "000004", "000001"]
    assert len(out["buys"][1]["reason"]) == pick.REASON
    assert [s["symbol"] for s in out["skips"]] == ["000005"]
    assert len(out["dropped"]) == 5
    saved = json.loads((paths.picks_dir() / f"{ASOF}.json").read_text(encoding="utf-8"))
    assert saved == out
    assert saved["asof"] == ASOF.isoformat() and saved["score_version"] == paths.VERSION
    assert saved["prompt_version"] == paths.PROMPT_VERSION and saved["model"] == pick.MODEL
    assert saved["prompt"] == claude.prompts[0] and saved["reply"] == claude.reply


def test_a_stored_pick_is_not_asked_again():
    first = run(Claude({"buys": [{"symbol": "000001", "reason": "가"}], "skips": []}))
    second = Claude()
    assert run(second) == first and not second.prompts


def test_not_asked_while_off_unless_forced():
    account.switch_off("ai2")
    claude = Claude()
    assert run(claude) is None and not claude.prompts
    assert run(claude, force=True)["buys"] == [] and len(claude.prompts) == 1


@pytest.mark.parametrize("claude", [
    Claude(error=pick.PickFailed("claude 종료 코드 1")),
    Claude(reply={"buys": "000001", "skips": []}),
    Claude(reply={"skips": []}),
])
def test_a_failure_leaves_no_pick_and_says_why(claude):
    with pytest.raises(pick.PickFailed):
        run(claude)
    assert not list(paths.picks_dir().glob("*.json"))
    log = (account.root("ai2") / "log.jsonl").read_text(encoding="utf-8")
    assert "Claude 선택 실패" in log


def test_a_candidate_without_a_dart_name_is_left_out():
    score_file([*CODES, "123456"])
    claude = Claude({"buys": [{"symbol": "123456", "reason": "?"}], "skips": []})
    out = run(claude)
    assert "123456" not in claude.prompts[0] and out["buys"] == [] and len(out["dropped"]) == 1


def test_no_score_is_a_failure():
    (paths.scores_dir() / f"{ASOF}.json").unlink()
    with pytest.raises(pick.PickFailed):
        run(Claude())


def result(structured, **extra):
    body = {"is_error": False, "structured_output": structured, "total_cost_usd": 0.02,
            "modelUsage": {pick.MODEL: {}}, **extra}
    return subprocess.CompletedProcess([], 0, json.dumps(body), "")


def test_claude_is_called_without_tools_settings_or_secrets(monkeypatch):
    monkeypatch.setenv("DART_API_KEY", "secret-key")
    seen = {}

    def runner(args, **kwargs):
        seen.update(args=args, listed=os.listdir(kwargs["cwd"]), **kwargs)
        return result({"buys": [], "skips": []})

    got = pick.call_claude("질문", runner=runner)
    assert got == {"reply": {"buys": [], "skips": []}, "models": [pick.MODEL], "cost_usd": 0.02}
    args = seen["args"]
    for flag in ("-p", "--safe-mode", "--strict-mcp-config", "--no-session-persistence",
                 "--disable-slash-commands"):
        assert flag in args
    assert args[args.index("--tools") + 1] == ""
    assert args[args.index("--setting-sources") + 1] == ""
    assert args[args.index("--model") + 1] == pick.MODEL
    assert "--fallback-model" not in args
    assert args[0].endswith("claude") and args[0].startswith("/")
    assert set(seen["env"]) == {"HOME", "USER", "PATH"} and seen["input"] == "질문"
    assert seen["timeout"] == pick.TIMEOUT and seen["encoding"] == "utf-8"
    cwd = Path(seen["cwd"]).resolve()
    for ours in (repo_root().resolve(), paths.bot_root().resolve()):
        assert not cwd.is_relative_to(ours)         # no git state or CLAUDE.md of ours
    assert seen["listed"] == []


@pytest.mark.parametrize("answer", [
    subprocess.CompletedProcess([], 1, "", "boom"),
    subprocess.CompletedProcess([], 0, "not json", ""),
    result(None),
    result({"buys": []}, is_error=True),
    result({"buys": []}, modelUsage={"another-model": {}}),
    subprocess.TimeoutExpired("claude", 1),
    FileNotFoundError("claude"),
])
def test_every_failed_call_is_a_pick_failure(answer):
    def runner(args, **kwargs):
        if isinstance(answer, BaseException):
            raise answer
        return answer

    with pytest.raises(pick.PickFailed):
        pick.call_claude("질문", runner=runner)
