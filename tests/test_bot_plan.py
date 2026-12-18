"""`lab bot plan` (AI-3): what Claude is given, how its answer is checked, and when it is not
asked. The CLI is a fake; the score, filings, filing reads, KRX overlay and AI-3 ledger are
real files under the test's data folder."""
from __future__ import annotations

import json
import os
import subprocess
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from autotrade.app.paper.ledger import KST
from autotrade.bot import account, paths, plan
from autotrade.config import repo_root
from autotrade.data import krx_overlay
from autotrade.disclosure import store

TODAY = date(2026, 12, 2)
ASOF = date(2026, 12, 1)
LATER = date(2026, 12, 2)                       # after the score's day: never shown
CODES = ["000005", "000004", "000003", "000002", "000001"]      # in rank order


class Claude:
    def __init__(self, reply=None, error=None, cost=0.05):
        self.reply = reply if reply is not None else {"decisions": []}
        self.error, self.cost, self.prompts, self.budgets = error, cost, [], []

    def __call__(self, prompt, budget):
        self.prompts.append(prompt)
        self.budgets.append(budget)
        if self.error:
            raise self.error
        return {"reply": self.reply, "models": [plan.MODEL], "cost_usd": self.cost}


def score_file(codes=CODES, asof=ASOF):
    path = paths.scores_dir() / f"{asof.isoformat()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"asof": asof.isoformat(), "version": paths.VERSION, "top": [
        {"rank": i + 1, "symbol": s, "name": f"회사{s[-1]}", "score": 0.987654 - i / 100}
        for i, s in enumerate(codes)]}), encoding="utf-8")


def filing(symbol, day, title, n):
    return {"filing_id": f"{n}", "symbol": symbol, "corp_code": f"c{symbol}",
            "filed_date": day, "title": title, "kind": "B", "filer": "홍길동제출인",
            "remark": "비고값"}


def reads(rows):
    path = plan.reads_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def overlay(symbol, closes: dict):
    index = pd.DatetimeIndex([pd.Timestamp(d) for d in closes], name="date")
    df = pd.DataFrame({"open": list(closes.values()), "high": list(closes.values()),
                       "low": list(closes.values()), "close": list(closes.values()),
                       "volume": [1000] * len(closes), "source": "krx"}, index=index)
    path = krx_overlay.overlay_path(symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


@pytest.fixture(autouse=True)
def setup():
    score_file()
    store.append_filings("kr", pd.DataFrame([
        filing("000001", date(2026, 11, 30), "자기주식취득결정", 1),
        filing("000001", date(2026, 6, 1), "아주오래된공시", 2),
        filing("000002", LATER, "미래공시", 3),
        filing("000003", date(2026, 11, 20), "유상증자결정", 4)]))
    reads([
        {"filing_id": "1", "symbol": "000001", "filed_date": "2026-11-30", "direction": 1,
         "confidence": 4, "reason": "자사주 매입"},
        {"filing_id": "3", "symbol": "000002", "filed_date": LATER.isoformat(),
         "direction": -1, "confidence": 5, "reason": "미래읽기"},
    ])
    account.save(account.Settings(on=True, from_day=TODAY.isoformat()), "ai3")


def run(claude, **kwargs):
    return plan.run(TODAY, call=claude, **kwargs)


# ---------------------------------------------------------------- what Claude is given

def test_the_prompt_has_names_filings_and_reads_up_to_the_scores_day_only():
    claude = Claude()
    run(claude)
    prompt = claude.prompts[0]
    for shown in ("000001 회사1", "2026-11-30 자기주식취득결정", "유상증자결정", "자사주 매입",
                  "호재", "확신 4"):
        assert shown in prompt
    for hidden in ("미래공시", "미래읽기", "아주오래된공시", "홍길동제출인", "비고값"):
        assert hidden not in prompt


def test_by_default_no_prices_scores_or_ranks_leave_the_mac():
    overlay("000001", {"2026-11-28": 10_000, "2026-12-01": 11_000})
    claude = Claude()
    out = run(claude)
    prompt = claude.prompts[0]
    assert plan.SEND_MARKET_DATA is False and out["market_data"] is False
    for hidden in ("0.98", "0.97", "11000", "11,000", "점수", "순위", "rank", "score"):
        assert hidden not in prompt
    order = [prompt.index(f"{c} 회사") for c in sorted(CODES)]
    assert order == sorted(order)                   # code order, not the model's order


def test_with_market_data_on_prices_come_from_the_krx_overlay_up_to_the_day(monkeypatch):
    monkeypatch.setattr(plan, "SEND_MARKET_DATA", True)
    overlay("000001", {"2026-11-27": 10_000, "2026-11-28": 10_500, "2026-12-01": 11_000,
                       LATER.isoformat(): 99_999})
    claude = Claude()
    run(claude)
    prompt = claude.prompts[0]
    assert "11,000" in prompt and "99,999" not in prompt and "99999" not in prompt
    assert "가격 자료 없음" in prompt               # 000002 has no KRX overlay: nothing


def test_the_market_data_never_reads_the_toss_daily_files(monkeypatch):
    monkeypatch.setattr(plan, "SEND_MARKET_DATA", True)
    from autotrade.data import store as data_store

    def toss(*a, **k):
        raise AssertionError("Toss daily bars must not be used for the prompt")
    monkeypatch.setattr(data_store, "load_daily", toss)
    monkeypatch.setattr(data_store, "load_bars", toss)
    overlay("000001", {"2026-12-01": 11_000})
    run(Claude())


def test_holdings_are_given_with_days_held_not_prices(monkeypatch):
    held = {"000003": date(2026, 11, 24)}
    monkeypatch.setattr(plan, "_held", lambda: held)
    claude = Claude()
    run(claude)
    prompt = claude.prompts[0]
    assert "000003" in prompt.split("보유")[-1] and "거래일째" in prompt
    assert "평단" not in prompt and "손익" not in prompt


# ---------------------------------------------------------------- checking the answer

def row(symbol, action, amount=None, reason="이유", **extra):
    out = {"symbol": symbol, "action": action, "reason": reason, **extra}
    if amount is not None:
        out["amount_won"] = amount
    return out


def check(decisions, held=(), candidates=CODES):
    return plan.validate({"decisions": decisions}, set(candidates), set(held))


def test_valid_buys_sells_and_holds_are_kept_in_claudes_order():
    orders, holds, rejected = check(
        [row("000002", "buy", 300_000), row("000009", "sell"), row("000001", "buy", 500_000),
         row("000008", "hold")],
        held=["000009", "000008"])
    assert [(o["symbol"], o["action"]) for o in orders] == [
        ("000009", "sell"), ("000002", "buy"), ("000001", "buy")]
    assert orders[1]["amount_won"] == 300_000
    assert [h["symbol"] for h in holds] == ["000008"] and rejected == []


@pytest.mark.parametrize("bad, why", [
    (row("999999", "buy", 300_000), "후보 밖"),
    (row("12345", "buy", 300_000), "형식 오류"),
    (row("00000A", "buy", 300_000), "형식 오류"),
    (row("000002", "short", 300_000), "형식 오류"),
    (row("000002", "buy", 300_000, leverage=2), "형식 오류"),
    (row("000002", "buy", 300_000, quantity=5), "형식 오류"),
    (row("000002", "buy", 2_000_001), "종목당 200만 원 초과"),
    (row("000002", "buy", 99_999), "금액 오류"),
    (row("000002", "buy", 300_000.5), "금액 오류"),
    (row("000002", "buy", True), "금액 오류"),
    (row("000002", "buy"), "금액 오류"),
    (row("000002", "buy", "300000"), "금액 오류"),
    (row("000002", "sell"), "보유하지 않은 종목"),
    (row("000009", "sell", 100_000), "형식 오류"),
    (row("777777", "hold"), "후보·보유 밖"),
    (row("000009", "buy", 300_000), "후보 밖"),
    ({"symbol": "000002", "action": "buy", "amount_won": 300_000}, "형식 오류"),
    ({"symbol": 2, "action": "buy", "amount_won": 300_000, "reason": "x"}, "형식 오류"),
    ("000002", "형식 오류"),
])
def test_each_bad_row_is_rejected_with_its_reason(bad, why):
    orders, holds, rejected = check([bad], held=["000009"])
    assert orders == [] and holds == []
    assert len(rejected) == 1 and why in rejected[0]


def test_a_held_name_is_not_bought_again():
    _, _, rejected = check([row("000002", "buy", 300_000)], held=["000002"])
    assert "이미 보유" in rejected[0]


def test_at_most_three_buys_and_no_duplicates():
    orders, _, rejected = check([row(c, "buy", 200_000) for c in CODES[:4]]
                                + [row(CODES[0], "buy", 200_000)])
    assert [o["symbol"] for o in orders] == CODES[:3]
    assert any("하루 매수 3건 초과" in r for r in rejected)
    assert any("중복" in r for r in rejected)


def test_never_more_than_ten_names_counting_sells():
    held = [f"1000{i:02d}" for i in range(9)]
    orders, _, rejected = check([row(CODES[0], "buy", 200_000), row(CODES[1], "buy", 200_000)],
                                held=held)
    assert [o["symbol"] for o in orders] == [CODES[0]]
    assert "최대 10종목 초과" in rejected[0]
    orders, _, rejected = check([row(held[0], "sell"), row(CODES[0], "buy", 200_000),
                                 row(CODES[1], "buy", 200_000)], held=held)
    assert len(orders) == 3 and rejected == []


def test_reasons_are_cut_short():
    orders, _, _ = check([row("000002", "buy", 300_000, reason="가" * 999)])
    assert len(orders[0]["reason"]) == plan.REASON


@pytest.mark.parametrize("reply", [None, [], "decisions", {"decisions": "000001"},
                                   {"orders": []},
                                   {"decisions": [row("000002", "hold")] * (plan.MAX_ROWS + 1)}])
def test_an_answer_of_the_wrong_shape_is_a_failure(reply):
    with pytest.raises(plan.PlanFailed):
        plan.validate(reply, set(CODES), set())


# ---------------------------------------------------------------- running it

def test_the_checked_plan_is_stored_and_logged():
    claude = Claude({"decisions": [row("000002", "buy", 300_000, reason="좋은 공시"),
                                   row("999999", "buy", 300_000, reason="환각")],
                     "note": "메모"})
    out = run(claude)
    saved = json.loads((paths.plans_dir() / f"{ASOF}.json").read_text(encoding="utf-8"))
    assert saved == out
    assert saved["asof"] == ASOF.isoformat() and saved["score_version"] == paths.VERSION
    assert saved["plan_version"] == paths.PLAN_VERSION and saved["model"] == plan.MODEL
    assert saved["prompt"] == claude.prompts[0] and saved["reply"] == claude.reply
    assert [o["symbol"] for o in saved["orders"]] == ["000002"]
    assert "후보 밖" in saved["rejected"][0] and saved["cost_usd"] == 0.05
    assert saved["inputs"]["candidates"] == 5
    log = (account.root("ai3") / "log.jsonl").read_text(encoding="utf-8")
    assert "좋은 공시" in log and "후보 밖" in log


def test_a_stored_plan_is_not_asked_again():
    first = run(Claude({"decisions": [row("000001", "buy", 200_000)]}))
    second = Claude()
    assert run(second) == first and not second.prompts


def test_not_asked_while_off_unless_forced():
    account.switch_off("ai3")
    claude = Claude()
    assert run(claude) is None and not claude.prompts
    assert run(claude, force=True)["orders"] == [] and len(claude.prompts) == 1


@pytest.mark.parametrize("claude", [
    Claude(error=plan.PlanFailed("claude 종료 코드 1")),
    Claude(reply={"decisions": "000001"}),
    Claude(reply={"buys": []}),
    Claude(error=RuntimeError("boom")),
])
def test_a_failure_leaves_no_plan_and_says_why(claude):
    with pytest.raises(plan.PlanFailed):
        run(claude)
    assert not list(paths.plans_dir().glob("*.json"))
    log = (account.root("ai3") / "log.jsonl").read_text(encoding="utf-8")
    assert "Claude 계획 실패" in log


def test_no_score_is_a_failure_and_nothing_is_sent():
    (paths.scores_dir() / f"{ASOF}.json").unlink()
    claude = Claude()
    with pytest.raises(plan.PlanFailed):
        run(claude)
    assert not claude.prompts


def test_the_days_spend_is_capped():
    claude = Claude(error=plan.PlanFailed("x"), cost=0.0)
    now = datetime(2026, 12, 2, 3, 0, tzinfo=KST)
    plan.note_spend(now, ASOF, 0.12, ok=False)
    with pytest.raises(plan.PlanFailed):
        run(claude, now=now)
    assert claude.budgets == [pytest.approx(plan.BUDGET_USD - 0.12)]
    plan.note_spend(now, ASOF, 0.06, ok=False)
    claude = Claude()
    with pytest.raises(plan.PlanFailed, match="비용"):
        run(claude, now=now)
    assert not claude.prompts


def test_a_failed_call_still_counts_what_it_cost():
    now = datetime(2026, 12, 2, 3, 0, tzinfo=KST)
    with pytest.raises(plan.PlanFailed):
        run(Claude(reply={"buys": []}, cost=0.04), now=now)
    assert plan.spent(now.date()) == pytest.approx(0.04)


# ---------------------------------------------------------------- the CLI call

def result(structured, **extra):
    body = {"is_error": False, "structured_output": structured, "total_cost_usd": 0.02,
            "modelUsage": {plan.MODEL: {}}, **extra}
    return subprocess.CompletedProcess([], 0, json.dumps(body), "")


def test_claude_is_called_without_tools_settings_or_secrets(monkeypatch):
    monkeypatch.setenv("DART_API_KEY", "secret-key")
    seen = {}

    def runner(args, **kwargs):
        seen.update(args=args, listed=os.listdir(kwargs["cwd"]), **kwargs)
        return result({"decisions": []})

    got = plan.call_claude("질문", 0.15, runner=runner)
    assert got == {"reply": {"decisions": []}, "models": [plan.MODEL], "cost_usd": 0.02}
    args = seen["args"]
    for flag in ("-p", "--safe-mode", "--strict-mcp-config", "--no-session-persistence",
                 "--disable-slash-commands"):
        assert flag in args
    assert args[args.index("--tools") + 1] == ""
    assert args[args.index("--setting-sources") + 1] == ""
    assert args[args.index("--model") + 1] == plan.MODEL == "claude-sonnet-5-5"
    assert args[args.index("--max-budget-usd") + 1] == "0.15"
    assert set(seen["env"]) == {"HOME", "USER", "PATH"} and seen["input"] == "질문"
    cwd = Path(seen["cwd"]).resolve()
    assert not cwd.is_relative_to(repo_root().resolve()) and seen["listed"] == []


@pytest.mark.parametrize("answer", [
    subprocess.CompletedProcess([], 1, "", "boom"),
    subprocess.CompletedProcess([], 0, "not json", ""),
    result(None),
    result({"decisions": []}, is_error=True),
    result({"decisions": []}, modelUsage={"another-model": {}}),
    subprocess.TimeoutExpired("claude", 1),
    FileNotFoundError("claude"),
])
def test_every_failed_call_is_a_plan_failure(answer):
    def runner(args, **kwargs):
        if isinstance(answer, BaseException):
            raise answer
        return answer

    with pytest.raises(plan.PlanFailed):
        plan.call_claude("질문", 0.15, runner=runner)


def test_a_failed_call_reports_its_cost_when_known():
    def runner(args, **kwargs):
        return result({"decisions": []}, is_error=True, total_cost_usd=0.03)

    with pytest.raises(plan.PlanFailed) as e:
        plan.call_claude("질문", 0.15, runner=runner)
    assert e.value.cost_usd == 0.03
