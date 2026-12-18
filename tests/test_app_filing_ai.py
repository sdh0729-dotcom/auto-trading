"""Filing AI summaries: Claude's stored reads first, Gemini only on a button press, cached,
capped, and never given a price. A fake `ask` replaces Gemini; no real call, no real key."""
from __future__ import annotations

import json
from datetime import date
from urllib.parse import urlencode

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from autotrade.app import filing_ai, security, stocks
from autotrade.app.account import AccountCache
from autotrade.app.web import create_app
from autotrade.data.store import data_root, save_meta
from autotrade.disclosure.store import FILING_COLUMNS, append_filings

PASSWORD = "correct horse 비밀번호"
LOCAL = "http://localhost"
FORM = {"content-type": "application/x-www-form-urlencoded", "origin": LOCAL}
SYMBOL = "000001"
TODAY = date(2026, 12, 10)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    stocks.clear_cache()
    monkeypatch.delenv(filing_ai.KEY_ENV, raising=False)
    yield
    stocks.clear_cache()


def seed(*titles):
    save_meta("kr", pd.DataFrame({"name": ["가나전자"], "delisted": [False]},
                                 index=pd.Index([SYMBOL], name="symbol")))
    append_filings("kr", pd.DataFrame(
        [{"filing_id": f"2026121000000{i}", "symbol": SYMBOL, "corp_code": "c",
          "filed_date": f"2026-12-0{i + 1}", "title": t, "kind": "k", "filer": "가나전자",
          "remark": ""} for i, t in enumerate(titles)], columns=FILING_COLUMNS))


def write_read(filing_id, direction, reason="자사주 취득은 긍정적입니다. 둘째 문장."):
    path = data_root() / "kr" / "filing-reads" / "reads.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"filing_id": filing_id, "symbol": SYMBOL, "direction": direction,
                            "confidence": 3, "key_facts": ["x"], "reason": reason},
                           ensure_ascii=False) + "\n")


def app(ask=None):
    security.set_password(PASSWORD)
    web = TestClient(create_app(AccountCache(type("C", (), {"get": lambda s: (None, "x")})()),
                                gemini_ask=ask), base_url=LOCAL, follow_redirects=False)
    assert web.post("/login", content=urlencode({"password": PASSWORD}),
                    headers=FORM).status_code == 303
    return web


def press(web, symbol=SYMBOL, token=None):
    token = token or web.get("/api/session").json()["csrf"]
    return web.post(f"/api/stocks/{symbol}/summary", content=urlencode({"csrf": token}),
                    headers=FORM)


def detail(web):
    return web.get(f"/api/stocks/{SYMBOL}").json()


class Ask:
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        answer = self.answers.pop(0) if self.answers else "[중립] 별일 없음"
        if isinstance(answer, Exception):
            raise answer
        return answer


# ------------------------------------------------------------------ pure parts
def test_one_line_is_the_first_sentence_and_is_cut():
    assert filing_ai.one_line("첫째입니다. 둘째입니다.") == "첫째입니다."
    assert len(filing_ai.one_line("가" * 500)) == filing_ai.LINE_CHARS


@pytest.mark.parametrize("direction, label", [(1, "호재"), (0, "중립"), (-1, "악재")])
def test_from_read_labels(direction, label):
    got = filing_ai.from_read({"direction": direction, "reason": "이유입니다. 뒤.",
                               "confidence": 2})
    assert got == {"label": label, "line": "이유입니다.", "source": "claude", "confidence": 2}


@pytest.mark.parametrize("rec", [{}, {"direction": 2, "reason": "x"}, {"direction": True,
                                                                         "reason": "x"},
                                 {"direction": 1}, {"direction": 1, "reason": " "}])
def test_from_read_refuses_unusable_records(rec):
    assert filing_ai.from_read(rec) is None


@pytest.mark.parametrize("text, expected", [
    ("[호재] 자사주 취득", ("호재", "자사주 취득")), ("악재: 소송 제기", ("악재", "소송 제기")),
    ("[중립]   변화 없음\n", ("중립", "변화 없음")), ("모르겠습니다", None), ("", None),
    ("[호재]", None)])
def test_parse_answer(text, expected):
    assert filing_ai.parse_answer(text) == expected


def test_prompt_has_only_public_facts():
    prompt = filing_ai.prompt_for("가나전자", SYMBOL, "주요사항보고서(자기주식취득결정)")
    assert "가나전자" in prompt and SYMBOL in prompt and "자기주식취득결정" in prompt
    assert "원" not in prompt.split("공시 제목:")[1] and "보유" not in prompt


# ------------------------------------------------------------------ the JSON
# The button itself (press, csrf/login, unknown stock, never asked twice, failure text) is
# tested in tests/test_app_summary_api.py; only what is not there is here.
def test_stored_claude_reads_come_first_and_need_no_button():
    seed("자기주식 취득", "대표이사 변경")
    write_read("20261210000000", 1)
    write_read("20261210000001", -1, reason="소송은 부정적입니다.")
    body = detail(app())
    by_title = {i["title"]: i["summary"] for i in body["summaries"]}
    assert by_title["자기주식 취득"]["label"] == "호재"
    assert by_title["자기주식 취득"]["line"] == "자사주 취득은 긍정적입니다."
    assert by_title["자기주식 취득"]["source"] == "claude"
    assert by_title["대표이사 변경"]["label"] == "악재"
    assert "둘째 문장" not in str(body["summaries"])
    assert body["ai"]["missing"] == 0 and body["ai"]["can_ask"] is False   # no button needed
    assert body["disclaimer"] == filing_ai.DISCLAIMER


def test_a_key_is_never_shown(monkeypatch):
    monkeypatch.setenv(filing_ai.KEY_ENV, "sk-test-not-a-real-key")
    seed("자기주식 취득")
    web = app()
    assert "sk-test-not-a-real-key" not in web.get(f"/api/stocks/{SYMBOL}").text
    assert "sk-test-not-a-real-key" not in press(web).text
    assert filing_ai.status(TODAY)[0] in (True, False)      # library may or may not be here


def test_a_failed_press_keeps_nothing_so_it_can_be_tried_again():
    seed("자기주식 취득")
    web = app(Ask(RuntimeError("secret detail sk-xyz")))
    assert press(web).json()["result"] == "fail"
    body = detail(web)
    assert body["ai"]["missing"] == 1 and body["summaries"][0]["summary"] is None
    assert "secret detail" not in str(body)


def test_an_answer_in_the_wrong_shape_is_a_failure_not_a_summary():
    seed("자기주식 취득")
    web = app(Ask("잘 모르겠습니다"))
    r = press(web)
    assert r.json()["result"] == "fail" and r.json()["failed"] == 1
    assert detail(web)["summaries"][0]["summary"] is None
    assert not (data_root() / "app" / "filing-summaries.json").read_text().count("잘 모르")


def test_the_daily_limit_also_holds_through_the_button(monkeypatch):
    monkeypatch.setattr(filing_ai, "DAILY_LIMIT", 1)
    seed("가", "나")
    ask = Ask("[호재] 하나", "[호재] 둘")
    web = app(ask)
    r = press(web)
    assert r.json()["done"] == 1 and len(ask.prompts) == 1
    body = detail(web)
    assert body["ai"]["left"] == 0 and body["ai"]["can_ask"] is False
    press(web)
    assert len(ask.prompts) == 1                      # the limit stops the second call


def test_the_daily_limit_stops_the_calls(monkeypatch):
    monkeypatch.setattr(filing_ai, "DAILY_LIMIT", 1)
    seed("가", "나", "다")
    ask = Ask("[호재] 하나", "[호재] 둘")
    got = filing_ai.summarize_missing(
        [{"filing_id": f"id{i}", "title": "t"} for i in range(3)], "가나전자", SYMBOL, TODAY, ask)
    assert got == {"done": 1, "failed": 0, "stopped": "하루 1건 한도를 다 썼습니다"}
    assert len(ask.prompts) == 1 and filing_ai.calls_today(TODAY) == 1
    assert filing_ai.status(TODAY, ask)[0] is False


def test_a_failed_call_still_counts_against_the_limit():
    ask = Ask(RuntimeError("x"))
    filing_ai.summarize_missing([{"filing_id": "a", "title": "t"}], "n", SYMBOL, TODAY, ask)
    assert filing_ai.calls_today(TODAY) == 1
