"""Flows of the scoring universe and the newer annual statements, and the `lab bot` commands."""
from __future__ import annotations

import os
from datetime import date

import pandas as pd
import pytest
from typer.testing import CliRunner

from autotrade import cli, pipeline
from autotrade.bot import refresh, score
from autotrade.study import fundamentals

from tests.test_study_combined import SYMBOLS, lab  # noqa: F401

TODAY = date(2026, 12, 5)


class Dart:
    def __init__(self, empty=False):
        self.years, self.empty = [], empty

    def corp_codes(self):
        return pd.DataFrame({"stock_code": SYMBOLS, "corp_code": [f"c{s}" for s in SYMBOLS]})

    def multi_accounts(self, corps, year, report="11011"):
        self.years.append(year)
        if self.empty:
            return []
        return [{"corp_code": c, "fs_div": "CFS", "rcept_no": f"{year + 1}0320000001",
                 "account_nm": "자산총계", "thstrm_amount": "1,000", "ord": "1"} for c in corps]


def age(path, day: date) -> None:
    stamp = pd.Timestamp(day).timestamp()
    os.utime(path, (stamp, stamp))


def test_flows_are_collected_for_listed_covered_stocks_only(lab):
    assert refresh.flow_symbols() and set(refresh.flow_symbols()) == set(SYMBOLS[:-1])


def test_new_statements_leave_the_research_file_alone(lab):
    before = fundamentals.financials_path().read_bytes()
    dart = Dart()
    out = refresh.financials(dart, SYMBOLS, TODAY)
    assert dart.years == [2024, 2025] and out["rows"] == 2 * len(SYMBOLS)
    assert fundamentals.financials_path().read_bytes() == before
    assert set(pd.read_parquet(refresh.live_financials_path())["year"]) == {2024, 2025}


def test_statements_are_refreshed_once_a_week(lab):
    refresh.financials(Dart(), SYMBOLS, TODAY)
    age(refresh.live_financials_path(), date(2026, 12, 1))
    dart = Dart()
    assert refresh.financials(dart, SYMBOLS, TODAY) is None and dart.years == []
    age(refresh.live_financials_path(), date(2026, 11, 28))
    assert refresh.financials(dart, SYMBOLS, TODAY) and dart.years == [2024, 2025]


def test_an_empty_answer_keeps_the_stored_statements(lab):
    refresh.financials(Dart(), SYMBOLS, TODAY)
    before = refresh.live_financials_path().read_bytes()
    age(refresh.live_financials_path(), date(2026, 11, 1))
    with pytest.raises(pipeline.LabError):
        refresh.financials(Dart(empty=True), SYMBOLS, TODAY)
    assert refresh.live_financials_path().read_bytes() == before


def test_the_score_command_fails_loudly(monkeypatch):
    def not_ready(today):
        raise score.NotReady("수급이 덜 들어왔어요")

    monkeypatch.setattr(score, "run", not_ready)
    result = CliRunner().invoke(cli.app, ["bot", "score"])
    assert result.exit_code != 0 and "수급" in result.output


def test_the_score_command_prints_the_ranking(monkeypatch):
    monkeypatch.setattr(score, "run", lambda today: {
        "asof": "2026-12-04", "candidates": 900,
        "top": [{"rank": 1, "symbol": "005930", "name": "삼성전자", "score": 0.7}]})
    result = CliRunner().invoke(cli.app, ["bot", "score"])
    assert result.exit_code == 0 and "2026-12-04" in result.output and "삼성전자" in result.output
