from datetime import date

import pytest

from autotrade.bot import premarket as pm
from autotrade.disclosure.dart import DartClient

TODAY, PREV = date(2026, 12, 24), date(2026, 12, 23)


@pytest.mark.parametrize("title", [
    "단일판매ㆍ공급계약체결", "자기주식취득결정", "자기주식취득 신탁계약체결 결정", "무상증자결정",
    "신규시설투자등", "특허권 취득", "기술이전 계약체결", "영업(잠정)실적(공정공시)",
    "현금ㆍ현물배당결정", "타법인주식 및 출자증권 취득결정"])
def test_good_titles(title):
    assert pm.classify_title(title)


@pytest.mark.parametrize("title", [
    "유상증자결정", "유무상증자결정", "전환사채권발행결정", "신주인수권부사채권발행결정",
    "[기재정정]단일판매ㆍ공급계약체결", "단일판매ㆍ공급계약체결 철회", "감자결정", "주주총회소집"])
def test_excluded_or_unrelated_titles(title):
    assert pm.classify_title(title) is None


class Dart:
    def __init__(self, today, prev):
        self.rows = {TODAY: today, PREV: prev}
        self.calls = []

    def list_day(self, day, kind):
        self.calls.append((day, kind))
        return self.rows[day] if kind == "B" else []


def row(no, code, title):
    return {"rcept_no": no, "stock_code": code, "report_nm": title}


def test_today_plus_yesterdays_new_filings_one_per_stock():
    dart = Dart([row("2", "005930", "자기주식취득결정"), row("3", "000660", "유상증자결정"),
                 row("4", "", "무상증자결정")],
                [row("0", "035420", "무상증자결정"), row("1", "051910", "무상증자결정")])
    out = pm.candidates(dart, TODAY, PREV, seen={"0"})
    assert [c["symbol"] for c in out] == ["051910", "005930"]


def test_without_a_saved_list_only_today_counts():
    dart = Dart([row("2", "005930", "무상증자결정")], [row("1", "051910", "무상증자결정")])
    assert [c["symbol"] for c in pm.candidates(dart, TODAY, PREV, seen=None)] == ["005930"]
    assert all(d == TODAY for d, _ in dart.calls)


def test_seen_round_trip(tmp_path):
    dart = Dart([], [row("9", "005930", "x"), row("8", "000660", "y")])
    pm.save_seen(tmp_path, dart, PREV)
    assert pm.load_seen(tmp_path, PREV) == {"8", "9"}
    assert pm.load_seen(tmp_path, TODAY) is None


def test_list_day_asks_for_one_day_without_a_company():
    sent = []

    class C(DartClient):
        def __init__(self):
            pass

        def _paged(self, path, params):
            sent.append((path, params))
            return []

    C().list_day(TODAY, "B")
    assert sent == [("list.json", {"bgn_de": "20261224", "end_de": "20261224",
                                   "pblntf_ty": "B"})]
