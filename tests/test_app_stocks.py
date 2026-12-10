"""The stocks pages. Fakes and a tmp data root only: no server, no network."""
from __future__ import annotations

import re
import threading
import time
from datetime import date
from decimal import Decimal
from urllib.parse import urlencode

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from autotrade.app import security, stocks
from autotrade.app.account import AccountCache
from autotrade.app.web import create_app
from autotrade.data.store import data_root, save_daily, save_meta
from autotrade.disclosure.store import FILING_COLUMNS, append_filings
from autotrade.toss.auth import TossApiError

D = Decimal
PASSWORD = "correct horse 비밀번호"
LOCAL = "http://localhost"
UNKNOWN = "확인 불가"
NOT_FOUND = "종목을 찾을 수 없습니다"
NO_BARS = "저장된 가격이 없습니다"
NO_FILINGS = "저장된 공시가 없습니다"
NO_WARNINGS = "매수 유의사항이 없습니다"
NO_MATCH = "검색 결과가 없습니다"
ZERO_WON = re.compile(r"(?<![\d,.])0원")


@pytest.fixture(autouse=True)
def fresh_cache():
    stocks.clear_cache()
    yield
    stocks.clear_cache()


def meta(rows: dict[str, tuple]) -> None:
    """rows: symbol -> (name, delisted)."""
    save_meta("kr", pd.DataFrame(
        {"name": [r[0] for r in rows.values()], "delisted": [r[1] for r in rows.values()]},
        index=pd.Index(list(rows), name="symbol")))


def bars(symbol: str, closes: list[float], start: str = "2026-01-01") -> None:
    index = pd.date_range(start, periods=len(closes), freq="D")
    save_daily("kr", symbol, pd.DataFrame(
        {c: closes for c in ("open", "high", "low", "close", "volume")}, index=index))


def filings(*rows: tuple) -> None:
    """rows: (filing_id, symbol, filed_date, title, filer)."""
    append_filings("kr", pd.DataFrame(
        [{"filing_id": i, "symbol": s, "corp_code": "c", "filed_date": d, "title": t,
          "kind": "k", "filer": f, "remark": ""} for i, s, d, t, f in rows],
        columns=FILING_COLUMNS))


@pytest.fixture
def market():
    meta({"005930": ("삼성전자", False), "005935": ("삼성전자우", False),
          "000010": ("삼성옛날", True), "035420": ("NAVER", False),
          "000020": ("동화약품", False)})
    bars("005930", [70000.0, 71000.0, 72500.0])


class Toss:
    """A fake client. Each answer is a value or an exception to raise."""

    def __init__(self, price="72000", warnings=(), indices=None):
        self.price = price
        self.warnings = list(warnings) if isinstance(warnings, (tuple, list)) else warnings
        self.indices = ({"KOSPI": "2812.45", "KOSDAQ": "845.3"} if indices is None
                        else indices)
        self.calls: list[tuple] = []

    @staticmethod
    def _answer(value):
        if isinstance(value, Exception):
            raise value
        return value

    def get_prices(self, symbols):
        self.calls.append(("prices", *symbols))
        price = self._answer(self.price)
        if price is None:
            return []
        return [{"symbol": "999999", "lastPrice": "1", "currency": "KRW"},
                {"symbol": symbols[0], "lastPrice": price, "currency": "KRW",
                 "timestamp": "2026-12-01T01:20:30+00:00"}]

    def get_warnings(self, symbol):
        self.calls.append(("warnings", symbol))
        return self._answer(self.warnings)

    def get_indicator_prices(self, symbols):
        self.calls.append(("indices", *symbols))
        answer = self._answer(self.indices)
        return [{"symbol": s, "lastPrice": v} for s, v in answer.items()]


def logged_in(toss=None) -> TestClient:
    security.set_password(PASSWORD)
    app = create_app(AccountCache(lambda: None), toss, clock=lambda: 1_800_000_000.0)
    client = TestClient(app, base_url=LOCAL, follow_redirects=False)
    done = client.post("/login", content=urlencode({"password": PASSWORD}),
                       headers={"content-type": "application/x-www-form-urlencoded",
                                "origin": LOCAL})
    assert done.status_code == 303
    return client


def page(path: str, toss=None, status: int = 200) -> str:
    response = logged_in(toss).get(path)
    assert response.status_code == status
    assert "보기 전용" in response.text and "<script" not in response.text
    return response.text


def section(text: str, name: str) -> str:
    found = re.search(rf'<section class="card" id="{name}">(.*?)</section>', text, re.S)
    assert found, name
    return found.group(1)


def symbols(rows: list[dict]) -> list[str]:
    return [r["symbol"] for r in rows]


# ------------------------------------------------------------------ search
def test_search_by_name_puts_delisted_last(market):
    found = stocks.search("삼성")
    assert symbols(found) == ["005930", "005935", "000010"]
    assert found[0] == {"symbol": "005930", "name": "삼성전자", "delisted": False}
    assert found[-1]["delisted"] is True


def test_search_by_code_prefix_and_case_insensitive_name(market):
    assert symbols(stocks.search("0059")) == ["005930", "005935"]
    assert symbols(stocks.search("  nav ")) == ["035420"]
    assert stocks.search("5930") == []              # a code matches from its start only


def test_search_puts_code_matches_before_name_matches():
    meta({"100000": ("가나", False), "200000": ("10 모아", False)})
    assert symbols(stocks.search("10")) == ["100000", "200000"]
    meta({"300000": ("12 모아", False), "120000": ("가나", False)})
    stocks.clear_cache()
    assert symbols(stocks.search("12")) == ["120000", "300000"]


def test_search_limit_and_empty_query(market):
    assert symbols(stocks.search("삼성", limit=2)) == ["005930", "005935"]
    assert stocks.search("") == [] and stocks.search("   ") == []


def test_search_unusual_meta_rows():
    meta({"005930": (None, None), "00593K": ("우선주", False), "Q500001": ("긴 코드", False)})
    assert stocks.search("0059") == [
        {"symbol": "005930", "name": "005930", "delisted": False},
        {"symbol": "00593K", "name": "우선주", "delisted": False}]
    assert stocks.search("긴 코드") == []            # it would have no page to open


def test_search_without_a_stored_list():
    assert stocks.search("삼성") is None
    text = page("/stocks?q=삼성", Toss())
    assert "저장된 종목 목록을 읽지 못했습니다" in text and NO_MATCH not in text


def test_stocks_page_shows_search_box_results_and_indices(market):
    toss = Toss()
    text = page("/stocks?q=삼성", toss)
    assert 'action="/stocks"' in text and 'name="q"' in text and 'value="삼성"' in text
    results = section(text, "results")
    assert 'href="/stocks/005930"' in results and "삼성전자우" in results
    assert results.index("005935") < results.index("000010")
    assert "상장폐지" in results
    indices = section(text, "indices")
    assert "KOSPI" in indices and "2,812.45" in indices
    assert "KOSDAQ" in indices and "845.30" in indices and "원" not in indices
    assert toss.calls == [("indices", "KOSPI", "KOSDAQ")]


def test_stocks_page_without_a_query_has_no_results(market):
    text = page("/stocks", Toss())
    assert 'id="results"' not in text and NO_MATCH not in text


def test_no_match(market):
    assert NO_MATCH in page("/stocks?q=없는회사", Toss())


def test_long_result_list_says_it_is_cut():
    meta({f"{i:06d}": (f"회사{i}", False) for i in range(31)})
    results = section(page("/stocks?q=회사", Toss()), "results")
    assert results.count('href="/stocks/') == 30 and "30개만" in results


def test_query_is_escaped(market):
    text = page("/stocks?" + urlencode({"q": '<b>"x'}), Toss())
    assert "<b>" not in text and "&lt;b&gt;" in text and '"x"' not in text


@pytest.mark.parametrize("indices", [
    TossApiError(403, "x", "rid"), {}, {"KOSPI": "0", "KOSDAQ": "nan"},
    {"KOSPI": None, "KOSDAQ": "abc"}])
def test_unreadable_indices_are_unknown(market, indices):
    shown = section(page("/stocks", Toss(indices=indices)), "indices")
    assert shown.count(UNKNOWN) == 2
    assert not re.search(r">\s*0(\.00)?\s*<", shown)


def test_stocks_pages_work_without_a_client(market):
    assert section(page("/stocks"), "indices").count(UNKNOWN) == 2
    text = page("/stocks/005930")
    assert UNKNOWN in section(text, "price") and UNKNOWN in section(text, "warnings")
    assert "<polyline" in section(text, "chart")


# ------------------------------------------------------------------ detail
def test_detail(market):
    toss = Toss(warnings=[{"warningType": "OVERHEATED"}])
    found = stocks.detail("005930", toss)
    assert found["symbol"] == "005930" and found["name"] == "삼성전자"
    assert found["price"] == D("72000") and found["delisted"] is False
    assert found["closes"] == [(date(2026, 1, 1), 70000.0), (date(2026, 1, 2), 71000.0),
                               (date(2026, 1, 3), 72500.0)]
    assert found["warnings"] == ["단기과열"] and found["filings"] == []
    assert sorted(toss.calls) == [("prices", "005930"), ("warnings", "005930")]


def test_detail_page(market):
    text = page("/stocks/005930", Toss())
    assert "삼성전자" in text and "005930" in text
    price = section(text, "price")
    assert "72,000원" in price and "2026-12-01 10:20:30" in price
    chart = section(text, "chart")
    assert "일봉 종가 (저장된 마지막 날짜: 2026-01-03)" in chart and "<polyline" in chart
    assert NO_WARNINGS in section(text, "warnings")
    assert NO_FILINGS in section(text, "filings")
    assert UNKNOWN not in text


def test_only_the_last_250_closes(market):
    bars("000020", [float(i) for i in range(1, 301)])
    closes = stocks.detail("000020", None)["closes"]
    assert len(closes) == 250
    assert closes[0][1] == 51.0 and closes[-1][1] == 300.0


@pytest.mark.parametrize("symbol", [
    "999999", "abcdef", "00593", "0059300", "005930%0A", "%2e%2e", "..%2F..%2Fetc",
    "%2E%2E%2Fkr", "005930/extra", "005930/", "", "<b>aaa", "%EF%BC%90%EF%BC%90%EF%BC%95"])
def test_unknown_or_unsafe_symbol_is_404(market, symbol):
    toss = Toss()
    text = page(f"/stocks/{symbol}", toss, status=404)
    assert NOT_FOUND in text and "<b>aaa" not in text
    assert toss.calls == []


def test_lowercase_symbol_is_404_even_when_stored():
    meta({"00593K": ("우선주", False)})
    assert stocks.detail("00593k", None) is None
    assert stocks.detail("00593K", None)["name"] == "우선주"


def test_symbol_is_checked_before_anything_is_read(monkeypatch, market):
    def refuse(*a):
        raise AssertionError("read for a refused symbol")

    monkeypatch.setattr(stocks, "load_meta", refuse)
    monkeypatch.setattr(stocks, "load_bars", refuse)
    for symbol in ("../etc", "005930\n", "abcdef"):
        assert stocks.detail(symbol, None) is None


def test_no_meta_file_is_404():
    assert NOT_FOUND in page("/stocks/005930", Toss(), status=404)


def test_no_bars(market):
    text = page("/stocks/000020", Toss())
    assert NO_BARS in section(text, "chart") and 'class="chart"' not in text


def test_one_bar_shows_its_date_and_close(market):
    bars("000020", [1234.0])
    chart = section(page("/stocks/000020", Toss()), "chart")
    assert "저장된 마지막 날짜: 2026-01-01" in chart and "1,234원" in chart
    assert "<svg" not in chart and NO_BARS not in chart


def test_unreadable_bars_are_unknown(market):
    (data_root() / "kr" / "1d" / "000020.parquet").write_bytes(b"not parquet")
    chart = section(page("/stocks/000020", Toss()), "chart")
    assert UNKNOWN in chart and NO_BARS not in chart


def test_delisted_stock(market):
    gone = TossApiError(404, "stock-not-found", "rid")
    text = page("/stocks/000010", Toss(price=None, warnings=gone))
    assert "상장폐지된 종목입니다" in text
    assert UNKNOWN in section(text, "price") and UNKNOWN in section(text, "warnings")
    assert NO_WARNINGS not in text and not ZERO_WON.search(text)


@pytest.mark.parametrize("error", [
    TossApiError(403, "x", "rid"), TossApiError(429, "x", "rid"),
    RuntimeError("secret 123-45-678901")])
def test_toss_failure_keeps_the_page(market, error, caplog):
    filings(("1", "005930", date(2026, 1, 2), "분기보고서", "삼성전자"))
    text = page("/stocks/005930", Toss(price=error, warnings=error))
    assert UNKNOWN in section(text, "price") and UNKNOWN in section(text, "warnings")
    assert NO_WARNINGS not in text and not ZERO_WON.search(text)
    assert "삼성전자" in text and "<polyline" in text and "분기보고서" in text
    assert "123-45" not in text and "123-45" not in caplog.text
    assert type(error).__name__ in caplog.text


def test_one_toss_failure_does_not_hide_the_other(market):
    found = stocks.detail("005930", Toss(price=TossApiError(500, "x", "r"),
                                         warnings=[{"warningType": "OVERHEATED"}]))
    assert found["price"] is None and found["warnings"] == ["단기과열"]
    found = stocks.detail("005930", Toss(warnings=TossApiError(500, "x", "r")))
    assert found["price"] == D("72000") and found["warnings"] is None


@pytest.mark.parametrize("price", ["0", "-1", "abc", "NaN", "Infinity", None])
def test_unusable_price_is_unknown_not_zero(market, price):
    text = page("/stocks/005930", Toss(price=price))
    assert UNKNOWN in section(text, "price") and not ZERO_WON.search(text)


def test_warning_labels(market):
    codes = ["LIQUIDATION_TRADING", "OVERHEATED", "INVESTMENT_WARNING", "INVESTMENT_RISK",
             "VI_STATIC", "VI_DYNAMIC", "VI_STATIC_AND_DYNAMIC", "STOCK_WARRANTS",
             "<i>NEW"]
    toss = Toss(warnings=[{"warningType": c} for c in codes])
    assert stocks.detail("005930", toss)["warnings"] == [
        "정리매매", "단기과열", "투자경고", "투자위험", "변동성완화장치", "신주인수권",
        "기타 유의사항 (<i>NEW)"]
    shown = section(page("/stocks/005930", toss), "warnings")
    assert "정리매매" in shown and "<i>" not in shown and "&lt;i&gt;" in shown


@pytest.mark.parametrize("answer", [None, {"a": 1}, [{}], ["OVERHEATED"]])
def test_unreadable_warnings_are_unknown(market, answer):
    toss = Toss()
    toss.warnings = answer
    assert stocks.detail("005930", toss)["warnings"] is None


# ------------------------------------------------------------------ filings
def test_filings_newest_first_and_only_this_stock(market):
    filings(("1", "005930", date(2026, 1, 5), "오래된 공시", "갑"),
            ("3", "005930", date(2026, 3, 1), "최신 <b>공시", "을"),
            ("2", "005930", date(2026, 2, 1), "중간 공시", None),
            ("4", "000020", date(2026, 4, 1), "다른 회사", "병"))
    found = stocks.detail("005930", None)["filings"]
    assert [f["title"] for f in found] == ["최신 <b>공시", "중간 공시", "오래된 공시"]
    assert found[0] == {"filed_date": date(2026, 3, 1), "filing_id": "3",
                        "title": "최신 <b>공시", "filer": "을"}
    assert found[1]["filer"] == ""
    shown = section(page("/stocks/005930", Toss()), "filings")
    assert shown.index("2026-03-01") < shown.index("2026-02-01") < shown.index("2026-01-05")
    assert "다른 회사" not in shown and "<b>" not in shown and "None" not in shown


def test_latest_20_filings(market):
    filings(*[(f"{i:02d}", "005930", date(2026, 1, i), f"공시{i}", "갑")
              for i in range(1, 26)])
    found = stocks.detail("005930", None)["filings"]
    assert len(found) == 20
    assert found[0]["title"] == "공시25" and found[-1]["title"] == "공시6"


def test_unreadable_filings_are_unknown(market):
    path = data_root() / "kr" / "events" / "filings.parquet"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not parquet")
    shown = section(page("/stocks/005930", Toss()), "filings")
    assert UNKNOWN in shown and NO_FILINGS not in shown


# ------------------------------------------------------------------ the 10 minute cache
def test_meta_and_filings_are_read_once_in_10_minutes(monkeypatch, market):
    now = [1000.0]
    monkeypatch.setattr(stocks, "_now", lambda: now[0])
    reads = []
    for name in ("load_meta", "load_filings"):
        real = getattr(stocks, name)
        monkeypatch.setattr(stocks, name,
                            lambda m, real=real, name=name: (reads.append(name), real(m))[1])
    stocks.detail("005930", None)
    meta({"005930": ("새 이름", False)})
    filings(("1", "005930", date(2026, 1, 2), "새 공시", "갑"))
    now[0] += 599
    found = stocks.detail("005930", None)
    assert found["name"] == "삼성전자" and found["filings"] == []
    assert sorted(reads) == ["load_filings", "load_meta"]
    now[0] += 2
    found = stocks.detail("005930", None)
    assert found["name"] == "새 이름" and found["filings"][0]["title"] == "새 공시"
    assert len(reads) == 4


def test_a_failed_read_is_not_cached():
    assert stocks.search("삼성") is None
    meta({"005930": ("삼성전자", False)})
    assert symbols(stocks.search("삼성")) == ["005930"]


# ------------------------------------------------------------------ a slow Toss
class Hanging(Toss):
    """Every call blocks until `release` is set."""

    def __init__(self):
        super().__init__()
        self.release = threading.Event()

    @staticmethod
    def threads() -> list[threading.Thread]:
        return [t for t in threading.enumerate() if t.name == stocks.THREAD_NAME]

    def _answer(self, value):
        self.release.wait(5)
        return value

    def finish(self) -> None:
        self.release.set()
        for t in self.threads():
            t.join(5)
        assert self.threads() == []


def test_the_page_waits_at_most_about_15_seconds():
    assert 0 < stocks.TOSS_WAIT_S <= 14


def test_a_hanging_toss_does_not_hold_the_page_or_pile_up_threads(monkeypatch, market):
    monkeypatch.setattr(stocks, "TOSS_WAIT_S", 0.2)
    toss = Hanging()
    client = logged_in(toss)
    try:
        for _ in range(3):
            started = time.monotonic()
            response = client.get("/stocks/005930")
            # one shared wait, not one per call
            assert time.monotonic() - started < 0.38
            assert response.status_code == 200
            text = response.text
            assert UNKNOWN in section(text, "price")
            assert UNKNOWN in section(text, "warnings")
            assert "삼성전자" in text and "<polyline" in text
            assert NO_WARNINGS not in text
        assert sorted(toss.calls) == [("prices", "005930"), ("warnings", "005930")]
        assert len(toss.threads()) == 2
        assert section(client.get("/stocks").text, "indices").count(UNKNOWN) == 2
        assert len(toss.threads()) == 3
    finally:
        toss.finish()
    # once Toss answers again, the next page asks again and shows the values
    assert "72,000원" in client.get("/stocks/005930").text
    assert len(toss.calls) == 5


def test_hanging_calls_are_limited_over_all_stocks():
    names = {f"{i:06d}": (f"회사{i}", False) for i in range(10)}
    meta(names)
    toss, calls = Hanging(), stocks.TossCalls(wait=0.01)
    try:
        for symbol in names:
            found = stocks.detail(symbol, toss, calls)
            assert found["price"] is None and found["warnings"] is None
        assert len(toss.threads()) == stocks.MAX_RUNNING
        assert len(toss.calls) == stocks.MAX_RUNNING
    finally:
        toss.finish()


# ------------------------------------------------------------------ top by market cap
def board_meta(rows: dict[str, tuple]) -> None:
    """rows: symbol -> (name, board, security_type, common, delisted)."""
    save_meta("kr", pd.DataFrame(
        {"name": [r[0] for r in rows.values()], "market_board": [r[1] for r in rows.values()],
         "security_type": [r[2] for r in rows.values()],
         "is_common_share": [r[3] for r in rows.values()],
         "delisted": [r[4] for r in rows.values()]},
        index=pd.Index(list(rows), name="symbol")))


@pytest.fixture
def boards():
    board_meta({
        "005930": ("삼성전자", "KOSPI", "STOCK", True, False),
        "000660": ("SK하이닉스", "KOSPI", "STOCK", True, False),
        "005935": ("삼성전자우", "KOSPI", "STOCK", False, False),
        "069500": ("KODEX 200", "KOSPI", "ETF", False, False),
        "000010": ("삼성옛날", "KOSPI", "STOCK", True, True),
        "247540": ("에코프로비엠", "KOSDAQ", "STOCK", True, False),
    })


class RankToss(Toss):
    def __init__(self, shares: dict, prices: dict, **kw):
        super().__init__(**kw)
        self.shares, self.price_map = shares, prices

    def get_stocks(self, symbols):
        self.calls.append(("stocks", *symbols))
        return [{"symbol": s, "sharesOutstanding": self.shares[s]}
                for s in symbols if s in self.shares]

    def get_prices(self, symbols):
        self.calls.append(("prices", *symbols))
        return [{"symbol": s, "lastPrice": self.price_map[s], "currency": "KRW"}
                for s in symbols if s in self.price_map]


def rank_toss(**changes):
    shares = {"005930": "1000", "000660": "100", "247540": "10"}
    prices = {"005930": "100", "000660": "2000", "247540": "5"}
    return RankToss({**shares, **changes.get("shares", {})},
                    {**prices, **changes.get("prices", {})})


def test_top_is_by_market_cap_per_board_common_listed_stocks_only(boards):
    toss = rank_toss()
    got = stocks.top(toss, stocks.TossCalls())
    assert symbols(got["KOSPI"]) == ["000660", "005930"]      # 200,000 > 100,000
    assert symbols(got["KOSDAQ"]) == ["247540"]
    assert got["KOSPI"][0]["price"] == D("2000") and got["KOSPI"][0]["cap"] == D("200000")
    asked = {s for call in toss.calls for s in call[1:]}
    assert not asked & {"005935", "069500", "000010"}


def test_top_is_cut_at_100(monkeypatch, boards):
    monkeypatch.setattr(stocks, "TOP_N", 1)
    assert symbols(stocks.top(rank_toss(), stocks.TossCalls())["KOSPI"]) == ["000660"]


def test_top_leaves_out_unusable_values_instead_of_ranking_them_as_zero(boards):
    toss = rank_toss(shares={"000660": None}, prices={"247540": "0"})
    got = stocks.top(toss, stocks.TossCalls())
    assert symbols(got["KOSPI"]) == ["005930"]
    assert got["KOSDAQ"] == []


def test_top_is_asked_once_in_10_minutes_and_a_failure_is_not_kept(boards):
    calls = stocks.TossCalls()
    broken = rank_toss()
    broken.get_prices = lambda symbols: (_ for _ in ()).throw(RuntimeError("x"))
    assert stocks.top(broken, calls) is None
    toss = rank_toss()
    stocks.top(toss, calls)
    count = len(toss.calls)
    assert stocks.top(toss, calls) is not None and len(toss.calls) == count


def test_top_without_a_client_is_unknown(boards):
    assert stocks.top(None) is None


def test_stocks_page_shows_the_chosen_board(boards):
    text = page("/stocks", rank_toss())
    top = section(text, "top")
    assert "SK하이닉스" in top and "에코프로비엠" not in top
    assert top.index("SK하이닉스") < top.index("삼성전자")
    assert 'href="/stocks/000660"' in top and 'href="/stocks?board=KOSDAQ"' in top
    assert "에코프로비엠" in section(page("/stocks?board=KOSDAQ", rank_toss()), "top")
    assert "SK하이닉스" in section(page("/stocks?board=nonsense", rank_toss()), "top")


def test_stocks_page_with_a_query_does_not_ask_for_the_top(boards):
    toss = rank_toss()
    text = page("/stocks?q=005930", toss)
    assert 'id="top"' not in text
    assert not any(call[0] == "stocks" for call in toss.calls)


def test_stocks_page_top_unknown_when_toss_fails(boards):
    assert UNKNOWN in section(page("/stocks", Toss()), "top")      # Toss has no get_stocks


# ------------------------------------------------------------------ rankings
def ohlcv(symbol: str, closes: list[float], volumes: list[float], start: str) -> None:
    index = pd.date_range(start, periods=len(closes), freq="D")
    save_daily("kr", symbol, pd.DataFrame(
        {"open": closes, "high": closes, "low": closes, "close": closes, "volume": volumes},
        index=index))


@pytest.fixture
def movers():
    board_meta({"000001": ("오름", "KOSPI", "STOCK", True, False),
                "000002": ("내림", "KOSDAQ", "STOCK", True, False),
                "000003": ("멈춤", "KOSPI", "STOCK", True, False),
                "000004": ("우선", "KOSPI", "STOCK", False, False)})
    ohlcv("000001", [100.0, 110.0], [10, 10], "2026-03-02")
    ohlcv("000002", [200.0, 180.0], [10, 1000], "2026-03-02")
    ohlcv("000003", [100.0, 150.0], [10, 10], "2026-03-01")         # ends a day earlier
    ohlcv("000004", [100.0, 150.0], [10, 10], "2026-03-02")


def test_rankings_use_the_latest_date_only(movers):
    got = stocks.read_rankings()
    assert got["date"] == date(2026, 3, 3)
    assert symbols(got["up"]) == ["000001", "000002"]
    assert symbols(got["down"]) == ["000002", "000001"]
    assert symbols(got["value"]) == ["000002", "000001"]
    assert got["up"][0]["change"] == pytest.approx(0.10)
    assert got["value"][0]["value"] == pytest.approx(180_000.0)


def test_rankings_none_without_data():
    assert stocks.read_rankings() is None
    text = page("/stocks?rank=up")
    assert UNKNOWN in section(text, "rank") or "계산 중" in section(text, "rank")


def test_rank_page_shows_the_date(movers):
    client = logged_in()
    for _ in range(50):
        text = client.get("/stocks?rank=value").text
        if "계산 중" not in text:
            break
        time.sleep(0.05)
    rank = section(text, "rank")
    assert "2026-03-03" in rank and "종가×거래량" in rank
    assert rank.index("내림") < rank.index("오름") and "멈춤" not in rank
    assert 'id="top"' not in text
    assert 'id="top"' in client.get("/stocks?rank=zzz").text


def test_one_newer_file_does_not_decide_the_ranking_date():
    board_meta({f"00000{i}": (f"종목{i}", "KOSPI", "STOCK", True, False) for i in range(1, 5)})
    for i in range(1, 4):
        ohlcv(f"00000{i}", [100.0, 100.0 + i], [10, 10], "2026-03-01")      # end 03-02
    ohlcv("000004", [100.0, 200.0], [10, 10], "2026-03-02")                 # ends 03-03
    got = stocks.read_rankings()
    assert got["date"] == date(2026, 3, 2)
    assert symbols(got["up"]) == ["000003", "000002", "000001"]
