"""The stock data and its JSON (/api/stocks...). Fakes and a tmp data root only: no server,
no network. The old server-rendered pages are gone; the same rules are checked as JSON."""
from __future__ import annotations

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
NOT_FOUND = "종목을 찾을 수 없습니다"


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


def api(path: str, toss=None, status: int = 200) -> dict:
    response = logged_in(toss).get(path)
    assert response.status_code == status, response.status_code
    return response.json()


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
    body = api("/api/stocks?q=삼성", Toss())
    assert body["results"] is None and body["more"] is False        # unknown, not "no match"


def test_stocks_api_returns_search_results_and_indices(market):
    toss = Toss()
    body = api("/api/stocks?q=삼성", toss)
    assert body["q"] == "삼성" and body["rank"] == "cap"
    assert symbols(body["results"]) == ["005930", "005935", "000010"]
    assert [r["delisted"] for r in body["results"]] == [False, False, True]
    assert body["indices"] == [{"name": "KOSPI", "value": 2812.45},
                               {"name": "KOSDAQ", "value": 845.3}]
    assert toss.calls == [("indices", "KOSPI", "KOSDAQ")]
    assert body["top"] is None                        # a search does not ask for the ranking


def test_stocks_api_without_a_query_has_no_results(market):
    assert api("/api/stocks", Toss())["results"] == []


def test_no_match(market):
    assert api("/api/stocks?q=없는회사", Toss())["results"] == []


def test_long_result_list_says_it_is_cut():
    meta({f"{i:06d}": (f"회사{i}", False) for i in range(31)})
    body = api("/api/stocks?q=회사", Toss())
    assert len(body["results"]) == 30 and body["more"] is True


@pytest.mark.parametrize("indices", [
    TossApiError(403, "x", "rid"), {}, {"KOSPI": "0", "KOSDAQ": "nan"},
    {"KOSPI": None, "KOSDAQ": "abc"}])
def test_unreadable_indices_are_unknown(market, indices):
    body = api("/api/stocks", Toss(indices=indices))
    assert [i["value"] for i in body["indices"]] == [None, None]    # never shown as 0


def test_stocks_api_works_without_a_client(market):
    assert [i["value"] for i in api("/api/stocks")["indices"]] == [None, None]
    body = api("/api/stocks/005930")
    assert body["price"] is None and body["stock"]["warnings"] is None
    assert body["closes"][-1][1] == 72500.0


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


def test_detail_api(market):
    body = api("/api/stocks/005930", Toss())
    assert body["ok"] is True and body["stock"]["name"] == "삼성전자"
    assert body["stock"]["symbol"] == "005930" and body["price"] == 72000
    assert body["stock"]["price_at"]
    assert body["closes"] == [["2026-01-01", 70000.0], ["2026-01-02", 71000.0],
                              ["2026-01-03", 72500.0]]
    assert body["stock"]["warnings"] == [] and body["stock"]["filings"] == []


def test_only_the_last_250_closes(market):
    bars("000020", [float(i) for i in range(1, 301)])
    closes = stocks.detail("000020", None)["closes"]
    assert len(closes) == 250
    assert closes[0][1] == 51.0 and closes[-1][1] == 300.0


@pytest.mark.parametrize("symbol", [
    "999999", "abcdef", "00593", "0059300", "005930%0A", "%2e%2e", "..%2F..%2Fetc",
    "%2E%2E%2Fkr", "005930/extra", "005930/", "", "<b>aaa", "%EF%BC%90%EF%BC%90%EF%BC%95"])
def test_unknown_or_unsafe_symbol_is_never_a_stock(market, symbol):
    toss = Toss()
    response = logged_in(toss).get(f"/api/stocks/{symbol}")
    assert response.status_code != 200 or "stock" not in response.json()
    assert "<b>aaa" not in response.text
    assert toss.calls == [] or symbol == ""          # "" is the search list, which asks indices


@pytest.mark.parametrize("symbol", ["999999", "abcdef", "00593", "0059300", "<b>aaa",
                                    "%EF%BC%90%EF%BC%90%EF%BC%95"])
def test_unknown_symbol_is_a_json_404_and_asks_toss_nothing(market, symbol):
    toss = Toss()
    body = api(f"/api/stocks/{symbol}", toss, status=404)
    assert body == {"ok": False, "error": NOT_FOUND} and toss.calls == []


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
    assert api("/api/stocks/005930", Toss(), status=404)["error"] == NOT_FOUND


def test_no_bars(market):
    body = api("/api/stocks/000020", Toss())
    assert body["closes"] == []                       # stored, but empty: not "unknown"


def test_one_bar_shows_its_date_and_close(market):
    bars("000020", [1234.0])
    assert api("/api/stocks/000020", Toss())["closes"] == [["2026-01-01", 1234.0]]


def test_unreadable_bars_are_unknown(market):
    (data_root() / "kr" / "1d" / "000020.parquet").write_bytes(b"not parquet")
    assert api("/api/stocks/000020", Toss())["closes"] is None


def test_delisted_stock(market):
    gone = TossApiError(404, "stock-not-found", "rid")
    body = api("/api/stocks/000010", Toss(price=None, warnings=gone))
    assert body["stock"]["delisted"] is True
    assert body["price"] is None and body["stock"]["warnings"] is None   # unknown, not 0


@pytest.mark.parametrize("error", [
    TossApiError(403, "x", "rid"), TossApiError(429, "x", "rid"),
    RuntimeError("secret 123-45-678901")])
def test_toss_failure_keeps_the_page(market, error, caplog):
    filings(("1", "005930", date(2026, 1, 2), "분기보고서", "삼성전자"))
    response = logged_in(Toss(price=error, warnings=error)).get("/api/stocks/005930")
    body = response.json()
    assert body["price"] is None and body["stock"]["warnings"] is None
    assert body["stock"]["name"] == "삼성전자" and body["closes"]
    assert [f["title"] for f in body["stock"]["filings"]] == ["분기보고서"]
    assert "123-45" not in response.text and "123-45" not in caplog.text
    assert type(error).__name__ in caplog.text


def test_one_toss_failure_does_not_hide_the_other(market):
    found = stocks.detail("005930", Toss(price=TossApiError(500, "x", "r"),
                                         warnings=[{"warningType": "OVERHEATED"}]))
    assert found["price"] is None and found["warnings"] == ["단기과열"]
    found = stocks.detail("005930", Toss(warnings=TossApiError(500, "x", "r")))
    assert found["price"] == D("72000") and found["warnings"] is None


@pytest.mark.parametrize("price", ["0", "-1", "abc", "NaN", "Infinity", None])
def test_unusable_price_is_unknown_not_zero(market, price):
    assert api("/api/stocks/005930", Toss(price=price))["price"] is None


def test_warning_labels(market):
    codes = ["LIQUIDATION_TRADING", "OVERHEATED", "INVESTMENT_WARNING", "INVESTMENT_RISK",
             "VI_STATIC", "VI_DYNAMIC", "VI_STATIC_AND_DYNAMIC", "STOCK_WARRANTS",
             "<i>NEW"]
    toss = Toss(warnings=[{"warningType": c} for c in codes])
    assert stocks.detail("005930", toss)["warnings"] == [
        "정리매매", "단기과열", "투자경고", "투자위험", "변동성완화장치", "신주인수권",
        "기타 유의사항 (<i>NEW)"]
    shown = api("/api/stocks/005930", toss)["stock"]["warnings"]
    assert shown[0] == "정리매매" and shown[-1] == "기타 유의사항 (<i>NEW)"   # data, not markup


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
    shown = api("/api/stocks/005930", Toss())["stock"]["filings"]
    assert [f["filed_date"] for f in shown] == ["2026-03-01", "2026-02-01", "2026-01-05"]
    assert "다른 회사" not in str(shown) and "None" not in str(shown)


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
    body = api("/api/stocks/005930", Toss())
    assert body["stock"]["filings"] is None and body["summaries"] is None   # unknown, not empty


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
            response = client.get("/api/stocks/005930")
            # one shared wait, not one per call
            assert time.monotonic() - started < 0.38
            assert response.status_code == 200
            body = response.json()
            assert body["price"] is None and body["stock"]["warnings"] is None
            assert body["stock"]["name"] == "삼성전자" and body["closes"]
        assert sorted(toss.calls) == [("prices", "005930"), ("warnings", "005930")]
        assert len(toss.threads()) == 2
        assert [i["value"] for i in client.get("/api/stocks").json()["indices"]] == [None, None]
        assert len(toss.threads()) == 3
    finally:
        toss.finish()
    # once Toss answers again, the next page asks again and shows the values
    assert client.get("/api/stocks/005930").json()["price"] == 72000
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


def test_stocks_api_shows_the_chosen_board(boards):
    top = api("/api/stocks", rank_toss())["top"]
    assert symbols(top) == ["000660", "005930"]       # biggest market cap first
    assert symbols(api("/api/stocks?board=KOSDAQ", rank_toss())["top"]) == ["247540"]
    assert symbols(api("/api/stocks?board=nonsense", rank_toss())["top"]) == [
        "000660", "005930"]


def test_stocks_api_with_a_query_does_not_ask_for_the_top(boards):
    toss = rank_toss()
    body = api("/api/stocks?q=005930", toss)
    assert body["top"] is None
    assert not any(call[0] == "stocks" for call in toss.calls)


def test_stocks_api_top_unknown_when_toss_fails(boards):
    assert api("/api/stocks", Toss())["top"] is None      # Toss has no get_stocks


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
    body = api("/api/stocks?rank=up")
    assert body["rank"] == "up" and body["moves"] is None      # still computing or unknown


def test_rank_api_shows_the_date(movers):
    client = logged_in()
    for _ in range(50):
        body = client.get("/api/stocks?rank=value").json()
        if body["ready"]:
            break
        time.sleep(0.05)
    assert body["ready"] is True and body["moves"]["date"] == "2026-03-03"
    rows = [r["symbol"] for r in body["moves"]["rows"]]
    assert rows == ["000002", "000001"]                # 내림 (traded more) before 오름; 멈춤 out
    assert body["top"] is None
    assert client.get("/api/stocks?rank=zzz").json()["rank"] == "cap"


def test_one_newer_file_does_not_decide_the_ranking_date():
    board_meta({f"00000{i}": (f"종목{i}", "KOSPI", "STOCK", True, False) for i in range(1, 5)})
    for i in range(1, 4):
        ohlcv(f"00000{i}", [100.0, 100.0 + i], [10, 10], "2026-03-01")      # end 03-02
    ohlcv("000004", [100.0, 200.0], [10, 10], "2026-03-02")                 # ends 03-03
    got = stocks.read_rankings()
    assert got["date"] == date(2026, 3, 2)
    assert symbols(got["up"]) == ["000003", "000002", "000001"]
