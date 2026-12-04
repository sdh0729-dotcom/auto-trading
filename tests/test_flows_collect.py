"""Collecting the daily flow series. A fake client and a tmp data root: no network."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from autotrade.data.store import data_root, save_daily, save_meta
from autotrade.flows import collect as flows
from autotrade.toss.auth import TossApiError

TODAY = date(2026, 12, 4)


def record(day: date) -> dict:
    return {"date": day.isoformat(), "updatedAt": f"{day}T20:00:00+09:00",
            "foreigner": {"netBuyVolume": "-5"}, "individual": None,
            "institution": {"breakdown": {"trust": {"netBuyVolume": "7"}}}}


class Client:
    """Newest-first pages of `days` for every symbol and kind."""

    def __init__(self, days: list[date], missing=(), broken=()):
        self.days = sorted(days, reverse=True)
        self.missing, self.broken = set(missing), set(broken)
        self.calls: list[tuple] = []

    def get_trading_trend(self, symbol, kind, until=None, count=100):
        self.calls.append((symbol, kind, until))
        if symbol in self.missing:
            raise TossApiError(404, "stock-not-found", "r")
        if symbol in self.broken:
            raise TossApiError(500, "internal-error", "r")
        days = [d for d in self.days if until is None or d <= date.fromisoformat(until)]
        page = days[:3]                       # three records per page
        rest = days[3:]
        return {"records": [record(d) for d in page],
                "nextUntil": rest[0].isoformat() if rest else None}


def days(n: int, last: date = TODAY - timedelta(days=1)) -> list[date]:
    return [last - timedelta(days=i) for i in range(n)]


def stored(symbol: str, kind: str = "investor-trading") -> pd.DataFrame:
    return pd.read_parquet(flows.flow_path(kind, symbol))


def test_all_pages_are_stored_oldest_first_with_flat_numeric_columns():
    got = flows.collect(Client(days(7)), ["005930"], today=TODAY)
    df = stored("005930")
    assert list(df.index) == sorted(pd.Timestamp(d) for d in days(7))
    assert df["foreigner.netBuyVolume"].iloc[0] == -5
    assert df["institution.breakdown.trust.netBuyVolume"].iloc[0] == 7
    assert got["complete"] == 3 and got["failed"] == 0           # one per kind


def test_todays_provisional_record_is_not_stored():
    flows.collect(Client([TODAY] + days(2)), ["005930"], today=TODAY)
    assert stored("005930").index.max() == pd.Timestamp(TODAY - timedelta(days=1))


def test_a_finished_symbol_is_not_asked_again_the_same_day():
    client = Client(days(4))
    flows.collect(client, ["005930"], today=TODAY)
    client.calls.clear()
    assert flows.collect(client, ["005930"], today=TODAY)["complete"] == 3
    assert client.calls == []


def test_a_later_run_asks_only_until_it_reaches_stored_days():
    flows.collect(Client(days(30)), ["005930"], today=TODAY)
    later = TODAY + timedelta(days=1)
    client = Client(days(31, last=TODAY))
    flows.collect(client, ["005930"], today=later)
    assert len([c for c in client.calls if c[1] == "investor-trading"]) == 1
    assert len(stored("005930")) == 31


def test_not_found_is_remembered_and_others_go_on():
    client = Client(days(2), missing={"000001"})
    got = flows.collect(client, ["000001", "005930"], today=TODAY)
    assert got["not_found"] == 3 and got["complete"] == 3
    client.calls.clear()
    flows.collect(client, ["000001"], today=TODAY)
    assert client.calls == []


def test_a_failure_stores_nothing_for_that_series_and_is_retried():
    got = flows.collect(Client(days(2), broken={"005930"}), ["005930"], today=TODAY)
    assert got["failed"] == 3 and not flows.flow_path("investor-trading", "005930").exists()
    assert flows.collect(Client(days(2)), ["005930"], today=TODAY)["complete"] == 3


def test_it_stops_after_many_failures_in_a_row(monkeypatch):
    monkeypatch.setattr(flows, "MAX_FAILURES_IN_A_ROW", 4)
    symbols = [f"{i:06d}" for i in range(10)]
    client = Client(days(1), broken=set(symbols))
    got = flows.collect(client, symbols, today=TODAY)
    assert got["stopped"] and len(client.calls) == 4


def test_a_page_that_does_not_move_back_ends_the_series():
    class Stuck(Client):
        def get_trading_trend(self, symbol, kind, until=None, count=100):
            self.calls.append((symbol, kind, until))
            return {"records": [record(TODAY - timedelta(days=1))],
                    "nextUntil": TODAY.isoformat()}

    client = Stuck([])
    got = flows.collect(client, ["005930"], today=TODAY)
    assert got["failed"] == 3 and len(client.calls) <= 6


def test_universe_is_listed_common_shares_most_traded_first():
    save_meta("kr", pd.DataFrame(
        {"market_board": ["KOSPI", "KOSDAQ", "KOSPI", "KOSPI"],
         "security_type": ["STOCK", "STOCK", "ETF", "STOCK"],
         "is_common_share": [True, True, False, True],
         "delisted": [False, False, False, True]},
        index=pd.Index(["000001", "000002", "000003", "000004"], name="symbol")))
    index = pd.date_range("2026-11-01", periods=3)
    for symbol, volume in (("000001", 10.0), ("000002", 1000.0)):
        save_daily("kr", symbol, pd.DataFrame(
            {c: [100.0] * 3 for c in ("open", "high", "low", "close")} | {"volume": [volume] * 3},
            index=index))
    assert flows.universe() == ["000002", "000001"]


def test_two_collectors_do_not_run_at_once():
    with flows.collect_lock():
        with pytest.raises(flows.Busy):
            with flows.collect_lock():
                pass


def test_the_client_asks_one_page_and_refuses_unknown_input(monkeypatch):
    from autotrade.toss.client import RATES, TossClient

    client = TossClient(auth=None, http=None, limiter=None)
    seen = []
    monkeypatch.setattr(client, "_get", lambda *args: seen.append(args) or {})
    client.get_trading_trend("005930", "short-selling", until="2026-01-02")
    assert seen == [("/api/v1/stocks/005930/short-selling", "STOCK_TRADING_TREND",
                     {"count": 100, "until": "2026-01-02"})]
    for symbol, kind in (("../x", "short-selling"), ("005930", "orders")):
        with pytest.raises(ValueError):
            client.get_trading_trend(symbol, kind)
    assert RATES["STOCK_TRADING_TREND"] <= 10
