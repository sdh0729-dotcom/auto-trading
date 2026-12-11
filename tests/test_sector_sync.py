"""Filling data/kr/sectors.json from Toss's sector list (no network: a fake client)."""
import json

import pytest

from autotrade.app import portfolio, sector_sync
from tests.test_toss import BASE, client  # noqa: F401  (the respx client fixture)


class FakeClient:
    def __init__(self, sectors, stocks, fail=()):
        self.sectors, self.stocks, self.fail, self.asked = sectors, stocks, set(fail), []

    def get_sectors(self):
        return self.sectors

    def get_sector_stocks(self, sector_id, market="KR"):
        self.asked.append((sector_id, market))
        if sector_id in self.fail:
            raise RuntimeError("boom")
        return [{"symbol": s, "name": s} for s in self.stocks.get(sector_id, [])]


SECTORS = [
    {"sectorId": "10", "name": "반도체", "depth": 0, "parentSectorId": None},
    {"sectorId": "20", "name": "자동차", "depth": 0, "parentSectorId": None},
    {"sectorId": "42", "name": "메모리", "depth": 1, "parentSectorId": "10"},
]


def test_only_top_level_sectors_are_asked_for_korean_stocks():
    c = FakeClient(SECTORS, {"10": ["005930"], "20": ["005380"]})
    assert sector_sync.build_mapping(c) == {"005930": "반도체", "005380": "자동차"}
    assert c.asked == [("10", "KR"), ("20", "KR")]          # the sub-sector 42 is not asked


def test_a_stock_in_two_top_level_sectors_keeps_the_first():
    c = FakeClient(SECTORS, {"10": ["005930"], "20": ["005930", "005380"]})
    assert sector_sync.build_mapping(c)["005930"] == "반도체"


def test_one_failing_sector_stops_the_whole_run_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADE_DATA", str(tmp_path))
    portfolio.save_sectors({"005930": "옛값"})
    c = FakeClient(SECTORS, {"10": ["005930"]}, fail={"20"})
    with pytest.raises(RuntimeError):
        sector_sync.run(c)
    assert portfolio.load_sectors() == {"005930": "옛값"}      # the old file is untouched


def test_run_writes_the_cache_file_the_portfolio_page_reads(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADE_DATA", str(tmp_path))
    c = FakeClient(SECTORS, {"10": ["005930"], "20": ["005380"]})
    assert sector_sync.run(c) == 2
    assert portfolio.load_sectors() == {"005930": "반도체", "005380": "자동차"}


def test_an_empty_answer_does_not_wipe_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADE_DATA", str(tmp_path))
    portfolio.save_sectors({"005930": "반도체"})
    with pytest.raises(ValueError):
        sector_sync.run(FakeClient(SECTORS, {}))
    assert portfolio.load_sectors() == {"005930": "반도체"}


def test_client_reads_the_sector_list_and_the_stocks_of_one_sector(respx_mock, client):  # noqa: F811
    respx_mock.get(f"{BASE}/api/v1/sectors").respond(
        json={"result": {"sectors": SECTORS}})
    route = respx_mock.get(f"{BASE}/api/v1/sectors/10/stocks").respond(
        json={"result": {"stocks": [{"symbol": "005930", "name": "삼성전자"}]}})
    assert client.get_sectors() == SECTORS
    assert client.get_sector_stocks("10", "KR") == [{"symbol": "005930", "name": "삼성전자"}]
    assert route.calls.last.request.url.params["marketCountry"] == "KR"


@pytest.mark.parametrize("sector_id", ["../x", "a b", "", "x" * 41])
def test_client_refuses_a_bad_sector_id(client, sector_id):  # noqa: F811
    with pytest.raises(ValueError):
        client.get_sector_stocks(sector_id, "KR")
