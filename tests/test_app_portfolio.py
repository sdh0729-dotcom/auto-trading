"""Sector weights and the portfolio review: pure calculations on the paper holdings."""
from __future__ import annotations

import json
from decimal import Decimal as D

from autotrade.app import portfolio as pf
from autotrade.data.store import data_root


def h(symbol, qty, avg, price, sector=None, net=None):
    return {"symbol": symbol, "quantity": qty, "avg_price": D(avg), "price": D(price),
            "sector": sector, "pnl": None if net is None else D(net)}


def test_no_holdings_gives_an_empty_review():
    r = pf.review([], D(1000000))
    assert r["rows"] == [] and r["sectors"] == [] and r["warnings"] == []
    assert r["held"] == 0 and r["cash_weight"] == D("100.0")
    assert r["total_pnl"] == 0 and r["total_rate"] is None and r["max_stock"] is None


def test_stock_rate_uses_average_price():
    r = pf.review([h("A", 10, 1000, 1100, "반도체")], D(0))
    assert r["rows"][0]["rate"] == D("0.1")
    assert r["total_pnl"] == D(1000) and r["total_rate"] == D("0.1")


def test_unclassified_symbol_goes_to_etc():
    r = pf.review([h("A", 1, 100, 100, None), h("B", 1, 100, 100, "")], D(0))
    assert [s["name"] for s in r["sectors"]] == [pf.UNCLASSIFIED]
    assert r["sectors"][0]["weight"] == D("100.0")


def test_weights_sum_to_exactly_100_after_rounding():
    holdings = [h("A", 1, 1, 100, "x"), h("B", 1, 1, 100, "y"), h("C", 1, 1, 100, "z")]
    r = pf.review(holdings, D(0))
    assert sum(s["weight"] for s in r["sectors"]) == D("100.0")
    assert sorted(s["weight"] for s in r["sectors"]) == [D("33.3"), D("33.3"), D("33.4")]
    assert sum(x["weight"] for x in r["rows"]) == D("100.0")


def test_cash_weight_is_against_the_total_assets():
    r = pf.review([h("A", 10, 100, 100, "x")], D(1000))      # held 1000, cash 1000
    assert r["cash_weight"] == D("50.0")
    assert r["sectors"][0]["weight"] == D("100.0")           # held basis
    assert r["sectors"][0]["weight_total"] == D("50.0")      # cash included


def test_sector_value_is_summed_across_stocks():
    r = pf.review([h("A", 1, 1, 300, "반도체"), h("B", 1, 1, 100, "반도체"),
                   h("C", 1, 1, 600, "은행")], D(0))
    assert [(s["name"], s["weight"]) for s in r["sectors"]] == [
        ("은행", D("60.0")), ("반도체", D("40.0"))]


def test_sector_concentration_warning_over_the_limit():
    r = pf.review([h("A", 1, 1, 350, "반도체"), h("B", 1, 1, 650, "은행")], D(0))
    assert any("은행" in w and "65.0%" in w for w in r["warnings"])
    assert not any("반도체" in w for w in r["warnings"])


def test_exactly_at_the_limit_does_not_warn():
    r = pf.review([h("A", 1, 1, 400, "반도체"), h("B", 1, 1, 300, "은행"),
                   h("C", 1, 1, 300, "화학")], D(0))
    assert not any("업종" in w for w in r["warnings"])


def test_unclassified_is_never_a_sector_warning():
    r = pf.review([h("A", 1, 1, 900, None), h("B", 1, 1, 100, "은행")], D(0))
    assert not any("업종" in w for w in r["warnings"])


def test_largest_stock_share_and_warning():
    r = pf.review([h("A", 1, 1, 700, "x"), h("B", 1, 1, 300, "y")], D(0))
    assert r["max_stock"] == {"symbol": "A", "weight": D("70.0")}
    assert any("종목" in w and "A" in w for w in r["warnings"])


def test_unknown_price_makes_everything_unknown_not_zero():
    bad = h("A", 1, 100, 100, "x")
    bad["price"] = None
    assert pf.review([bad, h("B", 1, 1, 1, "y")], D(0)) is None


def test_net_pnl_is_summed_when_every_stock_has_it():
    r = pf.review([h("A", 1, 100, 110, "x", net=-5), h("B", 1, 100, 90, "y", net=-20)], D(0))
    assert r["net_pnl"] == D(-25)
    r = pf.review([h("A", 1, 100, 110, "x", net=-5), h("B", 1, 100, 90, "y")], D(0))
    assert r["net_pnl"] is None


def test_round_weights_keeps_the_sum_at_100():
    assert sum(pf.round_weights([D("12.25"), D("87.75")])) == D("100.0")
    assert sum(pf.round_weights([D("33.333"), D("33.333"), D("33.334")])) == D("100.0")
    assert pf.round_weights([]) == []
    assert pf.round_weights([D("0.04"), D("99.96")]) == [D("0.0"), D("100.0")]


def test_sector_file_missing_or_corrupt_is_empty():
    assert pf.load_sectors() == {}
    path = data_root() / "kr" / "sectors.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    assert pf.load_sectors() == {}


def test_sector_file_round_trip():
    pf.save_sectors({"005930": "반도체", "000020": " "})
    assert pf.load_sectors() == {"005930": "반도체"}
    assert json.loads((data_root() / "kr" / "sectors.json").read_text())["sectors"]
    pf.save_sectors({"005930": "전기전자"})                  # the cache sees the new file
    assert pf.load_sectors() == {"005930": "전기전자"}
