"""Financial-statement ranking: collection, point-in-time factors, one selection, one
judgement. A fake DART client, synthetic prices, tmp roots."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from autotrade import pipeline
from autotrade.data.store import save_daily, save_meta
from autotrade.flows import model
from autotrade.study import fundamentals as F

DAYS = pd.bdate_range("2015-01-01", "2024-09-20")
SYMBOLS = [f"1{i:05d}" for i in range(12)]


def row(corp, account, now, before, year=2019, fs="CFS", rcept="20200330000001", ord_=1):
    return {"corp_code": corp, "bsns_year": str(year), "fs_div": fs, "account_nm": account,
            "thstrm_amount": now, "frmtrm_amount": before, "rcept_no": rcept, "ord": str(ord_)}


class Client:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def corp_codes(self):
        return pd.DataFrame({"corp_code": ["C1", "C2", "C9"], "stock_code": ["100000", "100001", ""],
                             "corp_name": ["a", "b", "c"]})

    def multi_accounts(self, corps, year):
        self.calls.append((tuple(corps), year))
        return [r for r in self.rows if r["corp_code"] in corps and r["bsns_year"] == str(year)]


def test_collect_prefers_consolidated_and_parses_amounts():
    rows = [row("C1", "매출액", "1,000", "800"), row("C1", "매출액", "5", "5", fs="OFS"),
            row("C1", "영업이익", "-50", "-"), row("C1", "당기순이익(손실)", "30", "20"),
            row("C1", "당기순이익(손실)", "999", "999", ord_=2),
            row("C1", "자산총계", "2,000", "1"), row("C1", "부채총계", "500", "1"),
            row("C1", "자본총계", "1,500", "1"),
            row("C2", "매출액", "70", "60", fs="OFS")]
    got = F.collect(Client(rows), ["100000", "100001", "999999"], years=[2019])
    assert got == {"symbols": 2, "rows": 2}
    table = F.load().set_index("symbol")
    first = table.loc["100000"]
    assert first["fs"] == "CFS" and first["revenue"] == 1000 and first["revenue_prev"] == 800
    assert first["op_income"] == -50 and np.isnan(first["op_income_prev"])
    assert first["net_income"] == 30                          # first row of the account
    assert first["rcept_date"] == pd.Timestamp("2020-03-30")
    assert table.loc["100001"]["fs"] == "OFS"


def table(*rows) -> pd.DataFrame:
    base = {"fs": "CFS", "revenue": 100.0, "revenue_prev": 80.0, "op_income": 10.0,
            "op_income_prev": -5.0, "net_income": 5.0, "assets": 200.0, "liabilities": 50.0,
            "equity": 150.0}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_factors_start_the_day_after_the_filing_and_expire():
    dates = pd.bdate_range("2020-03-25", "2021-09-30")
    t = table({"symbol": "A", "year": 2019, "rcept_date": pd.Timestamp("2020-03-30")})
    got = F.factors(t, dates, ["A", "B"])
    assert np.isnan(got["roe"].loc["2020-03-30", "A"])
    assert got["roe"].loc["2020-03-31", "A"] == pytest.approx(5 / 150)
    assert got["roa"].loc["2020-03-31", "A"] == pytest.approx(0.05)
    assert got["margin"].loc["2020-03-31", "A"] == pytest.approx(0.1)
    assert got["debt"].loc["2020-03-31", "A"] == pytest.approx(0.25)
    assert got["sales_growth"].loc["2020-03-31", "A"] == pytest.approx(0.25)
    assert got["op_growth"].loc["2020-03-31", "A"] == pytest.approx(3.0)
    assert np.isnan(got["roe"].loc["2021-06-30", "A"])       # older than 450 days
    assert got["roe"]["B"].isna().all()


def test_a_late_amendment_of_an_old_year_does_not_replace_a_newer_one():
    dates = pd.bdate_range("2020-01-01", "2021-12-31")
    t = table({"symbol": "A", "year": 2020, "rcept_date": pd.Timestamp("2021-03-10"),
               "net_income": 30.0},
              {"symbol": "A", "year": 2019, "rcept_date": pd.Timestamp("2021-06-01"),
               "net_income": -99.0},
              {"symbol": "B", "year": 2019, "rcept_date": pd.Timestamp("2020-03-10"),
               "equity": -1.0, "revenue_prev": 0.0})
    got = F.factors(t, dates, ["A", "B"])
    assert got["roe"].loc["2021-07-01", "A"] == pytest.approx(0.2)
    assert np.isnan(got["roe"].loc["2020-04-01", "B"])       # negative equity
    assert np.isnan(got["sales_growth"].loc["2020-04-01", "B"])


def test_rank_scores_need_every_input_and_prefer_low_debt():
    index = pd.bdate_range("2020-01-01", periods=2)
    cols = ["A", "B", "C"]

    def frame(values):
        return pd.DataFrame([values, values], index=index, columns=cols, dtype=float)
    values = {k: frame([1, 2, 3]) for k in F.QUALITY}
    values["debt"] = frame([0.9, 0.5, 0.1])
    values["roe"] = frame([1, 2, np.nan])
    mask = frame([1, 1, 1]).astype(bool)
    got = F.rank_scores(values, mask, F.QUALITY)
    assert set(got.index.get_level_values("symbol")) == {"A", "B"}
    assert got.loc[(index[0], "B")] > got.loc[(index[0], "A")]
    flipped = F.rank_scores({"debt": values["debt"]}, mask, ["debt"])
    assert flipped.loc[(index[0], "C")] == 1.0                # lowest debt ranks best


def test_judge_needs_all():
    good = {"annual": 0.2, "index_annual": 0.1, "profit_factor": 1.5, "mdd": 0.1,
            "n_trades": 80, "top_removed": 1.0}
    assert all(F.judge(good).values())
    for key, bad, check in (("annual", 0.1, "beats_index"), ("profit_factor", 1.1, "profit_factor"),
                            ("mdd", 0.2, "mdd"), ("n_trades", 59, "min_trades"),
                            ("top_removed", 0.0, "top_removed"),
                            ("annual", float("nan"), "beats_index")):
        assert [k for k, ok in F.judge({**good, key: bad}).items() if not ok] == [check]


def bars(seed: int, price: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0.0002, 0.015, len(DAYS))))
    open_ = close * (1 + rng.normal(0, 0.004, len(DAYS)))
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.01,
                         "low": np.minimum(open_, close) * 0.99, "close": close,
                         "volume": rng.integers(1_000, 9_000, len(DAYS)).astype(float)},
                        index=DAYS)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    synced = tmp_path / "synced.yaml"
    synced.write_text("commission_rate: {kr: 0.00015, us: 0.001}\nusd_krw: 1400\n"
                      "synced_at: '2026-12-01T00:00:00'\n", encoding="utf-8")
    monkeypatch.setenv("AUTOTRADE_SYNCED", str(synced))
    monkeypatch.setitem(model.LGBM_PARAMS, "n_estimators", 3)
    monkeypatch.setitem(model.LGBM_PARAMS, "min_data_in_leaf", 50)
    meta, filings = [], []
    rng = np.random.default_rng(5)
    for i, s in enumerate(SYMBOLS):
        save_daily("kr", s, bars(i, 8_000.0 + 3_000 * i))
        meta.append({"symbol": s, "name": f"name-{s}", "security_type": "STOCK",
                     "product": "stock", "is_common_share": True, "delisted": False,
                     "source": "toss", "market_board": "KOSPI"})
        for year in range(2015, 2024):
            v = rng.uniform(1, 2, 9)
            filings.append({"symbol": s, "year": year, "fs": "CFS",
                            "rcept_date": pd.Timestamp(f"{year + 1}-03-20"),
                            "revenue": 100 * v[0], "revenue_prev": 100 * v[1],
                            "op_income": 10 * v[2], "op_income_prev": 10 * v[3],
                            "net_income": 5 * v[4], "assets": 200 * v[5],
                            "liabilities": 80 * v[6], "equity": 100 * v[7]})
    save_daily("kr", "069500", bars(99, 30_000.0))
    meta.append({"symbol": "069500", "name": "index", "security_type": "ETF", "product": "etf",
                 "is_common_share": True, "delisted": False, "source": "toss",
                 "market_board": "KOSPI"})
    save_meta("kr", pd.DataFrame(meta).set_index("symbol"))
    F.save(pd.DataFrame(filings))


def rows():
    path = F.log_path()
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_select_then_validate_once(lab):
    with pytest.raises(pipeline.LabError, match="fundamentals-select"):
        F.validate()
    got = F.select()
    assert [r["params"]["setting"] for r in rows()] == list(F.SETTINGS)
    assert got["setting"] in F.SETTINGS
    assert max(r["period"][1] for r in rows()) == "2022-07-07"
    out = F.validate()
    assert set(out["checks"]) == {"beats_index", "profit_factor", "mdd", "min_trades",
                                  "top_removed"}
    assert rows()[-1]["stage"] == "validate"
    text = F.report_path().read_text(encoding="utf-8")
    assert ("합격" in text) and "KODEX200" in text and "name-1" not in text
    for symbol in SYMBOLS:
        assert symbol not in text
    with pytest.raises(pipeline.LabError, match="once"):
        F.validate()
    with pytest.raises(pipeline.LabError, match="validated"):
        F.select()


def test_select_ignores_everything_after_the_train_end(lab):
    first = F.select()
    for i, s in enumerate(SYMBOLS):
        old, new = bars(i, 8_000.0 + 3_000 * i), bars(i + 50, 9_000.0)
        later = old.index > pd.Timestamp("2022-07-07")
        old.loc[later] = new.loc[later].to_numpy()
        save_daily("kr", s, old)
    table_ = F.load()
    table_.loc[table_["rcept_date"] > "2022-07-07", "net_income"] = -1e9
    F.save(table_)
    F.log_path().unlink()
    assert F.select()["sharpe"] == first["sharpe"]


def test_validate_stops_without_enough_financials(lab):
    F.save(F.load().head(3))
    with pytest.raises(pipeline.LabError, match="financial"):
        F.select()
    assert rows() == []


def test_report_shows_data_end_exits_and_limits(lab):
    F.select()
    F.validate()
    text = F.report_path().read_text(encoding="utf-8")
    assert "자료 끝 청산" in text and "자본" in text and "정정" in text


def test_a_report_that_cannot_be_built_does_not_spend_the_validation(lab, monkeypatch):
    F.select()

    def broken(*a):
        raise ValueError("cannot format")
    monkeypatch.setattr(F, "_report", broken)
    with pytest.raises(ValueError):
        F.validate()
    assert [r["stage"] for r in rows()] == ["screen"] * 4
    assert not F.report_path().exists()
