"""Combined model: disclosure features, covered universe, one selection, one judgement."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from autotrade import pipeline
from autotrade.config import load_market_raw
from autotrade.data.store import save_daily, save_meta
from autotrade.disclosure import store as events_store
from autotrade.flows import collect, model, simulate
from autotrade.study import combined as C
from autotrade.study import fundamentals
from autotrade.types import META_COLUMNS, Panel

DAYS = pd.bdate_range("2018-06-01", "2024-09-30")
SYMBOLS = [f"1{i:05d}" for i in range(12)]


def small_panel(index, columns=("A", "B")) -> Panel:
    close = pd.DataFrame(10_000.0, index=index, columns=list(columns))
    meta = pd.DataFrame(index=pd.Index(close.columns, name="symbol"), columns=META_COLUMNS)
    return Panel(close, close, close, close, close * 0 + 1, meta)


def test_disclosure_features_count_only_the_past():
    index = pd.bdate_range("2020-01-01", periods=80)
    events = pd.DataFrame([
        {"symbol": "A", "signal_date": index[10], "direction": 1, "size": 2.0, "size_ok": True},
        {"symbol": "A", "signal_date": index[12], "direction": 1, "size": np.nan, "size_ok": True},
        {"symbol": "A", "signal_date": index[10], "direction": -1, "size": np.nan, "size_ok": True},
    ])
    mask = pd.DataFrame(True, index=index, columns=["A", "B"])
    got = C.disclosure_features(replace(small_panel(index), events=events), mask)
    at = lambda day, symbol="A": got.loc[(index[day], symbol)].to_dict()
    assert list(got.columns) == list(C.DISCLOSURE_FEATURES)
    assert at(9) == {"pos_5": 0, "pos_20": 0, "neg_20": 0, "neg_60": 0, "big_pos_20": 0}
    assert at(10) == {"pos_5": 1, "pos_20": 1, "neg_20": 1, "neg_60": 1, "big_pos_20": 1}
    assert at(12)["pos_5"] == 2 and at(12)["big_pos_20"] == 1    # no size: not "big"
    assert at(15)["pos_5"] == 1
    assert at(30)["neg_20"] == 0 and at(30)["neg_60"] == 1
    assert at(75)["neg_60"] == 0
    assert at(12, "B")["pos_20"] == 0


def test_bracket_levels_can_be_given_to_the_account():
    index = pd.bdate_range("2023-01-02", periods=8)
    p = small_panel(index, ("A",))
    low = p.low.copy()
    low.iat[3, 0] = 9_500.0                                      # -5%
    p = replace(p, low=low)
    scores = pd.Series([1.0], index=pd.MultiIndex.from_tuples([(index[1], "A")],
                                                              names=["date", "symbol"]))
    costs = pipeline._cost_model(replace(load_market_raw("kr"), commission_rate=0.001), p.meta)
    account = simulate.Account(1_000_000, 1, 1_000_000, None)
    tight = simulate.run(scores, p, costs, account, 4, "bracket").fills.iloc[0]
    wide = simulate.run(scores, p, costs, account, 4, "bracket", stop=0.06, target=0.12)
    assert tight.exit_reason == "stop" and tight.exit_price == pytest.approx(9_700)
    assert wide.fills.iloc[0].exit_reason == "max_hold"
    assert wide.fills.iloc[0].stop_pct == 0.06


def test_judge_needs_all():
    good = {"annual": 0.2, "bias": 0.02, "index_annual": 0.1, "random_p95": 0.15,
            "profit_factor": 1.5, "mdd": 0.1, "n_trades": 200, "top_removed": 1.0}
    assert all(C.judge(good).values())
    for key, bad, check in (("bias", 0.15, "beats_index"), ("random_p95", 0.25, "beats_random"),
                            ("profit_factor", 1.1, "profit_factor"), ("mdd", 0.2, "mdd"),
                            ("n_trades", 99, "min_trades"), ("top_removed", 0.0, "top_removed"),
                            ("random_p95", float("nan"), "beats_random")):
        assert [k for k, ok in C.judge({**good, key: bad}).items() if not ok] == [check]


def bars(seed: int, price: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0.0002, 0.015, len(DAYS))))
    open_ = close * (1 + rng.normal(0, 0.004, len(DAYS)))
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.01,
                         "low": np.minimum(open_, close) * 0.99, "close": close,
                         "volume": rng.integers(100_000, 900_000, len(DAYS)).astype(float)},
                        index=DAYS)


def write_flows(symbol: str, seed: int) -> None:
    rng = np.random.default_rng(seed)

    def put(kind, columns):
        path = collect.flow_path(kind, symbol)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({c: rng.uniform(1, 100, len(DAYS)) for c in columns},
                     index=pd.DatetimeIndex(DAYS, name="date")).to_parquet(path)

    groups = ("individual", "foreigner", "institution", "otherCorporation")
    put("investor-trading",
        [f"{g}.{k}" for g in groups for k in ("buyVolume", "netBuyVolume")]
        + [f"institution.breakdown.{k}.netBuyVolume"
           for k in ("trust", "pensionFund", "privateEquityFund")]
        + ["foreignerHolding.holdingRate"])
    put("program-trades", ["nonArbitrage.netBuyVolume"])
    put("short-selling", ["shortSellingVolumeRate"])


@pytest.fixture
def lab(tmp_path, monkeypatch):
    synced = tmp_path / "synced.yaml"
    synced.write_text("commission_rate: {kr: 0.00015, us: 0.001}\nusd_krw: 1400\n"
                      "synced_at: '2026-12-01T00:00:00'\n", encoding="utf-8")
    monkeypatch.setenv("AUTOTRADE_SYNCED", str(synced))
    monkeypatch.setitem(model.LGBM_PARAMS, "n_estimators", 3)
    monkeypatch.setitem(model.LGBM_PARAMS, "min_data_in_leaf", 50)
    monkeypatch.setattr(C, "RANDOM_RUNS", 5)
    meta, filings, statements = [], [], []
    rng = np.random.default_rng(7)
    for i, s in enumerate(SYMBOLS):
        save_daily("kr", s, bars(i, 8_000.0 + 3_000 * i))
        write_flows(s, i)
        meta.append({"symbol": s, "name": f"name-{s}", "security_type": "STOCK",
                     "product": "stock", "is_common_share": True, "delisted": False,
                     "source": "toss", "market_board": "KOSPI"})
        for year in range(2017, 2024):
            v = rng.uniform(1, 2, 9)
            statements.append({"symbol": s, "year": year, "fs": "CFS",
                               "rcept_date": pd.Timestamp(f"{year + 1}-03-20"),
                               "revenue": 100 * v[0], "revenue_prev": 100 * v[1],
                               "op_income": 10 * v[2], "op_income_prev": 10 * v[3],
                               "net_income": 5 * v[4], "assets": 200 * v[5],
                               "liabilities": 80 * v[6], "equity": 100 * v[7]})
        for n, day in enumerate(DAYS[250::90]):
            title = "주식소각결정" if (n + i) % 2 else "횡령ㆍ배임혐의발생"
            filings.append({"filing_id": f"{s}-{n}", "symbol": s, "corp_code": "c",
                            "filed_date": day.date(), "title": title, "kind": "B",
                            "filer": "f", "remark": ""})
    save_daily("kr", "069500", bars(99, 30_000.0))
    meta.append({"symbol": "069500", "name": "index", "security_type": "ETF", "product": "etf",
                 "is_common_share": True, "delisted": False, "source": "toss",
                 "market_board": "KOSPI"})
    save_meta("kr", pd.DataFrame(meta).set_index("symbol"))
    fundamentals.save(pd.DataFrame(statements))
    for s in SYMBOLS:                                        # a buyback far above its size bar
        for n, day in enumerate(DAYS[300::200]):
            filings.append({"filing_id": f"{s}-big{n}", "symbol": s, "corp_code": "c",
                            "filed_date": day.date(), "title": "자기주식취득결정", "kind": "B",
                            "filer": "f", "remark": ""})
    events_store.append_sizes("kr", pd.DataFrame(
        [{"filing_id": f["filing_id"], "measure": "buyback_krw", "value": 1e13}
         for f in filings if "-big" in f["filing_id"]]))
    events_store.append_filings("kr", pd.DataFrame(filings))
    events_store.write_json(events_store.state_path("kr"),
                            {s: {"complete": s != SYMBOLS[-1]} for s in SYMBOLS})


def rows():
    path = C.log_path()
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_inputs_stop_at_the_end_and_skip_uncollected_symbols(lab):
    panel, X, mask = C.inputs(pd.Timestamp("2022-07-07").date())
    assert panel.close.index.max() <= pd.Timestamp("2022-07-07")
    assert panel.events["signal_date"].max() <= pd.Timestamp("2022-07-07")
    assert not mask[SYMBOLS[-1]].any() and mask[SYMBOLS[0]].any()
    for name in ("ret_20", "foreigner_net_5", "roe", "neg_60"):
        assert name in X.columns
    assert panel.close.index.max() <= pd.Timestamp("2024-09-05")
    assert C.inputs(pd.Timestamp("2030-01-01").date())[0].close.index.max() \
        <= pd.Timestamp("2024-09-05")


def test_select_then_validate_once(lab):
    with pytest.raises(pipeline.LabError, match="combined-select"):
        C.validate()
    got = C.select()
    assert [r["params"]["setting"] for r in rows()] == list(C.SETTINGS)
    assert got["setting"] in C.SETTINGS
    assert max(r["period"][1] for r in rows()) == "2022-07-07"
    out = C.validate()
    assert set(out["checks"]) == set(C.CHECKS)
    assert rows()[-1]["stage"] == "validate"
    text = C.report_path().read_text(encoding="utf-8")
    assert "합격" in text and "KODEX200" in text and "10만원" in text
    assert not any(s in text for s in SYMBOLS)
    with pytest.raises(pipeline.LabError, match="once"):
        C.validate()
    with pytest.raises(pipeline.LabError, match="validated"):
        C.select()


def test_a_report_that_cannot_be_built_does_not_spend_the_validation(lab, monkeypatch):
    C.select()

    def broken(*a):
        raise ValueError("cannot format")
    monkeypatch.setattr(C, "_report", broken)
    with pytest.raises(ValueError):
        C.validate()
    assert [r["stage"] for r in rows()] == ["screen"] * 2
    assert not C.report_path().exists()


def test_empty_new_features_stop_before_anything_is_spent(lab):
    fundamentals.save(fundamentals.load().head(1))
    with pytest.raises(pipeline.LabError, match="mostly empty"):
        C.select()
    assert rows() == []


def test_report_states_the_coverage_limits(lab):
    C.select()
    C.validate()
    text = C.report_path().read_text(encoding="utf-8")
    assert "2024-09-05 뒤의 정보" in text and "공시 수집 여부 차이" in text
