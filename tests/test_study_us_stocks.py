"""US stock ranking: point-in-time universe and scores, one selection, one judgement."""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from autotrade import pipeline
from autotrade.data.store import save_daily, save_meta
from autotrade.flows import model
from autotrade.study import us_stocks as U
from autotrade.types import META_COLUMNS, Panel

DAYS = pd.bdate_range("2016-01-04", "2024-10-15")
SYMBOLS = [f"T{i:02d}" for i in range(14)]


def bars(seed: int, price: float, volume: float = 1e6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(DAYS))))
    open_ = close * (1 + rng.normal(0, 0.003, len(DAYS)))
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.01,
                         "low": np.minimum(open_, close) * 0.99, "close": close,
                         "volume": volume * rng.uniform(0.9, 1.1, len(DAYS))}, index=DAYS)


def small_panel(close: pd.DataFrame, volume: pd.DataFrame) -> Panel:
    meta = pd.DataFrame(index=pd.Index(close.columns, name="symbol"), columns=META_COLUMNS)
    return Panel(close, close, close, close, volume, meta)


def test_universe_is_the_top_by_dollar_volume_known_that_day():
    index = pd.bdate_range("2020-01-01", periods=60)
    close = pd.DataFrame(10.0, index=index, columns=["A", "B", "C"])
    volume = pd.DataFrame({"A": 300.0, "B": 200.0, "C": 100.0}, index=index)
    volume.loc[index[40:], "C"] = 10_000.0
    got = U.universe(small_panel(close, volume), top=2)
    assert got.loc[index[39]].tolist() == [True, True, False]
    assert got.loc[index[59]].tolist() == [True, False, True]
    assert not got.loc[index[0]].any()                        # not enough history yet


def test_rule_scores_use_the_stated_windows():
    index = pd.bdate_range("2019-01-01", periods=300)
    up = np.linspace(100, 200, 300)
    close = pd.DataFrame({"UP": up, "FLAT": 100.0}, index=index)
    p = small_panel(close, close * 0 + 1)
    mask = close.notna()
    day = index[-1]
    momentum = U.rule_scores("momentum", p, mask)
    assert momentum[(day, "UP")] == pytest.approx(up[-22] / up[-253] - 1)
    assert U.rule_scores("near_high", p, mask)[(day, "UP")] == pytest.approx(1.0)
    low = U.rule_scores("low_vol", p, mask)
    assert low[(day, "FLAT")] > low[(day, "UP")]
    assert (index[100], "UP") not in momentum.index           # 252 days not there yet


def test_random_scores_repeat_by_seed():
    index = pd.bdate_range("2020-01-01", periods=5)
    mask = pd.DataFrame(True, index=index, columns=["A", "B"])
    a, b, c = U.random_scores(mask, 1), U.random_scores(mask, 1), U.random_scores(mask, 2)
    assert a.equals(b) and not a.equals(c) and len(a) == 10


def test_judge_needs_all():
    good = {"annual": 0.2, "index_annual": 0.1, "random_p95": 0.15, "profit_factor": 1.5,
            "mdd": 0.1, "n_trades": 200, "top_removed": 1.0}
    assert all(U.judge(good).values())
    for key, bad, check in (("index_annual", 0.3, "beats_index"),
                            ("random_p95", 0.2, "beats_random"),
                            ("profit_factor", 1.1, "profit_factor"), ("mdd", 0.2, "mdd"),
                            ("n_trades", 99, "min_trades"), ("top_removed", 0.0, "top_removed"),
                            ("random_p95", float("nan"), "beats_random")):
        assert [k for k, ok in U.judge({**good, key: bad}).items() if not ok] == [check]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    synced = tmp_path / "synced.yaml"
    synced.write_text("commission_rate: {kr: 0.00015, us: 0.001}\nusd_krw: 1400\n"
                      "synced_at: '2026-12-01T00:00:00'\n", encoding="utf-8")
    monkeypatch.setenv("AUTOTRADE_SYNCED", str(synced))
    monkeypatch.setitem(model.LGBM_PARAMS, "n_estimators", 3)
    monkeypatch.setitem(model.LGBM_PARAMS, "min_data_in_leaf", 50)
    monkeypatch.setattr(U, "TOP", 12)
    monkeypatch.setattr(U, "RANDOM_RUNS", 5)
    meta = []
    for i, s in enumerate(SYMBOLS + ["SPY"]):
        etf = s == "SPY"
        save_daily("us", s, bars(i, 50.0 + 5 * i))
        meta.append({"symbol": s, "name": f"name-{s}", "security_type": "ETF" if etf else "STOCK",
                     "product": "etf" if etf else "stock", "is_common_share": True,
                     "delisted": False, "source": "toss", "market_board": "NYSE"})
    save_meta("us", pd.DataFrame(meta).set_index("symbol"))


def rows():
    path = U.log_path()
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_select_then_validate_once(lab):
    with pytest.raises(pipeline.LabError, match="us-select"):
        U.validate()
    got = U.select()
    assert [r["params"]["setting"] for r in rows()] == list(U.SETTINGS)
    assert got["setting"] in U.SETTINGS
    assert max(r["period"][1] for r in rows()) == "2022-07-13"
    out = U.validate()
    assert set(out["checks"]) == set(U.CHECKS)
    assert out["random_p95"] >= out["random_median"]
    assert rows()[-1]["stage"] == "validate"
    text = U.report_path().read_text(encoding="utf-8")
    assert "합격" in text and "SPY" in text and "상장폐지" in text
    assert not any(s in text for s in SYMBOLS)
    with pytest.raises(pipeline.LabError, match="once"):
        U.validate()
    with pytest.raises(pipeline.LabError, match="validated"):
        U.select()


def test_nothing_after_the_period_end_is_read(lab):
    assert U.load_panel(date(2022, 7, 13)).close.index.max() <= pd.Timestamp("2022-07-13")
    assert U.load_panel(date(2030, 1, 1)).close.index.max() <= pd.Timestamp("2024-09-16")
    assert "SPY" not in U.load_panel(date(2022, 7, 13)).symbols
    assert U.index_returns(DAYS[-40:-25]).index.max() <= DAYS[-25]
    first = U.select()
    for i, s in enumerate(SYMBOLS):
        old, new = bars(i, 50.0 + 5 * i), bars(i + 50, 80.0)
        later = old.index > pd.Timestamp("2022-07-13")
        old.loc[later] = new.loc[later].to_numpy()
        save_daily("us", s, old)
    U.log_path().unlink()
    assert U.select()["sharpe"] == first["sharpe"]


def test_a_report_that_cannot_be_built_does_not_spend_the_validation(lab, monkeypatch):
    U.select()

    def broken(*a):
        raise ValueError("cannot format")
    monkeypatch.setattr(U, "_report", broken)
    with pytest.raises(ValueError):
        U.validate()
    assert [r["stage"] for r in rows()] == ["screen"] * 4
    assert not U.report_path().exists()
