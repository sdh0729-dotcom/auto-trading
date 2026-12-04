"""Choosing on the train period, judging once on the valid period. Synthetic data, tmp roots."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from autotrade import pipeline
from autotrade.cli import app
from autotrade.data.store import save_daily, save_meta, write_parquet_atomic
from autotrade.flows import collect, data, evaluate, model

DAYS = pd.bdate_range("2018-01-01", "2024-09-20")
SYMBOLS = [f"1{i:05d}" for i in range(12)]
GROUPS = ("individual", "foreigner", "institution", "otherCorporation")


def bars(seed: int, price: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0.0002, 0.015, len(DAYS))))
    open_ = close * (1 + rng.normal(0, 0.004, len(DAYS)))
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.01,
                         "low": np.minimum(open_, close) * 0.99, "close": close,
                         "volume": rng.integers(1_000, 9_000, len(DAYS)).astype(float)},
                        index=DAYS)


def write_flows(symbol: str, seed: int) -> None:
    rng = np.random.default_rng(seed + 1000)
    index = pd.DatetimeIndex(DAYS, name="date")

    def put(kind, columns):
        write_parquet_atomic(pd.DataFrame(columns, index=index),
                             collect.flow_path(kind, symbol))
    investor = {}
    for g in GROUPS:
        investor[f"{g}.buyVolume"] = rng.integers(100, 500, len(DAYS)).astype(float)
        investor[f"{g}.netBuyVolume"] = rng.integers(-50, 50, len(DAYS)).astype(float)
    for k in ("trust", "pensionFund", "privateEquityFund"):
        investor[f"institution.breakdown.{k}.netBuyVolume"] = rng.integers(-9, 9, len(DAYS)) * 1.0
    investor["foreignerHolding.holdingRate"] = rng.random(len(DAYS))
    put("investor-trading", investor)
    put("program-trades", {"nonArbitrage.netBuyVolume": rng.integers(-40, 40, len(DAYS)) * 1.0})
    put("short-selling", {"shortSellingVolumeRate": rng.random(len(DAYS))})


@pytest.fixture
def lab(tmp_path, monkeypatch):
    synced = tmp_path / "synced.yaml"
    synced.write_text("commission_rate: {kr: 0.00015, us: 0.001}\nusd_krw: 1400\n"
                      "synced_at: '2026-12-01T00:00:00'\n", encoding="utf-8")
    monkeypatch.setenv("AUTOTRADE_SYNCED", str(synced))
    monkeypatch.setitem(model.LGBM_PARAMS, "n_estimators", 3)
    meta = []
    for i, s in enumerate(SYMBOLS):
        save_daily("kr", s, bars(i, 8_000.0 + 3_000 * i))
        write_flows(s, i)
        meta.append({"symbol": s, "name": f"name-{s}", "security_type": "STOCK",
                     "product": "stock", "is_common_share": True, "delisted": False,
                     "source": "toss", "market_board": "KOSPI"})
    save_daily("kr", "069500", bars(99, 30_000.0))
    meta.append({"symbol": "069500", "name": "index", "security_type": "ETF", "product": "etf",
                 "is_common_share": True, "delisted": False, "source": "toss",
                 "market_board": "KOSPI"})
    save_meta("kr", pd.DataFrame(meta).set_index("symbol"))


def rows():
    path = evaluate.log_path()
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def test_select_reads_only_train(lab):
    first = evaluate.select()
    assert [(r["stage"], r["pocket"]) for r in rows()] == [("screen", "flows")] * 4
    assert (first["horizon"], first["exit"]) in evaluate.VARIANTS
    assert max(r["period"][1] for r in rows()) <= evaluate.TRAIN[1].isoformat()
    for s in SYMBOLS:                                       # scramble everything after train
        df = bars(SYMBOLS.index(s) + 50, 9_000.0)
        old = bars(SYMBOLS.index(s), 8_000.0 + 3_000 * SYMBOLS.index(s))
        later = old.index > pd.Timestamp(evaluate.TRAIN[1])
        old.loc[later] = df.loc[later].to_numpy()
        save_daily("kr", s, old)
    evaluate.log_path().unlink()
    assert evaluate.select()["sharpe"] == first["sharpe"]


def test_validate_needs_select(lab):
    with pytest.raises(pipeline.LabError, match="flows-select"):
        evaluate.validate()
    assert rows() == []


def test_validate_runs_once_and_report_has_no_symbols(lab):
    evaluate.select()
    got = evaluate.validate()
    assert set(got["checks"]) == set(evaluate.CHECKS)
    assert got["passed"] == all(got["checks"].values())
    assert rows()[-1]["stage"] == "validate"
    assert rows()[-1]["period"] == [d.isoformat() for d in evaluate.VALID]
    text = evaluate.report_path().read_text(encoding="utf-8")
    assert ("합격" if got["passed"] else "불합격") in text
    assert not re.search(r"(?<![\d,.])\d{6}(?![\d,.])", text) and "name-1" not in text
    assert "생존 편향" in text and "KODEX200" in text and "소액" in text
    with pytest.raises(pipeline.LabError, match="once"):
        evaluate.validate()
    with pytest.raises(pipeline.LabError, match="validated"):
        evaluate.select()


GOOD = {"flow_total": 0.5, "price_total": 0.2, "diff_t": 2.5, "flow_annual": 0.2,
        "bias": 0.03, "index_annual": 0.1, "profit_factor": 1.5, "mdd": 0.10,
        "n_trades": 200, "top_removed": 1.0}


def test_pass_needs_all():
    assert all(evaluate.judge(GOOD).values())
    for key, bad, check in (("flow_total", 0.1, "beats_price"), ("diff_t", 1.9, "beats_price"),
                            ("flow_annual", 0.1, "beats_index"),
                            ("profit_factor", 1.1, "profit_factor"), ("mdd", 0.2, "mdd"),
                            ("n_trades", 99, "min_trades"), ("top_removed", -1.0, "top_removed"),
                            ("diff_t", float("nan"), "beats_price")):
        got = evaluate.judge({**GOOD, key: bad})
        assert [k for k, ok in got.items() if not ok] == [check], key


def test_bias_haircut_applied():
    m = {**GOOD, "flow_annual": 0.12, "index_annual": 0.10}
    assert evaluate.judge({**m, "bias": 0.0})["beats_index"]
    assert not evaluate.judge({**m, "bias": 0.03})["beats_index"]
    assert evaluate.bias_haircut(0.20, 0.15) == pytest.approx(0.05)
    assert evaluate.bias_haircut(0.15, 0.20) == 0.0


def test_commands(lab):
    runner = CliRunner()
    early = runner.invoke(app, ["flows-validate"])
    assert early.exit_code == 1 and "flows-select" in early.output
    assert runner.invoke(app, ["flows-select"]).exit_code == 0
    got = runner.invoke(app, ["flows-validate"])
    assert got.exit_code == 0 and "합격" in got.output
