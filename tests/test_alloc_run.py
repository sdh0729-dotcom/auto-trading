"""Train-period run (alloc.run.train_run) and `lab alloc forecast` on a synthetic store."""
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from autotrade import pipeline
from autotrade.alloc import dividends as dv
from autotrade.alloc import run as alloc_run
from autotrade.alloc.calibrate import CALIBRATIONS
from autotrade.alloc.config import load_alloc_config
from autotrade.alloc.models import MODELS
from autotrade.cli import app
from autotrade.data import store
from autotrade.validate import periods as period_store
from autotrade.validate.split import Periods
from tests.fixtures import make_panel

CFG = load_alloc_config("us")
STOCKS = [f"S{i:02d}" for i in range(35)]
SYMBOLS = CFG.etfs + [CFG.cash] + STOCKS
TRAIN = (date(2016, 1, 4), date(2016, 12, 30))
VALID = (date(2017, 1, 2), date(2017, 3, 31))
SEALED = (date(2017, 4, 3), date(2017, 6, 30))
NO_DIVS = "DBC"          # its dividend fetch fails -> missing_dividends


def _write_env(root: Path, mp: pytest.MonkeyPatch) -> Path:
    """Synthetic US store (10 ETFs + BIL + 35 stocks, 2014-12-01 .. 2017-06-30), synced
    costs, a swing-us period record and a dividend fetch that pays nothing. -> research dir"""
    data, research = root / "data", root / "research"
    mp.setenv("AUTOTRADE_DOTENV", str(root / "no-such.env"))
    mp.setenv("AUTOTRADE_DATA", str(data))
    mp.setenv("AUTOTRADE_RESEARCH", str(research))
    mp.setenv("AUTOTRADE_ALLOC_CACHE", str(root / "alloc-cache"))
    synced = root / "synced.yaml"
    synced.write_text(yaml.safe_dump({
        "commission_rate": {"kr": 0.00015, "us": 0.001}, "usd_krw": 1380.0,
        "synced_at": "2026-11-20T00:00:00+00:00",
        "source": {"commission_rate": {"kr": "manual", "us": "manual"}, "usd_krw": "api"}}))
    mp.setenv("AUTOTRADE_SYNCED", str(synced))
    n = len(pd.bdate_range("2014-12-01", "2017-06-30"))
    p = make_panel(n, SYMBOLS, seed=11, start="2014-12-01",
                   products={s: "etf" for s in CFG.etfs + [CFG.cash]})
    for sym in SYMBOLS:
        df = pd.DataFrame({"open": p.open[sym], "high": p.high[sym], "low": p.low[sym],
                           "close": p.close[sym], "volume": p.volume[sym]})
        store.save_daily("us", sym, df)
    store.save_meta("us", p.meta)
    rec = period_store.PeriodRecord("swing", "us", Periods(TRAIN, VALID, SEALED), SEALED[1],
                                    "2026-11-20T00:00:00+00:00")
    period_store.save_record(pipeline.periods_path("swing", "us"), rec)

    def fetch(sym):
        if sym == NO_DIVS:
            raise RuntimeError("no network in tests")
        return pd.Series(dtype=float)
    mp.setattr(dv, "_fetch_dividends", fetch)
    dv.reset_missing()
    return research


def _listing(d: Path) -> dict:
    return {str(p.relative_to(d)): p.stat().st_mtime_ns for p in sorted(d.rglob("*"))}


@pytest.fixture(scope="module")
def train(tmp_path_factory):
    """One train_run on the synthetic store, recording every load_panel end and the
    research directory before / after."""
    root = tmp_path_factory.mktemp("alloc-run")
    with pytest.MonkeyPatch.context() as mp:
        research = _write_env(root, mp)
        ends = []
        real = alloc_run.load_panel

        def spy(market, symbols, start, end):
            ends.append(pd.Timestamp(end))
            return real(market, symbols, start, end)
        mp.setattr(alloc_run, "load_panel", spy)
        before = _listing(research)
        out = alloc_run.train_run("us")
        after = _listing(research)
    return {"out": out, "ends": ends, "before": before, "after": after}


def test_train_run_shapes(train):
    out = train["out"]
    fc, al = out["forecast"], out["alloc"]
    n_settings = len(MODELS) * len(CALIBRATIONS) * len(CFG.alphas)
    assert n_settings == 32
    assert len(fc) == n_settings
    assert fc["setting"].is_unique
    assert set(fc["setting"]) == {f"{m}|{c}|{a}" for m in MODELS for c in CALIBRATIONS
                                  for a in CFG.alphas}
    for col in ("coverage", "coverage_gap", "mean_width", "etf_coverage", "fallback"):
        assert col in fc.columns
    assert (fc["n"] > fc["etf_n"]).all()          # with_stocks pools more rows than ETFs
    reg = fc[fc["method"] == "regime"]
    assert reg["regime_h"].notna().all() and reg["regime_twc_rows"].notna().all()

    assert len(al) == n_settings * 2 + 3 * 2
    assert set(al["variant"]) == {"with_stocks", "etf_only"}
    base = al[al["kind"] == "baseline"]
    assert sorted(base["setting"]) == sorted(["spy", "6040", "equal"] * 2)
    for col in ("exceed_rate", "cvar95", "mdd", "sharpe", "cagr", "turnover", "cash_share",
                "closed_out", "pass_all", "pass_beats_raw"):
        assert col in al.columns
    assert al["pass_all"].map(lambda v: v in (True, False, None)).all()
    assert base["pass_beats_raw"].isna().all()       # baselines: raw=None
    # spy / 6040 do not depend on the variant
    for kind in ("spy", "6040"):
        rows = base[base["setting"] == kind].drop(columns="variant")
        assert rows.iloc[0].equals(rows.iloc[1])
    assert isinstance(out["fallbacks"], int) and out["fallbacks"] > 0   # HAR: < 52 samples
    assert out["missing_dividends"] == [NO_DIVS]
    assert set(out["regime"]) == set(reg["setting"])
    assert all({"regime_h", "regime_twc_rows", "regime_twc_rows_by_h"} <= set(v)
               for v in out["regime"].values())


def test_train_run_never_reads_past_train_end(train):
    assert train["ends"], "load_panel was never called"
    assert all(e <= pd.Timestamp(TRAIN[1]) for e in train["ends"])
    out = train["out"]
    assert out["train"] == TRAIN
    assert out["last_anchor_label_end"] <= pd.Timestamp(TRAIN[1])


def test_train_run_writes_nothing_to_research(train):
    assert train["before"] == train["after"]


def test_train_run_without_period_record_fails(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    pipeline.periods_path("swing", "us").unlink()
    with pytest.raises(pipeline.LabError, match="periods-swing-us"):
        alloc_run.train_run("us")


def test_cli_alloc_forecast(tmp_path, monkeypatch):
    research = _write_env(tmp_path, monkeypatch)
    before = _listing(research)
    r = CliRunner().invoke(app, ["alloc", "forecast", "--market", "us"])
    assert r.exit_code == 0, (r.output, r.exception)
    assert "exceed_rate" in r.output and "coverage" in r.output
    assert "fallbacks" in r.output and "missing dividends" in r.output
    assert "closed_out" in r.output and "regime_h" in r.output
    assert _listing(research) == before


def test_cli_alloc_forecast_missing_periods(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    pipeline.periods_path("swing", "us").unlink()
    r = CliRunner().invoke(app, ["alloc", "forecast", "--market", "us"])
    assert r.exit_code == 1
    assert "error:" in r.output
