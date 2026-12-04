"""The allocation study for Korean ETFs: configurable benchmark, bond and dividends."""
from __future__ import annotations

import pandas as pd

from autotrade.alloc.backtest import baseline_weights
from autotrade.alloc.config import load_alloc_config
from autotrade.types import META_COLUMNS, Panel

KR_ETFS = ["069500", "229200", "133690", "251350", "192090", "148070", "132030", "182480",
           "261220", "261240"]


def test_us_config_keeps_its_meaning():
    us = load_alloc_config("us")
    assert (us.benchmark, us.bond, us.dividends) == ("SPY", "IEF", True)


def test_kr_config_changes_only_the_assets():
    us, kr = load_alloc_config("us"), load_alloc_config("kr")
    assert kr.etfs == KR_ETFS and kr.cash == "153130"
    assert (kr.benchmark, kr.bond, kr.dividends) == ("069500", "148070", False)
    for name in ("n_stocks", "adv_days", "target_vol", "asset_cap", "corr_span",
                 "no_trade_band", "alphas", "rolling_w", "halflife", "horizon", "upper_tol"):
        assert getattr(kr, name) == getattr(us, name), name


def test_baselines_use_the_configured_symbols():
    cfg = load_alloc_config("kr")
    dates = pd.bdate_range("2023-01-02", periods=3)
    close = pd.DataFrame(1.0, index=dates, columns=cfg.etfs + [cfg.cash])
    panel = Panel(close, close, close, close, close,
                  pd.DataFrame(index=close.columns, columns=META_COLUMNS))
    spy = baseline_weights("spy", dates, panel, cfg)
    assert list(spy.values())[0].to_dict() == {"069500": 1.0, "153130": 0.0}
    mix = baseline_weights("6040", dates, panel, cfg)
    assert list(mix.values())[0].to_dict() == {"069500": 0.6, "148070": 0.4, "153130": 0.0}


def test_without_dividends_nothing_is_fetched_and_the_benchmark_is_the_configured_one(
        tmp_path, monkeypatch):
    import yaml

    from autotrade.alloc import dividends as dv
    from autotrade.alloc import run as alloc_run
    from autotrade.config import _config_root
    from tests.test_alloc_run import TRAIN, _write_env

    _write_env(tmp_path, monkeypatch)
    path = _config_root() / "alloc" / "us.yaml"                  # the test's private copy
    d = yaml.safe_load(path.read_text())
    d.update(dividends=False, benchmark="QQQ")
    path.write_text(yaml.safe_dump(d))

    def fetch(sym):
        raise AssertionError("dividends were asked for")
    monkeypatch.setattr(dv, "_fetch_dividends", fetch)
    seen = []
    real = alloc_run.features
    monkeypatch.setattr(alloc_run, "features",
                        lambda *a, **k: seen.append(k["market_symbol"]) or real(*a, **k))
    out = alloc_run.train_run("us")
    assert seen == ["QQQ"] and out["missing_dividends"] == []
    assert out["alloc"]["setting"].isin(["spy"]).any()
