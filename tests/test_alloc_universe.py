import pandas as pd
import pytest
import yaml

from autotrade.alloc.config import load_alloc_config
from autotrade.config import ConfigError, _config_root
from autotrade.alloc.universe import assets_on, stock_universe
from tests.fixtures import make_panel

ETFS = ["SPY", "QQQ", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "DBC", "VNQ"]


def test_load_alloc_config_us():
    c = load_alloc_config("us")
    assert c.etfs == ETFS and c.cash == "BIL"
    assert c.n_stocks == 30 and c.adv_days == 60
    assert c.target_vol == 0.10 and c.asset_cap == 0.20 and c.corr_span == 126
    assert c.no_trade_band == 0.01 and c.alphas == (0.90, 0.95)
    assert c.rolling_w == 250 and c.halflife == 60 and c.horizon == 5


def _panel(extra=(), **over):
    syms = [f"S{i}" for i in range(40)] + ["Z"] + list(extra)
    return make_panel(200, syms, seed=1, **over)


def test_stock_universe_point_in_time():
    p = _panel()
    q2 = pd.Timestamp("2016-04-01")
    assert q2 in p.close.index
    p.volume["Z"] = 1.0
    p.volume.loc[p.volume.index >= q2, "Z"] = 1e12
    u = stock_universe(p, p.meta, load_alloc_config("us"))
    assert q2 in u.index
    assert "Z" not in u.loc[q2, "symbols"]
    q3 = pd.Timestamp("2016-07-01")
    assert "Z" in u.loc[q3, "symbols"]
    assert all(len(s) <= 30 for s in u["symbols"])


def test_stock_universe_excludes_etf_and_non_common():
    p = _panel(extra=["ETFX", "PREF"], products={"ETFX": "etf"},
               is_common_share={"PREF": False})
    p.volume[["ETFX", "PREF"]] = 1e12
    u = stock_universe(p, p.meta, load_alloc_config("us"))
    for s in u["symbols"]:
        assert "ETFX" not in s and "PREF" not in s


def test_assets_on_etf_only():
    p = _panel()
    cfg = load_alloc_config("us")
    u = stock_universe(p, p.meta, cfg)
    a = assets_on(pd.Timestamp("2016-08-01"), u, cfg, with_stocks=False)
    assert a == ETFS and "BIL" not in a
    b = assets_on(pd.Timestamp("2016-08-01"), u, cfg, with_stocks=True)
    assert b[:10] == ETFS and len(b) == 40 and "BIL" not in b


def _bad_config(tmp_path, monkeypatch, **over):
    d = yaml.safe_load((_config_root() / "alloc" / "us.yaml").read_text())
    d.update(over)
    root = tmp_path / "cfg"
    (root / "alloc").mkdir(parents=True)
    (root / "alloc" / "us.yaml").write_text(yaml.safe_dump(d))
    monkeypatch.setattr("autotrade.alloc.config._config_root", lambda: root)


@pytest.mark.parametrize("over", [{"n_stocks": "thirty"}, {"target_vol": "x"},
                                  {"alphas": [0.9, 0.95, 0.99]}, {"alphas": [0.9]},
                                  {"alphas": 0.9}])
def test_bad_alloc_config_is_config_error(tmp_path, monkeypatch, over):
    _bad_config(tmp_path, monkeypatch, **over)
    with pytest.raises(ConfigError, match="invalid alloc config"):
        load_alloc_config("us")


def _null_tol_config(tmp_path, monkeypatch):
    """A copy of the repo config dir with `upper_tol: null`, as AUTOTRADE_CONFIG."""
    import shutil
    root = tmp_path / "null-tol-config"
    shutil.copytree(_config_root(), root)
    f = root / "alloc" / "us.yaml"
    d = yaml.safe_load(f.read_text())
    d["upper_tol"] = None
    f.write_text(yaml.safe_dump(d))
    monkeypatch.setenv("AUTOTRADE_CONFIG", str(root))
    return root


def test_real_config_upper_tol_is_chosen():
    assert load_alloc_config("us").upper_tol == 1.25          # chosen on train, fixed


def test_upper_tol_config(tmp_path, monkeypatch):
    import math
    _null_tol_config(tmp_path, monkeypatch)
    assert load_alloc_config("us").upper_tol is None          # null: not chosen yet
    for i, (raw, want) in enumerate(((None, None), (math.inf, math.inf), ("inf", math.inf),
                                     (1.5, 1.5), (2, 2.0))):
        _bad_config(tmp_path / f"ok{i}", monkeypatch, upper_tol=raw)
        assert load_alloc_config("us").upper_tol == want, raw
    # yaml `.inf` (the YAML float infinity) parses to math.inf
    root = tmp_path / "dotinf"
    (root / "alloc").mkdir(parents=True)
    text = (_config_root() / "alloc" / "us.yaml").read_text()
    (root / "alloc" / "us.yaml").write_text(text.replace("upper_tol: null", "upper_tol: .inf"))
    monkeypatch.setattr("autotrade.alloc.config._config_root", lambda: root)
    assert load_alloc_config("us").upper_tol == math.inf
    for i, bad in enumerate((0.9, 1.0, -2.0, "x", "-inf", float("nan"), True, [1.5])):
        _bad_config(tmp_path / f"bad{i}", monkeypatch, upper_tol=bad)
        with pytest.raises(ConfigError, match="invalid alloc config"):
            load_alloc_config("us")
