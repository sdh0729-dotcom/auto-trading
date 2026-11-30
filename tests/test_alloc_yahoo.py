"""The Yahoo reproduction path (alloc.yahoo, train_run(source="yahoo")) with yfinance faked."""
import shutil
import sys
import types
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from autotrade import pipeline
from autotrade.alloc import dividends as dv
from autotrade.alloc import run as alloc_run
from autotrade.alloc import yahoo
from autotrade.alloc.config import load_alloc_config
from autotrade.cli import app
from autotrade.config import _config_root
from autotrade.types import META_COLUMNS
from tests.fixtures import make_panel

CFG = load_alloc_config("us")
ETFS_CASH = CFG.etfs + [CFG.cash]
TRAIN = (date(2016, 1, 4), date(2016, 12, 30))
BROKEN = "AMD"       # price fetch raises
EMPTY = "PEP"        # price fetch returns nothing


def _raw(panel, sym, start, end, tz="America/New_York") -> pd.DataFrame:
    """What yfinance's Ticker.history(auto_adjust=False) returns: tz-aware index, `Close`
    (split-adjusted) beside a dividend-adjusted `Adj Close`; `end` inclusive here."""
    df = pd.DataFrame({"Open": panel.open[sym], "High": panel.high[sym], "Low": panel.low[sym],
                       "Close": panel.close[sym], "Adj Close": panel.close[sym] * 0.5,
                       "Volume": panel.volume[sym]})
    df = df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    df.index = df.index.tz_localize(tz)
    return df


def _fake_prices(mp, symbols, calls=None, broken=(), empty=()):
    n = len(pd.bdate_range("2014-12-01", "2017-06-30"))
    panel = make_panel(n, list(symbols), seed=5, start="2014-12-01")

    def fetch(sym, start, end):
        if calls is not None:
            calls.append((sym, start, end))
        if sym in broken:
            raise RuntimeError("no network in tests")
        if sym in empty or sym not in panel.close.columns:
            return pd.DataFrame()
        return _raw(panel, sym, start, end)
    mp.setattr(yahoo, "_fetch_ohlcv", fetch)
    return panel


def _cut(mp, src, calls=None, first=None, last=None):
    """From now on every response is cut to [first, last]: truncated but not empty."""
    def fetch(sym, start, end):
        if calls is not None:
            calls.append((sym, start, end))
        lo = max(start, first.get(sym, start)) if first else start
        hi = min(end, last.get(sym, end)) if last else end
        return _raw(src, sym, lo, hi)
    mp.setattr(yahoo, "_fetch_ohlcv", fetch)


def _stamp(cache, sym):
    attrs = pd.read_parquet(cache / "yahoo" / "prices" / f"{sym}.parquet").attrs
    return attrs["start"], attrs["end"]


def _no_network(mp):
    def boom(*a, **k):
        raise AssertionError("a cached symbol was fetched again")
    mp.setattr(yahoo, "_fetch_ohlcv", boom)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    d = tmp_path / "cache"
    monkeypatch.setenv("AUTOTRADE_ALLOC_CACHE", str(d))
    return d


# ---------------------------------------------------------------- config / meta
def test_yahoo_config_defaults():
    y = yahoo.load_yahoo_config("us")
    assert len(y.stocks) == 30 == len(set(y.stocks))
    assert not set(y.stocks) & set(ETFS_CASH)
    assert y.train == (date(2016, 1, 4), date(2022, 7, 13))     # spec 6.7
    assert y.commission_rate == 0.001


def test_yahoo_meta_products():
    stock = yahoo.load_yahoo_config("us").stocks[0]
    m = yahoo.yahoo_meta(["SPY", "BIL", stock])
    assert list(m.index) == ["SPY", "BIL", stock]
    assert set(META_COLUMNS) <= set(m.columns)
    assert list(m["product"]) == ["etf", "etf", "stock"]
    assert bool(m.loc[stock, "is_common_share"]) and not bool(m.loc["SPY", "is_common_share"])
    assert (m["source"] == "yahoo").all()


def test_yahoo_meta_unknown_symbol():
    with pytest.raises(pipeline.LabError, match="ZZZZ"):
        yahoo.yahoo_meta(["SPY", "ZZZZ"])


# ---------------------------------------------------------------- panel / cache
def test_panel_shape_and_columns(cache, monkeypatch):
    src = _fake_prices(monkeypatch, ["SPY", "BIL", "AAPL"])
    p = yahoo.yahoo_panel(["SPY", "BIL", "AAPL"], date(2016, 1, 4), date(2016, 3, 31))
    idx = pd.bdate_range("2016-01-04", "2016-03-31")
    for f in (p.open, p.high, p.low, p.close, p.volume):
        assert list(f.columns) == ["SPY", "BIL", "AAPL"]
        assert f.index.equals(pd.DatetimeIndex(idx, name="date"))
        assert f.index.tz is None
        assert (f.dtypes == float).all()
    assert p.close["SPY"].iloc[0] == src.close.loc["2016-01-04", "SPY"]     # not Adj Close
    assert p.calendar.equals(p.close.index)
    assert list(p.meta.index) == ["SPY", "BIL", "AAPL"]
    assert list(p.meta["product"]) == ["etf", "etf", "stock"]


def test_panel_cache_reuse_without_network(cache, monkeypatch):
    calls = []
    _fake_prices(monkeypatch, ["SPY", "AAPL"], calls)
    a = yahoo.yahoo_panel(["SPY", "AAPL"], date(2016, 1, 4), date(2016, 6, 30))
    assert [c[0] for c in calls] == ["SPY", "AAPL"]
    assert (cache / "yahoo" / "prices" / "SPY.parquet").exists()
    assert not list(cache.glob("*.parquet"))                 # the Toss path's dividend cache
    _no_network(monkeypatch)
    b = yahoo.yahoo_panel(["SPY", "AAPL"], date(2016, 1, 4), date(2016, 6, 30))
    pd.testing.assert_frame_equal(a.close, b.close)
    c = yahoo.yahoo_panel(["SPY"], date(2016, 2, 1), date(2016, 3, 31))     # inside
    assert c.close.index.min() >= pd.Timestamp("2016-02-01")
    assert c.close.index.max() <= pd.Timestamp("2016-03-31")


def test_panel_wider_range_refetches_the_union(cache, monkeypatch):
    calls = []
    _fake_prices(monkeypatch, ["SPY"], calls)
    yahoo.yahoo_panel(["SPY"], date(2016, 1, 4), date(2016, 6, 30))
    p = yahoo.yahoo_panel(["SPY"], date(2016, 3, 1), date(2016, 9, 30))
    assert calls[-1] == ("SPY", date(2016, 1, 4), date(2016, 9, 30))
    assert p.close.index.max() == pd.Timestamp("2016-09-30")
    _no_network(monkeypatch)
    yahoo.yahoo_panel(["SPY"], date(2016, 1, 4), date(2016, 9, 30))


def test_panel_skips_failed_and_empty_symbols(cache, monkeypatch):
    _fake_prices(monkeypatch, ["SPY", "AAPL", BROKEN, EMPTY], broken=[BROKEN], empty=[EMPTY])
    p = yahoo.yahoo_panel(["SPY", BROKEN, "AAPL", EMPTY], date(2016, 1, 4), date(2016, 3, 31))
    assert list(p.close.columns) == ["SPY", "AAPL"]
    assert list(p.meta.index) == ["SPY", "AAPL"]
    assert not (cache / "yahoo" / "prices" / f"{BROKEN}.parquet").exists()
    assert not (cache / "yahoo" / "prices" / f"{EMPTY}.parquet").exists()


def test_panel_drops_stray_dates(cache, monkeypatch):
    """A bar only a minority of symbols has (a stray holiday row) is not a trading day."""
    src = _fake_prices(monkeypatch, ["SPY", "QQQ", "AAPL"])

    def fetch(sym, start, end):
        df = _raw(src, sym, start, end)
        if sym == "AAPL":
            extra = df.iloc[[-1]].copy()
            extra.index = pd.DatetimeIndex(["2016-01-09"]).tz_localize(df.index.tz)
            df = pd.concat([df, extra]).sort_index()
        return df
    monkeypatch.setattr(yahoo, "_fetch_ohlcv", fetch)
    p = yahoo.yahoo_panel(["SPY", "QQQ", "AAPL"], date(2016, 1, 4), date(2016, 1, 29))
    assert pd.Timestamp("2016-01-09") not in p.close.index


# ---------------------------------------------------------------- truncated responses
def test_truncated_new_fetch_is_not_stamped_as_covering(cache, monkeypatch, caplog):
    src = _fake_prices(monkeypatch, ["SPY", "AAPL"])
    _cut(monkeypatch, src, last={"SPY": date(2016, 3, 31)})
    s, e = date(2016, 1, 4), date(2016, 6, 30)
    p = yahoo.yahoo_panel(["SPY", "AAPL"], s, e)
    assert p.close["SPY"].last_valid_index() == pd.Timestamp("2016-03-31")
    assert _stamp(cache, "SPY") == ("2016-01-04", "2016-03-31")
    assert _stamp(cache, "AAPL") == ("2016-01-04", "2016-06-30")
    assert "SPY" in caplog.text and "2016-03-31" in caplog.text
    assert yahoo.incomplete_symbols(p, s, e) == {"SPY": "ends 2016-03-31"}
    calls = []
    _cut(monkeypatch, src, calls)                       # the next run gets the full answer
    p = yahoo.yahoo_panel(["SPY", "AAPL"], s, e)
    assert [c[0] for c in calls] == ["SPY"]
    assert p.close["SPY"].last_valid_index() == pd.Timestamp("2016-06-30")
    assert _stamp(cache, "SPY") == ("2016-01-04", "2016-06-30")
    assert yahoo.incomplete_symbols(p, s, e) == {}


def test_a_few_missing_days_at_the_end_are_covered(cache, monkeypatch):
    """A holiday-sized gap before the requested end is not a truncation."""
    _fake_prices(monkeypatch, ["SPY"])
    s, e = date(2016, 1, 4), date(2016, 7, 4)            # the fake's last bar here: 07-04
    src = _fake_prices(monkeypatch, ["SPY"])
    _cut(monkeypatch, src, last={"SPY": date(2016, 6, 30)})
    p = yahoo.yahoo_panel(["SPY"], s, e)
    assert _stamp(cache, "SPY") == ("2016-01-04", "2016-07-04")
    assert yahoo.incomplete_symbols(p, s, e) == {}


@pytest.mark.parametrize("cut", [
    {"last": {"SPY": date(2016, 3, 31)}},       # shorter at the end than the cache
    {"first": {"SPY": date(2016, 3, 1)}}])      # loses the cache's early dates
def test_widening_refetch_never_loses_cached_dates(cache, monkeypatch, caplog, cut):
    src = _fake_prices(monkeypatch, ["SPY"])
    s = date(2016, 1, 4)
    yahoo.yahoo_panel(["SPY"], s, date(2016, 6, 30))
    path = cache / "yahoo" / "prices" / "SPY.parquet"
    good = path.read_bytes()
    _cut(monkeypatch, src, **cut)
    p = yahoo.yahoo_panel(["SPY"], s, date(2016, 9, 30))
    assert path.read_bytes() == good
    assert p.close.index.min() == pd.Timestamp(s)       # this run: the cached bars
    assert p.close.index.max() == pd.Timestamp("2016-06-30")
    assert "SPY" in caplog.text and "kept" in caplog.text
    assert yahoo.incomplete_symbols(p, s, date(2016, 9, 30)) == {"SPY": "ends 2016-06-30"}


def test_widening_refetch_truncated_but_longer_extends_without_full_stamp(cache, monkeypatch):
    src = _fake_prices(monkeypatch, ["SPY"])
    s = date(2016, 1, 4)
    yahoo.yahoo_panel(["SPY"], s, date(2016, 6, 30))
    _cut(monkeypatch, src, last={"SPY": date(2016, 7, 29)})
    p = yahoo.yahoo_panel(["SPY"], s, date(2016, 9, 30))
    assert p.close.index.max() == pd.Timestamp("2016-07-29")
    assert _stamp(cache, "SPY") == ("2016-01-04", "2016-07-29")


def test_late_first_bar_is_reported_for_etfs_only(cache, monkeypatch):
    src = _fake_prices(monkeypatch, ["SPY", "BIL", "AAPL"])
    late = date(2016, 3, 1)
    _cut(monkeypatch, src, first={"SPY": late, "BIL": late, "AAPL": late})
    s, e = date(2016, 1, 4), date(2016, 6, 30)
    want = {"SPY": "starts 2016-03-01", "BIL": "starts 2016-03-01"}
    p = yahoo.yahoo_panel(["SPY", "BIL", "AAPL"], s, e)
    assert yahoo.incomplete_symbols(p, s, e) == want
    _no_network(monkeypatch)                            # still reported from the cache
    assert yahoo.incomplete_symbols(yahoo.yahoo_panel(["SPY", "BIL", "AAPL"], s, e),
                                    s, e) == want


def test_fetch_calls_yfinance_unadjusted(monkeypatch):
    seen = {}

    class Ticker:
        def __init__(self, sym):
            seen["sym"] = sym

        def history(self, **k):
            seen.update(k)
            return pd.DataFrame()
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=Ticker))
    yahoo._fetch_ohlcv("BRK.B", date(2016, 1, 4), date(2016, 1, 29))
    assert seen["sym"] == "BRK-B"
    assert seen["auto_adjust"] is False
    assert seen["start"] == "2016-01-04" and seen["end"] == "2016-01-30"   # end exclusive


# ---------------------------------------------------------------- train_run / CLI
def _yahoo_env(root: Path, mp: pytest.MonkeyPatch, broken=(), empty=(),
               short=None) -> dict:
    """A machine without Toss keys: no data/, no research/, no synced.yaml; a short
    yahoo_train; yfinance prices and dividends faked."""
    cfg_root = root / "config"
    shutil.copytree(_config_root(), cfg_root, ignore=shutil.ignore_patterns("synced.yaml"))
    f = cfg_root / "alloc" / "us.yaml"
    d = yaml.safe_load(f.read_text())
    d["yahoo_train"] = list(TRAIN)
    f.write_text(yaml.safe_dump(d))
    paths = {"data": root / "data", "research": root / "research",
             "synced": cfg_root / "synced.yaml", "cache": root / "cache"}
    mp.setenv("AUTOTRADE_DOTENV", str(root / "no-such.env"))
    mp.setenv("AUTOTRADE_CONFIG", str(cfg_root))
    mp.setenv("AUTOTRADE_DATA", str(paths["data"]))
    mp.setenv("AUTOTRADE_RESEARCH", str(paths["research"]))
    mp.delenv("AUTOTRADE_SYNCED", raising=False)
    mp.setenv("AUTOTRADE_ALLOC_CACHE", str(paths["cache"]))
    symbols = ETFS_CASH + yahoo.load_yahoo_config("us").stocks
    src = _fake_prices(mp, symbols, broken=broken, empty=empty)
    if short:                     # truncated responses for these symbols
        full = yahoo._fetch_ohlcv

        def fetch(sym, start, end):
            if sym in short:
                return _raw(src, sym, start, min(end, short[sym]))
            return full(sym, start, end)
        mp.setattr(yahoo, "_fetch_ohlcv", fetch)
    mp.setattr(dv, "_fetch_dividends",
               lambda sym: pd.Series([0.1], index=pd.to_datetime(["2016-03-18"])))
    dv.reset_missing()
    return paths


@pytest.fixture(scope="module")
def yahoo_run(tmp_path_factory):
    """One `lab alloc forecast --source yahoo` with one broken and one empty stock."""
    root = tmp_path_factory.mktemp("alloc-yahoo")
    with pytest.MonkeyPatch.context() as mp:
        paths = _yahoo_env(root, mp, broken=[BROKEN], empty=[EMPTY],
                           short={"TLT": date(2016, 10, 31)})
        # a Toss-path dividend cache that must survive untouched
        paths["cache"].mkdir(parents=True)
        toss_cache = paths["cache"] / "SPY.parquet"
        toss_cache.write_bytes(b"toss cache sentinel")
        got = []
        real = alloc_run.train_run

        def keep(*a, **k):
            got.append(real(*a, **k))
            return got[-1]
        mp.setattr(alloc_run, "train_run", keep)
        res = CliRunner().invoke(app, ["alloc", "forecast", "--market", "us",
                                       "--source", "yahoo"])
    assert res.exit_code == 0, (res.output, res.exception)
    return {"out": got[0], "output": res.output, "paths": paths, "toss_cache": toss_cache}


def test_yahoo_train_run_results(yahoo_run):
    out = yahoo_run["out"]
    assert out["source"] == "yahoo"
    assert out["train"] == TRAIN
    assert len(out["forecast"]) == 48
    assert len(out["alloc"]) == 48 * 2 + 3 * 2
    assert out["skipped_symbols"] == [BROKEN, EMPTY]
    assert out["n_symbols"] == len(CFG.etfs) + 28
    assert out["upper_tol_source"] == "config"
    assert out["last_anchor_label_end"] <= pd.Timestamp(TRAIN[1])


def test_yahoo_train_run_writes_only_its_own_cache(yahoo_run):
    paths = yahoo_run["paths"]
    for k in ("data", "research", "synced"):
        assert not paths[k].exists(), k
    assert sorted(p.name for p in paths["cache"].iterdir()) == ["SPY.parquet", "yahoo"]
    assert yahoo_run["toss_cache"].read_bytes() == b"toss cache sentinel"
    assert (paths["cache"] / "yahoo" / "dividends" / "SPY.parquet").exists()


def test_yahoo_cli_says_what_it_is(yahoo_run):
    text = yahoo_run["output"]
    assert "source: yahoo" in text and "survivorship" in text
    assert "not used for decisions" in text
    assert "commission 0.001" in text
    assert f"skipped symbols (2): {BROKEN}, {EMPTY}" in text
    assert "incomplete symbols (1): TLT (ends 2016-10-31)" in text
    assert yahoo_run["out"]["incomplete_symbols"] == {"TLT": "ends 2016-10-31"}


def test_yahoo_missing_etf_fails_with_yahoo_message(tmp_path, monkeypatch):
    paths = _yahoo_env(tmp_path, monkeypatch, broken=["TLT"], empty=["BIL"])
    with pytest.raises(pipeline.LabError, match="Yahoo.*TLT, BIL") as e:
        alloc_run.train_run("us", source="yahoo")
    assert "lab collect" not in str(e.value)
    assert not paths["data"].exists() and not paths["research"].exists()


def test_yahoo_without_yfinance(tmp_path, monkeypatch):
    real = yahoo._fetch_ohlcv
    _yahoo_env(tmp_path, monkeypatch)
    monkeypatch.setattr(yahoo, "_fetch_ohlcv", real)
    monkeypatch.setitem(sys.modules, "yfinance", None)
    with pytest.raises(pipeline.LabError, match="uv sync --extra alloc"):
        alloc_run.train_run("us", source="yahoo")


def test_yahoo_is_us_only_and_source_is_checked():
    with pytest.raises(pipeline.LabError, match="us only"):
        alloc_run.train_run("kr", source="yahoo")
    with pytest.raises(pipeline.LabError, match="unknown source"):
        alloc_run.train_run("us", source="google")
    r = CliRunner().invoke(app, ["alloc", "forecast", "--market", "us", "--source", "google"])
    assert r.exit_code == 1 and "unknown source" in r.output


def test_yahoo_config_errors(tmp_path, monkeypatch):
    cfg_root = tmp_path / "config"
    shutil.copytree(_config_root(), cfg_root)
    f = cfg_root / "alloc" / "us.yaml"
    d = yaml.safe_load(f.read_text())
    del d["yahoo_stocks"]
    f.write_text(yaml.safe_dump(d))
    monkeypatch.setenv("AUTOTRADE_CONFIG", str(cfg_root))
    with pytest.raises(yahoo.ConfigError, match="yahoo"):
        yahoo.load_yahoo_config("us")
    assert replace(load_alloc_config("us")) == CFG       # the alloc config does not need it


# ---------------------------------------------------------------- README
def test_readme_reproduction_section():
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    assert "## 자산배분 연구 재현 (Yahoo 데이터)" in text
    section = text.split("## 자산배분 연구 재현 (Yahoo 데이터)")[1]
    for needle in ("brew install libomp", "uv sync --extra alloc",
                   "lab alloc forecast --market us --source yahoo", "생존편향", "토스"):
        assert needle in section, needle
