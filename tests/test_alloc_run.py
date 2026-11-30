"""Train-period run (alloc.run.train_run) and `lab alloc forecast` on a synthetic store."""
import math
import shutil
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
from autotrade.config import _config_root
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
NO_DIVS = "S00"          # a stock whose dividend fetch fails -> missing_dividends


def _write_env(root: Path, mp: pytest.MonkeyPatch, failing: tuple[str, ...] = ()) -> Path:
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
    # the real config may carry a chosen upper_tol; these tests need the "unset" (null) case
    cfg_root = root / "config"
    shutil.copytree(_config_root(), cfg_root)
    f = cfg_root / "alloc" / "us.yaml"
    d = yaml.safe_load(f.read_text())
    d["upper_tol"] = None
    f.write_text(yaml.safe_dump(d))
    mp.setenv("AUTOTRADE_CONFIG", str(cfg_root))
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
        if sym in (NO_DIVS, *(failing or ())):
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
        ends, fm_calls, bt_keys, loaded, tw_calls, wf_calls = [], [], [], [], [], []
        real, real_fm, real_bt, real_tw = (alloc_run.load_panel, alloc_run.forecast_metrics,
                                           alloc_run.run_backtest, alloc_run.target_weights)
        real_wf = alloc_run.walk_forward

        def spy_wf(r, feats, y, le, anchors, **k):
            out = real_wf(r, feats, y, le, anchors, **k)
            wf_calls.append({"symbols": list(r.columns), "anchors": anchors,
                             "pool_since": k.get("pool_since"), "out": out})
            return out

        def spy_tw(point, upper, corr, cfg, upper_tol):
            tw_calls.append((point, upper, upper_tol))
            return real_tw(point, upper, corr, cfg, upper_tol)

        def spy(market, symbols, start, end):
            ends.append(pd.Timestamp(end))
            loaded.append(symbols)
            return real(market, symbols, start, end)

        def spy_fm(cal, alpha, hv):
            fm_calls.append((cal, alpha))
            return real_fm(cal, alpha, hv)

        def spy_bt(weights, *a, **k):
            bt_keys.append(sorted(weights))
            return real_bt(weights, *a, **k)
        mp.setattr(alloc_run, "load_panel", spy)
        mp.setattr(alloc_run, "forecast_metrics", spy_fm)
        mp.setattr(alloc_run, "run_backtest", spy_bt)
        mp.setattr(alloc_run, "target_weights", spy_tw)
        mp.setattr(alloc_run, "walk_forward", spy_wf)
        before = _listing(research)
        out = alloc_run.train_run("us")
        after = _listing(research)
    return {"out": out, "ends": ends, "before": before, "after": after,
            "fm_calls": fm_calls, "bt_keys": bt_keys, "loaded": loaded,
            "tw_calls": tw_calls, "wf_calls": wf_calls}


def test_train_run_shapes(train):
    out = train["out"]
    fc, al = out["forecast"], out["alloc"]
    n_settings = len(MODELS) * len(CALIBRATIONS) * len(CFG.alphas)
    assert n_settings == 48                     # 6 models x 4 methods x 2 alphas
    assert len(fc) == n_settings
    assert fc["setting"].is_unique
    assert set(fc["setting"]) == {f"{m}|{c}|{a:.2f}" for m in MODELS for c in CALIBRATIONS
                                  for a in CFG.alphas}
    assert "hv|none|0.90" in set(fc["setting"])
    for col in ("coverage", "coverage_gap", "mean_width", "etf_coverage", "fallback"):
        assert col in fc.columns
    assert (fc["n"] > fc["etf_n"]).all()          # with_stocks pools more rows than ETFs
    reg = fc[fc["method"] == "regime"]
    for col in ("regime_h", "regime_twc_rows", "etf_regime_h", "etf_regime_twc_rows"):
        assert reg[col].notna().all(), col

    assert len(al) == n_settings * 2 + 3 * 2
    assert set(al["variant"]) == {"with_stocks", "etf_only"}
    base = al[al["kind"] == "baseline"]
    assert sorted(base["setting"]) == sorted(["spy", "6040", "equal"] * 2)
    for col in ("exceed_rate", "cvar95", "mdd", "sharpe", "cagr", "turnover", "cash_share",
                "closed_out", "pass_all", "pass_beats_raw"):
        assert col in al.columns
    assert al["pass_all"].map(lambda v: v in (True, False, None)).all()
    assert base["pass_beats_raw"].isna().all()       # baselines: raw=None
    assert base["pass_exceed"].isna().all()          # baselines have no alpha
    # spec 6.11: uncalibrated `none` rows and baselines are comparison rows, not candidates
    comp = al[(al["kind"] == "baseline") | (al["method"] == "none")]
    assert not comp["candidate"].any() and comp["pass_all"].isna().all()
    assert al.loc[al["kind"] == "forecast", "method"].ne("none").eq(
        al.loc[al["kind"] == "forecast", "candidate"]).all()
    # spy / 6040 do not depend on the variant
    for kind in ("spy", "6040"):
        rows = base[base["setting"] == kind].drop(columns="variant")
        assert rows.iloc[0].equals(rows.iloc[1])
    assert isinstance(out["fallbacks"], int) and out["fallbacks"] > 0   # HAR: < 52 samples
    assert out["missing_dividends"] == [NO_DIVS]
    assert NO_DIVS not in out["no_dividend_history"] and "SPY" in out["no_dividend_history"]
    dup = base[base["setting"].isin(["spy", "6040"]) & (base["variant"] == "etf_only")]
    assert out["closed_out_total"] == int(al["closed_out"].sum() - dup["closed_out"].sum())
    assert set(out["regime"]) == set(reg["setting"])
    for v in out["regime"].values():
        assert {"regime_h", "regime_twc_rows", "regime_twc_rows_by_h"} <= set(v)
        assert set(v["regime_h"]) == {"with_stocks", "etf_only"}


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
    got = []
    real = alloc_run.train_run

    def keep(*a, **k):
        got.append(real(*a, **k))
        return got[-1]
    monkeypatch.setattr(alloc_run, "train_run", keep)
    r = CliRunner().invoke(app, ["alloc", "forecast", "--market", "us", "--upper-tol", "1.01"])
    assert r.exit_code == 0, (r.output, r.exception)
    assert "upper_tol: 1.01 (--upper-tol)" in r.output and "check_bind_share" in r.output
    out = got[0]
    assert out["upper_tol"] == 1.01 and out["upper_tol_source"] == "arg"
    fc = out["alloc"][out["alloc"]["kind"] == "forecast"]["check_bind_share"]
    assert fc.between(0, 1).all() and (fc > 0).any()      # U = 1.01 binds on some anchors
    assert "exceed_rate" in r.output and "coverage" in r.output
    assert "fallbacks" in r.output and "missing dividends" in r.output
    assert "no dividend history" in r.output and "in-sample" in r.output
    assert "closed_out" in r.output and "regime_h" in r.output
    assert _listing(research) == before


def test_cli_alloc_forecast_missing_periods(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    pipeline.periods_path("swing", "us").unlink()
    r = CliRunner().invoke(app, ["alloc", "forecast", "--market", "us"])
    assert r.exit_code == 1
    assert "error:" in r.output


def test_warmup_anchors_are_history_only(train):
    """Warm-up anchors (before the train start) feed fits and score history only: no
    forecast-metric row and no backtest weight is dated before the train start, and the
    calibrated upper already differs from the raw q-hat at the first train anchor."""
    out, t0 = train["out"], pd.Timestamp(TRAIN[0])
    assert out["n_warmup_anchors"] >= 40
    assert train["fm_calls"] and train["bt_keys"]
    assert all(cal.empty or cal["anchor"].min() >= t0 for cal, _ in train["fm_calls"])
    assert all(min(keys) >= t0 for keys in train["bt_keys"] if keys)
    first = min(cal["anchor"].min() for cal, _ in train["fm_calls"] if not cal.empty)
    calibrated = 0
    for cal, alpha in train["fm_calls"]:
        if cal.attrs.get("method") in (None, "none"):
            continue
        rows = cal[cal["anchor"] == first]
        q = rows["q90" if alpha == 0.90 else "q95"]
        assert (rows["n_scores"] >= 20).all()       # warm-up scores already realized
        assert (rows["upper"] != q).any()
        calibrated += 1
    assert calibrated >= 36                          # 6 models x 3 methods x 2 alphas


def test_beats_raw_pairs_with_same_model_alpha_variant_none(train):
    al = train["out"]["alloc"]
    rows = al[al["method"] == "time"]
    assert len(rows) == 24                       # 6 models x 2 alphas x 2 variants
    for _, row in rows.iterrows():
        raw = al[(al["model"] == row["model"]) & (al["method"] == "none")
                 & (al["alpha"] == row["alpha"]) & (al["variant"] == row["variant"])]
        assert len(raw) == 1
        want = bool(row["exceed_rate"] < raw["exceed_rate"].iloc[0])
        assert row["pass_beats_raw"] is want


def test_etf_only_weights_hold_no_stocks(train):
    held = train["out"]["weight_symbols"]
    allowed = set(CFG.etfs) | {CFG.cash}
    ws_stocks = set()
    for (sid, variant), syms in held.items():
        if variant == "etf_only":
            assert set(syms) <= allowed, sid
        else:
            ws_stocks |= set(syms) - allowed
    assert ws_stocks                                  # with_stocks does hold stocks


def _toy_frame(seed: int = 3):
    """One model's walk-forward rows: 2 ETFs + 2 stocks over 120 weekly anchors."""
    import numpy as np
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2016-01-04", periods=620)
    anchors = days[4::5][:120]
    syms = ["SPY", "QQQ", "S00", "S01"]
    rows, feat = [], []
    for s in syms:
        for i, a in enumerate(anchors):
            point = 0.15 + 0.02 * rng.standard_normal()
            rows.append({"anchor": a, "symbol": s, "model": "hv", "point": point,
                         "q90": point * 1.2, "q95": point * 1.35,
                         "y": point * float(np.exp(0.3 * rng.standard_normal())),
                         "label_end": days[4 + 5 * i + 5], "fallback": False})
            feat.append({"anchor": a, "symbol": s, "rv22": rng.uniform(0.1, 0.3),
                         "rv5": rng.uniform(0.1, 0.4)})
    fm = pd.DataFrame(rows)
    feats = pd.DataFrame(feat).set_index(["anchor", "symbol"])
    return fm, feats, days


def test_etf_only_regime_h_ignores_stock_rows():
    """I-1: the etf_only regime h (and the ETF uppers) depend on ETF rows only."""
    import numpy as np
    fm, feats, days = _toy_frame()
    etf = fm["symbol"].isin(["SPY", "QQQ"]).to_numpy()
    sel = {"with_stocks": np.ones(len(fm), dtype=bool), "etf_only": etf}
    fit_end = days[-1]
    cals, info = alloc_run.calibrate_setting(fm, feats, "regime", 0.90, CFG, days, fit_end,
                                             sel)
    stock_y = fm["y"].where(etf, fm["y"] * np.where(np.arange(len(fm)) % 2, 3.0, 0.2))
    cals2, info2 = alloc_run.calibrate_setting(fm.assign(y=stock_y), feats, "regime", 0.90,
                                               CFG, days, fit_end, sel)
    assert info["regime_h"]["etf_only"] == info2["regime_h"]["etf_only"]
    assert info["regime_coverage"]["etf_only"] == info2["regime_coverage"]["etf_only"]
    np.testing.assert_array_equal(cals["etf_only"].loc[etf, "upper"],
                                  cals2["etf_only"].loc[etf, "upper"])
    assert info["regime_coverage"]["with_stocks"] != info2["regime_coverage"]["with_stocks"]
    # non-regime methods: one calibration serves both variants
    c3, i3 = alloc_run.calibrate_setting(fm, feats, "time", 0.90, CFG, days, fit_end, sel)
    assert i3 == {} and c3["etf_only"] is c3["with_stocks"]


def test_loads_only_common_stocks_etfs_and_cash(train):
    syms = train["loaded"][0]
    assert syms is not None and set(syms) == set(SYMBOLS)    # every synthetic stock is common
    assert CFG.cash in syms and set(CFG.etfs) <= set(syms)


def test_loaded_symbols_exclude_non_common_stocks(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    meta = store.load_meta("us")
    meta.loc["S01", "is_common_share"] = False
    meta.loc["S02", "product"] = "etf"
    store.save_meta("us", meta)
    got = alloc_run._panel_symbols("us", CFG.etfs + [CFG.cash])
    assert "S01" not in got and "S02" not in got and "S03" in got and "SPY" in got


def test_etf_dividend_fetch_failure_is_fatal(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch, failing=("SPY",))
    with pytest.raises(pipeline.LabError, match="SPY"):
        alloc_run.train_run("us")


def test_cash_dividend_fetch_failure_is_fatal(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch, failing=(CFG.cash,))
    with pytest.raises(pipeline.LabError, match=CFG.cash):
        alloc_run.train_run("us")


def test_train_run_upper_tol_column(train):
    """Rule A: no upper_tol argument and `upper_tol: null` in the config -> U = ∞, so the
    check never binds; target_weights gets the model point and the calibrated upper."""
    out, al = train["out"], train["out"]["alloc"]
    assert out["upper_tol"] == math.inf and out["upper_tol_source"] == "unset"
    assert "check_bind_share" in al.columns
    fc = al[al["kind"] == "forecast"]
    assert fc["check_bind_share"].eq(0.0).all()
    assert al.loc[al["kind"] == "baseline", "check_bind_share"].isna().all()
    calls = train["tw_calls"]
    n_settings = len(MODELS) * len(CALIBRATIONS) * len(CFG.alphas)
    assert len(calls) == n_settings * 2 * out["n_anchors"]
    assert {u for _, _, u in calls} == {math.inf}
    assert all(list(p.index) == list(u.index) for p, u, _ in calls)
    assert any(((u - p).abs() > 1e-12).any() for p, u, _ in calls)   # point != upper


def test_resolve_upper_tol():
    assert alloc_run.resolve_upper_tol(None, None) == (math.inf, "unset")
    assert alloc_run.resolve_upper_tol(None, 1.5) == (1.5, "config")
    assert alloc_run.resolve_upper_tol(2.0, 1.5) == (2.0, "arg")
    assert alloc_run.resolve_upper_tol(math.inf, 1.5) == (math.inf, "arg")
    for bad in (1.0, 0.5, float("nan")):
        with pytest.raises(pipeline.LabError, match="upper_tol"):
            alloc_run.resolve_upper_tol(bad, None)


def _stub_cli(train, monkeypatch, source):
    seen = []

    def stub(market, progress=None, upper_tol=None, **data):
        assert data == {"source": "toss"}          # the CLI default data source
        seen.append(upper_tol)
        u, _ = alloc_run.resolve_upper_tol(upper_tol, 1.5 if source == "config" else None)
        return {**train["out"], "upper_tol": u,
                "upper_tol_source": "arg" if upper_tol is not None else source}
    monkeypatch.setattr(alloc_run, "train_run", stub)
    return seen


@pytest.mark.parametrize("arg, want, header", [
    (None, None, "upper_tol: inf (not chosen yet)"),
    ("inf", math.inf, "upper_tol: inf (--upper-tol)"),
    ("1.25", 1.25, "upper_tol: 1.25 (--upper-tol)"),
    ("2", 2.0, "upper_tol: 2 (--upper-tol)")])
def test_cli_alloc_forecast_upper_tol_option(train, monkeypatch, arg, want, header):
    seen = _stub_cli(train, monkeypatch, "unset")
    extra = [] if arg is None else ["--upper-tol", arg]
    r = CliRunner().invoke(app, ["alloc", "forecast", "--market", "us", *extra])
    assert r.exit_code == 0, (r.output, r.exception)
    assert seen == [want]
    assert header in r.output


def test_cli_alloc_forecast_upper_tol_from_config(train, monkeypatch):
    _stub_cli(train, monkeypatch, "config")
    r = CliRunner().invoke(app, ["alloc", "forecast", "--market", "us"])
    assert r.exit_code == 0, (r.output, r.exception)
    assert "upper_tol: 1.5 (config/alloc/us.yaml)" in r.output


@pytest.mark.parametrize("bad", ["1", "0.9", "abc", "nan", "-inf"])
def test_cli_alloc_forecast_bad_upper_tol(train, monkeypatch, bad):
    seen = _stub_cli(train, monkeypatch, "unset")
    r = CliRunner().invoke(app, ["alloc", "forecast", "--market", "us", "--upper-tol", bad])
    assert r.exit_code != 0
    assert seen == []


def test_pool_since_first_quarter_membership():
    """pool_since: ETFs None; a stock joins at the first universe quarter start that lists it
    at some anchor (warm-up anchors included), never later, and a stock never in the asset
    set at any anchor is absent."""
    q = pd.DatetimeIndex(["2016-01-04", "2016-04-01", "2016-07-01", "2016-10-03"])
    uni = pd.DataFrame({"symbols": pd.Series([["S01"], ["S01", "S02"], ["S03"], ["S04"]],
                                             index=q, dtype=object)})
    anchors = pd.DatetimeIndex(["2016-01-08", "2016-04-08", "2016-07-08", "2016-07-15"])
    got = alloc_run._pool_since(anchors, uni, CFG)
    assert {s: got[s] for s in CFG.etfs} == {s: None for s in CFG.etfs}
    assert got["S01"] == q[0] and got["S02"] == q[1] and got["S03"] == q[2]
    assert "S04" not in got                      # its quarter has no anchor here
    assert alloc_run._pool_since(anchors[:1], uni, CFG).keys() == set(CFG.etfs) | {"S01"}


def test_train_run_pools_by_membership_date(train):
    """The walk-forward gets pool_since over every forecast symbol (warm-up members
    included); downstream forecast rows are the train-anchor asset-set symbols only."""
    (call,) = train["wf_calls"]
    since = call["pool_since"]
    assert since is not None and set(call["symbols"]) == set(since)
    assert all(since[s] is None for s in CFG.etfs)
    stocks = {s: d for s, d in since.items() if s not in CFG.etfs}
    assert len(stocks) >= 30
    for d in stocks.values():                       # a quarter's first trading day
        assert isinstance(d, pd.Timestamp) and d.month in (1, 4, 7, 10) and d.day <= 7
        assert d <= call["anchors"].max()
    assert min(stocks.values()) < pd.Timestamp(TRAIN[0])     # warm-up memberships count
    assert train["out"]["n_symbols"] <= len(call["symbols"])
    used = set().union(*(set(cal["symbol"]) for cal, _ in train["fm_calls"]))
    assert used <= set(call["symbols"]) and len(used) <= train["out"]["n_symbols"]
