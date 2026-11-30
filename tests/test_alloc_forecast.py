"""alloc.forecast.upper_vol (spec §6.6) on the synthetic store."""
import json
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from autotrade import pipeline
from autotrade.alloc import dividends as dv
from autotrade.alloc import forecast as fcst
from autotrade.alloc import forward as alloc_forward
from autotrade.alloc import record as rec_mod
from autotrade.alloc import run as alloc_run
from autotrade.alloc.calibrate import calibrate
from autotrade.data import store
from autotrade.validate.experiments import ExperimentLog
from autotrade.validate.seal import SealRegistry
from tests.test_alloc_forward import R, _extend, _setup, _shared_cache
from tests.test_alloc_run import CFG, SEALED, TRAIN, VALID, _listing, _write_env
from tests.test_alloc_validate import U

ASOF = date(2017, 3, 15)             # a Wednesday in the valid window
ANCHOR = date(2017, 3, 10)           # the Friday before it
EWMA = "ewma|time|0.90"
SETTINGS = (None, "qlgbm|time|0.90", "hv|regime|0.90")
OUTSIDE = "ZZZ"                      # stored, not in the research universe


def _add_symbol(sym: str, start: str = "2014-12-01", end: str = "2017-06-30",
                seed: int = 5) -> None:
    """Store a symbol that has no meta row (so it is no stock-universe candidate)."""
    idx = pd.bdate_range(start, end, name="date")
    rng = np.random.default_rng(seed)
    close = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.015, len(idx)))), index=idx)
    df = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99,
                       "close": close, "volume": 1000.0}, index=idx)
    store.save_daily("us", sym, df)


def _perturb_after(day: date) -> None:
    for sym in store.stored_symbols("us"):
        df = store.load_daily("us", sym)
        after = df.index > pd.Timestamp(day)
        k = np.linspace(1.5, 3.0, int(after.sum()))
        for c in ("open", "high", "low", "close"):
            df.loc[after, c] = df.loc[after, c] * (k if c != "low" else k * 0.7)
        df.loc[after, "volume"] = df.loc[after, "volume"] * 100
        store.save_daily("us", sym, df)


@pytest.fixture(scope="module")
def computed(tmp_path_factory):
    """Every setting at ASOF; then again after all bars and dividends after ASOF changed."""
    root = tmp_path_factory.mktemp("alloc-forecast")
    with pytest.MonkeyPatch.context() as mp:
        research = _write_env(root, mp)
        _add_symbol(OUTSIDE)
        ends = []
        real = fcst.load_panel

        def spy(market, symbols, start, end):
            ends.append(pd.Timestamp(end))
            return real(market, symbols, start, end)
        mp.setattr(fcst, "load_panel", spy)
        before = _listing(research)
        shared = _shared_cache()
        base = {s: fcst.upper_vol("SPY", ASOF, setting=s) for s in SETTINGS}
        outside = {s: fcst.upper_vol(OUTSIDE, ASOF, setting=s) for s in SETTINGS[:2]}
        asof_ends = list(ends)
        mid = {d: fcst.upper_vol("SPY", d) for d in
               (date(2017, 3, 9), ANCHOR, date(2017, 3, 11), date(2017, 3, 16),
                date(2017, 3, 17))}
        after = _listing(research)
        shared_after = _shared_cache()
        _perturb_after(ASOF)

        def late_dividends(sym):
            return pd.Series([5.0], index=pd.DatetimeIndex(["2017-03-20"]))
        mp.setattr(dv, "_fetch_dividends", late_dividends)
        again = {s: fcst.upper_vol("SPY", ASOF, setting=s) for s in SETTINGS}
        outside_again = {s: fcst.upper_vol(OUTSIDE, ASOF, setting=s) for s in SETTINGS[:2]}
    return {"base": base, "again": again, "outside": outside, "mid": mid,
            "outside_again": outside_again, "ends": asof_ends, "before": before,
            "after": after, "shared": shared, "shared_after": shared_after}


def test_values_are_finite_positive_floats(computed):
    for v in [*computed["base"].values(), *computed["outside"].values()]:
        assert isinstance(v, float) and math.isfinite(v) and v > 0


def test_no_look_ahead(computed):
    assert computed["again"] == computed["base"]
    assert computed["outside_again"] == computed["outside"]


def test_reads_nothing_after_asof(computed):
    assert computed["ends"] and all(e <= pd.Timestamp(ASOF) for e in computed["ends"])


def test_uses_the_last_completed_weekly_anchor(computed):
    mid, v = computed["mid"], computed["base"][None]
    assert mid[ANCHOR] == mid[date(2017, 3, 11)] == mid[date(2017, 3, 16)] == v
    assert mid[date(2017, 3, 9)] != v          # still the previous week's anchor
    assert mid[date(2017, 3, 17)] != v         # a Friday is its own anchor


def test_writes_nothing_to_research_or_the_shared_cache(computed):
    assert computed["before"] == computed["after"]
    assert computed["shared"] == computed["shared_after"]


def test_data_before_the_anchor_matters(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    base = fcst.upper_vol("SPY", ASOF)
    _perturb_after(date(2017, 3, 1))
    assert fcst.upper_vol("SPY", ASOF) != base


@pytest.mark.parametrize("sid,symbol", [("ewma|time|0.90", "SPY"), ("har|rolling|0.95", "S03"),
                                        ("qlgbm|time|0.90", "SPY")])
def test_equals_the_research_path(tmp_path, monkeypatch, sid, symbol):
    """Forecast and calibration at an anchor are causal, so a later-ending research run has
    the same value at that anchor."""
    _write_env(tmp_path, monkeypatch)
    model, method, alpha = sid.split("|")
    p = alloc_run._prepare("us", CFG, VALID[0], VALID[1], "valid", lambda m: None,
                           models=(model,), symbol_order=[])
    assert symbol in p["ever"]
    fm, _ = alloc_run._model_rows(p, CFG, model)
    cal = calibrate(fm, p["feats"], method, float(alpha), CFG, calendar=p["idx"])
    want = cal.loc[(cal["anchor"] == pd.Timestamp(ANCHOR)) & (cal["symbol"] == symbol),
                   "upper"].iloc[0]
    got = fcst.upper_vol(symbol, ASOF, alpha=float(alpha), setting=sid)
    assert got == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("sid", [None, "qlgbm|time|0.90"])
def test_alpha_95_is_at_least_alpha_90(tmp_path, monkeypatch, sid):
    _write_env(tmp_path, monkeypatch)
    hi = fcst.upper_vol("SPY", ASOF, alpha=0.95,
                        setting=sid and sid.replace("0.90", "0.95"))
    assert hi >= fcst.upper_vol("SPY", ASOF, alpha=0.90, setting=sid)


# ---------------------------------------------------------------- NaN
def test_nan_for_unknown_symbol_and_too_little_history(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    _add_symbol("NEW", start="2017-02-01")          # about 5 realized weekly scores
    _add_symbol("GONE", end="2017-02-28")           # delisted before the anchor
    _add_symbol("LATE", start="2017-04-03")         # listed after asof
    for sym in ("NOPE", "NEW", "GONE", "LATE"):
        assert math.isnan(fcst.upper_vol(sym, ASOF)), sym
    assert math.isnan(fcst.upper_vol("NOPE", ASOF, setting="qlgbm|time|0.90"))
    for asof in (date(2010, 1, 8), date(2014, 12, 3), date(2014, 12, 12),
                 date(2015, 2, 6)):
        assert math.isnan(fcst.upper_vol("SPY", asof)), asof
    # an uncalibrated setting needs no scores
    assert fcst.upper_vol("NEW", ASOF, setting="ewma|none|0.90") > 0


def test_nan_when_the_stored_data_does_not_reach_the_week(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)                # stored through 2017-06-30
    assert fcst.upper_vol("SPY", date(2017, 7, 6)) > 0          # last week = 06-30
    assert math.isnan(fcst.upper_vol("SPY", date(2017, 7, 7)))  # week of 07-07 not stored


def test_cash_symbol_is_forecast_like_any_stored_symbol(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    for sid in (EWMA, "qlgbm|time|0.90"):
        assert fcst.upper_vol(CFG.cash, ASOF, setting=sid) > 0


def test_etf_dividend_failure_without_cache_raises(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch, failing=("SPY",))
    with pytest.raises(pipeline.LabError, match="dividend"):
        fcst.upper_vol("S03", ASOF)


# ---------------------------------------------------------------- setting resolution
def _log_recommended(setting: str, sharpe: float, recommended=True,
                     variant="with_stocks") -> None:
    model, method, alpha = setting.split("|")
    params = {"model": model, "method": method, "alpha": float(alpha), "upper_tol": U,
              "variant": variant}
    metrics = {"validate_runs": 1, "recommended": recommended, "sharpe": sharpe}
    line = ExperimentLog.format_row(
        "alloc", "us", "alloc", rec_mod.alloc_rule_id(setting, U), params, "alloc_validate",
        (VALID[0].isoformat(), VALID[1].isoformat()), metrics)
    ExperimentLog(pipeline.experiments_path()).append_lines([line])


def _same(alpha: float, setting: str) -> None:
    got = fcst.upper_vol("SPY", ASOF, alpha=alpha)
    assert got == fcst.upper_vol("SPY", ASOF, alpha=alpha, setting=setting)


def test_default_is_ewma_time_without_record_or_recommendation(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    _same(0.90, "ewma|time|0.90")
    _same(0.95, "ewma|time|0.95")
    rec_mod.alloc_record("us", create=True)
    _log_recommended("hv|time|0.90", 2.0, recommended=False)
    _same(0.90, "ewma|time|0.90")


def test_default_is_the_best_latest_recommendation(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    rec_mod.alloc_record("us", create=True)
    _log_recommended("hv|rolling|0.90", 0.5)
    _log_recommended("har|time|0.95", 1.5)
    _log_recommended("garch|time|0.90", 9.0, recommended=False)
    _log_recommended("garch|rolling|0.90", 9.0, variant="etf_only")
    _same(0.90, "har|time|0.90")             # the alpha argument decides the level
    _same(0.95, "har|time|0.95")
    assert fcst.upper_vol("SPY", ASOF) != fcst.upper_vol("SPY", ASOF, setting=EWMA)


def test_default_is_the_registered_setting(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, settings=("hv|rolling|0.90",))
    alloc_forward.register("us")
    _log_recommended("har|time|0.95", 1.5)               # the registration wins
    _same(0.90, "hv|rolling|0.90")
    _same(0.95, "hv|rolling|0.95")


@pytest.mark.parametrize("kw,match", [
    ({"alpha": 0.95, "setting": "ewma|time|0.90"}, "conflicts"),
    ({"setting": "ewma|time|0.95"}, "conflicts"),
    ({"alpha": 0.5}, "alpha"),
    ({"setting": "ewma|time"}, "model\\|method\\|alpha"),
    ({"setting": "nope|time|0.90"}, "unknown"),
    ({"setting": "ewma|nope|0.90"}, "unknown"),
    ({"setting": "ewma|time|x"}, "alpha"),
])
def test_bad_setting_or_alpha(tmp_path, monkeypatch, kw, match):
    _write_env(tmp_path, monkeypatch)
    with pytest.raises(pipeline.LabError, match=match):
        fcst.upper_vol("SPY", ASOF, **kw)


# ---------------------------------------------------------------- regime
def test_regime_uses_frozen_train_choices(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    ends, seen = [], []
    real_lp, real_cal = alloc_run.load_panel, alloc_run.calibrate

    def spy_lp(market, symbols, start, end):
        ends.append(pd.Timestamp(end))
        return real_lp(market, symbols, start, end)

    def spy_cal(*a, **k):
        seen.append(k)
        return real_cal(*a, **k)
    monkeypatch.setattr(alloc_run, "load_panel", spy_lp)
    monkeypatch.setattr(alloc_run, "calibrate", spy_cal)
    assert fcst.upper_vol("SPY", ASOF, setting=R) > 0
    assert ends and all(e == pd.Timestamp(TRAIN[1]) for e in ends)
    final = seen[-1]
    want = alloc_run.frozen_choices("us", CFG, TRAIN, [R])["regime_h"][R]["with_stocks"]
    assert final["regime_h"] == want and final["fit_end"] == TRAIN[1]


def test_regime_refuses_before_the_train_end(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    with pytest.raises(pipeline.LabError, match="train"):
        fcst.upper_vol("SPY", date(2016, 11, 4), setting=R)


def test_regime_uses_the_registered_h(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch, settings=(R,))
    alloc_forward.register("us")
    f = research / "forward-alloc-us.json"
    reg = json.loads(f.read_text(encoding="utf-8"))
    reg["settings"][0]["regime_h"] = {"with_stocks": 0.5, "etf_only": 2.0}
    f.write_text(json.dumps(reg), encoding="utf-8")
    seen = []
    real_cal = alloc_run.calibrate

    def spy_cal(*a, **k):
        seen.append(k["regime_h"])
        return real_cal(*a, **k)

    def boom(*a, **k):
        raise AssertionError("the registered regime h must be used")
    monkeypatch.setattr(alloc_run, "calibrate", spy_cal)
    monkeypatch.setattr(alloc_run, "_frozen_regime_h", boom)
    assert fcst.upper_vol("SPY", ASOF) > 0
    assert seen == [0.5]
    # the 0.95 bound is another setting: its h is not registered, so it is recomputed
    with pytest.raises(AssertionError, match="registered regime h"):
        fcst.upper_vol("SPY", ASOF, alpha=0.95)


def test_forward_anchors_use_the_registered_symbol_order(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, settings=("qlgbm|time|0.90",))
    rec = alloc_forward.register("us")
    SealRegistry(pipeline.seal_path()).open("alloc", "us", "alloc:mine")
    _extend("2017-07-14")
    seen = []
    real = fcst.walk_forward

    def spy(r, *a, **k):
        seen.append(list(r.columns))
        return real(r, *a, **k)
    monkeypatch.setattr(fcst, "walk_forward", spy)
    got = fcst.upper_vol("SPY", date(2017, 7, 14))
    p = alloc_run._prepare("us", CFG, date(2017, 7, 3), date(2017, 7, 14), "forward",
                           lambda m: None, models=("qlgbm",), purge_h=0,
                           symbol_order=rec["symbol_order"])
    fm, _ = alloc_run._model_rows(p, CFG, "qlgbm")
    cal = calibrate(fm, p["feats"], "time", 0.90, CFG, calendar=p["idx"])
    want = cal.loc[(cal["anchor"] == pd.Timestamp("2017-07-14"))
                   & (cal["symbol"] == "SPY"), "upper"].iloc[0]
    assert got == pytest.approx(want, rel=1e-12)
    order = [s for s in rec["symbol_order"] if s in seen[0]]
    assert seen[0][:len(order)] == order


# ---------------------------------------------------------------- seal guard
def _no_price_reads(mp):
    def boom(*a, **k):
        raise AssertionError("a price was read")
    for mod, name in ((fcst, "load_panel"), (alloc_run, "load_panel"),
                      (store, "load_daily"), (store, "load_bars")):
        mp.setattr(mod, name, boom)


@pytest.mark.parametrize("asof", [date(2017, 4, 1), date(2017, 5, 17), SEALED[1],
                                  date(2017, 7, 1), date(2017, 7, 14), date(2030, 1, 4)])
def test_after_the_valid_end_is_refused_without_a_ticket(tmp_path, monkeypatch, asof):
    _write_env(tmp_path, monkeypatch)
    rec_mod.alloc_record("us", create=True)
    _no_price_reads(monkeypatch)
    for sym in ("SPY", "NOPE"):
        with pytest.raises(pipeline.LabError, match="seal"):
            fcst.upper_vol(sym, asof)
    assert not pipeline.seal_path().exists()


def test_seal_ticket_of_the_current_cycle_allows_the_window(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    rec_mod.alloc_record("us", create=True)
    registry = SealRegistry(pipeline.seal_path())
    registry.open("alloc", "us", "alloc:other", cycle=2)        # another cycle
    registry.open("swing", "us", "swing:other")                 # another pocket
    registry.open("alloc", "kr", "alloc:kr")                    # another market
    with pytest.raises(pipeline.LabError, match="seal"):
        fcst.upper_vol("SPY", date(2017, 5, 17))
    registry.open("alloc", "us", "alloc:mine")
    before = pipeline.seal_path().read_bytes()
    assert fcst.upper_vol("SPY", date(2017, 5, 17)) > 0
    assert pipeline.seal_path().read_bytes() == before


def test_valid_end_needs_no_ticket(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    rec_mod.alloc_record("us", create=True)
    assert fcst.upper_vol("SPY", VALID[1]) > 0
    assert not pipeline.seal_path().exists()


def test_dates_after_the_data_cutoff_need_a_ticket_too(tmp_path, monkeypatch):
    """Their anchor and history reach into the sealed window."""
    _write_env(tmp_path, monkeypatch)
    rec_mod.alloc_record("us", create=True)
    _extend("2017-07-14")
    with pytest.raises(pipeline.LabError, match="seal"):
        fcst.upper_vol("SPY", date(2017, 7, 14))
    SealRegistry(pipeline.seal_path()).open("alloc", "us", "alloc:mine")
    assert fcst.upper_vol("SPY", date(2017, 7, 14)) > 0


def test_without_an_alloc_record_nothing_is_guarded(tmp_path, monkeypatch):
    _write_env(tmp_path, monkeypatch)
    assert fcst.upper_vol("SPY", date(2017, 5, 17)) > 0
    assert not pipeline.seal_path().exists()
