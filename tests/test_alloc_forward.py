"""Alloc paper forward test (alloc.forward) and `lab alloc forward register|run` on a
synthetic store with synthetic `final` log rows."""
import json
import math
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from autotrade import pipeline
from autotrade.alloc import dividends as dv
from autotrade.alloc import forward as alloc_forward
from autotrade.alloc import record as rec_mod
from autotrade.alloc import run as alloc_run
from autotrade.alloc.universe import assets_on, stock_universe
from autotrade.cli import app
from autotrade.data import store
from autotrade.validate import periods as period_store
from autotrade.validate.experiments import ExperimentLog
from tests.fixtures import make_panel
from tests.test_alloc_run import CFG, SEALED, SYMBOLS, TRAIN, _listing
from tests.test_alloc_validate import U, _env, _set_upper_tol

A, B, R = "hv|rolling|0.90", "ewma|time|0.95", "hv|regime|0.90"
START = date(2017, 7, 3)             # Monday after the data cutoff (= the sealed end)
D1 = "2017-07-26"                    # a Wednesday: its week is still open
D2 = "2017-09-29"
SEALED_ISO = (SEALED[0].isoformat(), SEALED[1].isoformat())
CAPITAL = 5_000_000 / 1380.0         # lab.capital.paper at the synced usd_krw


def _final_row(setting, passed=True, variant="with_stocks", upper_tol=U, period=SEALED_ISO,
               cycle=1, rule_id=None):
    model, method, alpha = setting.split("|")
    params = {"model": model, "method": method, "alpha": float(alpha),
              "upper_tol": upper_tol, "variant": variant}
    metrics = {"passed": passed, "cycle": cycle,
               "ticket_opened_at": "2026-11-30T00:00:00+00:00"}
    line = ExperimentLog.format_row(
        "alloc", "us", "alloc", rule_id or rec_mod.alloc_rule_id(setting, upper_tol), params,
        "final", period, metrics)
    ExperimentLog(pipeline.experiments_path()).append_lines([line])


def _finals(setting, **kw):
    for v in ("with_stocks", "etf_only"):
        _final_row(setting, variant=v, **kw)


def _setup(root: Path, mp: pytest.MonkeyPatch, settings=(A,), today=START) -> Path:
    research = _env(root, mp)
    rec_mod.alloc_record("us", create=True)
    for s in settings:
        _finals(s)
    mp.setattr(alloc_forward, "_today", lambda market: today)
    return research


def _extend(end: str) -> None:
    """Append synthetic bars after each stored symbol's last date, through `end`."""
    n = len(pd.bdate_range("2014-12-01", end))
    p = make_panel(n, SYMBOLS, seed=11, start="2014-12-01",
                   products={s: "etf" for s in CFG.etfs + [CFG.cash]})
    for sym in SYMBOLS:
        old = store.load_daily("us", sym)
        new = pd.DataFrame({"open": p.open[sym], "high": p.high[sym], "low": p.low[sym],
                            "close": p.close[sym], "volume": p.volume[sym]})
        new = new[new.index > old.index.max()]
        store.save_daily("us", sym, pd.concat([old[new.columns], new]))


def _record(research: Path) -> dict:
    return json.loads((research / "forward-alloc-us.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- register
def test_register_freezes_the_passed_settings(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch, settings=(A,))
    _finals(B, passed=False)
    rec = alloc_forward.register("us")
    assert rec == _record(research)
    assert [s["setting"] for s in rec["settings"]] == [A]
    s = rec["settings"][0]
    assert s["rule_id"] == rec_mod.alloc_rule_id(A, U) and s["twin"] == "hv|none|0.90"
    assert rec["start"] == START.isoformat() and rec["upper_tol"] == U
    assert rec["data_cutoff"] == SEALED[1].isoformat() and rec["benchmark"] == "SPY"
    assert rec["capital_krw"] == 5_000_000 and rec["usd_krw"] == 1380.0
    assert rec["capital"] == pytest.approx(CAPITAL)
    assert rec["train"] == [TRAIN[0].isoformat(), TRAIN[1].isoformat()]
    assert rec["config"]["target_vol"] == CFG.target_vol and rec["config"]["etfs"] == CFG.etfs


def test_register_stores_the_train_frozen_regime_h(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, settings=(R,))
    rec = alloc_forward.register("us")
    want = alloc_run.frozen_choices("us", CFG, TRAIN, [R])["regime_h"][R]
    assert rec["settings"][0]["regime_h"] == want
    _extend("2017-07-14")

    def boom(*a, **k):
        raise AssertionError("run must use the registered regime h")
    monkeypatch.setattr(alloc_run, "_frozen_regime_h", boom)
    out = alloc_forward.run("us")
    assert out["n_weeks"] == 1 and out["equity"].notna().all()


def _refused(research: Path, match: str):
    before = _listing(research)
    with pytest.raises(pipeline.LabError, match=match):
        alloc_forward.register("us")
    assert _listing(research) == before
    assert not (research / "forward-alloc-us.json").exists()


def test_register_refuses_without_a_passed_final_row(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch, settings=())
    _refused(research, "passed")
    _finals(A, passed=False)
    _refused(research, "passed")
    _final_row(B, passed=True, variant="etf_only")        # not the decision variant
    _refused(research, "passed")
    _finals(B, period=("2016-04-01", "2016-06-30"))       # another sealed period
    _refused(research, "passed")
    _finals(R, cycle=2)                                   # another cycle
    _refused(research, "passed")


def test_register_refuses_a_changed_upper_tol(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch)
    _set_upper_tol(tmp_path, 1.5)
    _refused(research, "upper_tol")


def test_register_refuses_a_rule_id_mismatch(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch, settings=())
    _finals(A, rule_id="alloc:00000000")
    _refused(research, "rule_id")


def test_register_refuses_without_alloc_record(tmp_path, monkeypatch):
    research = _env(tmp_path, monkeypatch)
    _finals(A)
    monkeypatch.setattr(alloc_forward, "_today", lambda market: START)
    _refused(research, "no alloc period record")


def test_register_start_must_be_after_the_data_cutoff(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch, today=SEALED[1])
    _refused(research, "after the data cutoff")


def test_register_refuses_twice(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch)
    alloc_forward.register("us")
    first = (research / "forward-alloc-us.json").read_text()
    _finals(B)
    with pytest.raises(pipeline.LabError, match="already registered"):
        alloc_forward.register("us")
    assert (research / "forward-alloc-us.json").read_text() == first


def test_register_refuses_limited_data(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch)
    pipeline.limited_marker("us").parent.mkdir(parents=True, exist_ok=True)
    pipeline.limited_marker("us").touch()
    _refused(research, "partial universe")


# ---------------------------------------------------------------- run
def test_run_without_registration(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    with pytest.raises(pipeline.LabError, match="forward register"):
        alloc_forward.run("us")


def test_run_before_any_new_bar(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch)
    alloc_forward.register("us")
    before = _listing(research)

    def boom(*a, **k):
        raise AssertionError("nothing to evaluate yet")
    monkeypatch.setattr(alloc_run, "load_panel", boom)
    out = alloc_forward.run("us")
    assert "no bars after start" in out["message"]
    assert out["metrics"] == {} and out["n_weeks"] == 0
    assert out["equity"].empty and out["spy_equity"].empty and out["settings"] == []
    assert out["last_bar"] == pd.Timestamp(SEALED[1])
    r = CliRunner().invoke(app, ["alloc", "forward", "run", "--market", "us"])
    assert r.exit_code == 0, (r.output, r.exception)
    assert "no bars after start" in r.output
    assert _listing(research) == before


def test_run_before_the_first_fill(tmp_path, monkeypatch):
    """The first week's anchor (Friday) is the latest bar: nothing is filled yet."""
    _setup(tmp_path, monkeypatch)
    alloc_forward.register("us")
    _extend("2017-07-07")
    out = alloc_forward.run("us")
    assert "no filled week" in out["message"]
    assert out["metrics"] == {} and out["n_weeks"] == 0 and out["equity"].empty
    assert out["last_bar"] == pd.Timestamp("2017-07-07")


@pytest.fixture(scope="module")
def forwarded(tmp_path_factory):
    """Register A and B, run through D1, extend the store to D2, run again (without the
    experiment log), then the CLI. run_backtest calls are recorded."""
    root = tmp_path_factory.mktemp("alloc-forward")
    with pytest.MonkeyPatch.context() as mp:
        research = _setup(root, mp, settings=(A, B))
        alloc_forward.register("us")
        pipeline.experiments_path().unlink()          # run reads the registration only
        calls = []
        real_bt = alloc_run.run_backtest

        def spy_bt(weights, panel, r_total, cm, start, end, **k):
            res = real_bt(weights, panel, r_total, cm, start, end, **k)
            calls.append({"weights": weights, "start": pd.Timestamp(start),
                          "end": pd.Timestamp(end), "res": res,
                          "rmax": r_total.index.max()})
            return res
        mp.setattr(alloc_run, "run_backtest", spy_bt)
        _extend(D1)
        before = _listing(research)
        seal_before = pipeline.seal_path().exists()
        out1 = alloc_forward.run("us")
        calls1 = list(calls)
        calls.clear()
        _extend(D2)
        out2 = alloc_forward.run("us")
        calls2 = list(calls)
        cli = CliRunner().invoke(app, ["alloc", "forward", "run", "--market", "us"])
        after = _listing(research)
    return {"out1": out1, "out2": out2, "calls1": calls1, "calls2": calls2, "cli": cli,
            "before": before, "after": after, "seal_before": seal_before,
            "research": research}


def test_run_writes_nothing_to_research(forwarded):
    assert forwarded["before"] == forwarded["after"]
    assert not forwarded["seal_before"]
    assert not (forwarded["research"] / "seal-registry.json").exists()


def test_run_equity_starts_at_capital_and_spy_is_aligned(forwarded):
    for out, end in ((forwarded["out1"], D1), (forwarded["out2"], D2)):
        assert out["message"] is None and out["last_bar"] == pd.Timestamp(end)
        eq, spy = out["equity"], out["spy_equity"]
        assert eq.iloc[0] == pytest.approx(CAPITAL) and spy.iloc[0] == pytest.approx(CAPITAL)
        assert eq.index.equals(spy.index)
        assert eq.index[0] == pd.Timestamp("2017-07-07")          # first anchor's close
        assert eq.index[-1] == pd.Timestamp(end)
        assert eq.notna().all() and spy.notna().all()
        assert [s["setting"] for s in out["settings"]] == [A, B]
        first = out["settings"][0]
        pd.testing.assert_series_equal(first["equity"], eq)
        assert first["metrics"] == out["metrics"]
        for s in out["settings"]:
            assert s["equity"].index.equals(eq.index)
            assert s["etf_only"]["equity"].index.equals(eq.index)


def test_run_equity_is_capital_times_the_backtest(forwarded):
    out = forwarded["out2"]
    res = forwarded["calls2"][2]["res"]   # after the `none` twin x 2 variants: A with_stocks
    pd.testing.assert_series_equal(out["equity"].iloc[1:], res.equity * CAPITAL,
                                   check_names=False, check_freq=False)


def test_run_metrics(forwarded):
    out = forwarded["out2"]
    m, eq = out["metrics"], out["equity"]
    assert m["n_weeks"] == out["n_weeks"] == 12      # anchors 07-07 .. 09-22
    assert m["n_complete_weeks"] == 12               # every filled week has its 5 days
    assert m["return"] == pytest.approx(eq.iloc[-1] / CAPITAL - 1)
    ret = eq.pct_change().dropna()
    assert m["vol"] == pytest.approx(ret.std(ddof=1) * math.sqrt(252))
    assert m["mdd"] == pytest.approx(float((1 - eq / eq.cummax()).max()))
    assert 0 <= m["exceed_rate"] <= 1
    spy = out["spy_metrics"]
    assert spy["return"] == pytest.approx(out["spy_equity"].iloc[-1] / CAPITAL - 1)
    assert {"vol", "mdd", "exceed_rate"} <= set(spy)
    assert forwarded["out1"]["n_weeks"] == 3         # 07-07, 07-14, 07-21


def test_run_weights_use_only_data_up_to_each_anchor(forwarded):
    """Later bars change nothing already decided: same weights at every earlier anchor and
    the same equity on every earlier day. Anchors are weekly, from the start, with their
    fill day stored; nothing past the last bar is read."""
    c1, c2 = forwarded["calls1"], forwarded["calls2"]
    assert len(c1) == len(c2)
    for a, b in zip(c1, c2):
        assert a["start"] == b["start"] == pd.Timestamp(START)
        assert a["end"] == pd.Timestamp(D1) and a["rmax"] <= pd.Timestamp(D1)
        assert b["end"] == pd.Timestamp(D2) and b["rmax"] <= pd.Timestamp(D2)
        for k, w in a["weights"].items():
            pd.testing.assert_series_equal(w, b["weights"][k])
    assert sorted(c1[0]["weights"]) == [pd.Timestamp(d) for d in
                                        ("2017-07-07", "2017-07-14", "2017-07-21")]
    e1, e2 = forwarded["out1"]["equity"], forwarded["out2"]["equity"]
    pd.testing.assert_series_equal(e1, e2.loc[e1.index], check_freq=False)
    s1, s2 = forwarded["out1"]["spy_equity"], forwarded["out2"]["spy_equity"]
    pd.testing.assert_series_equal(s1, s2.loc[s1.index], check_freq=False)


def test_cli_run(forwarded):
    r = forwarded["cli"]
    assert r.exit_code == 0, (r.output, r.exception)
    for text in (A, B, "SPY", "etf_only", "2017-07-03", D2, "exceed_rate"):
        assert text in r.output, text


def test_run_uses_the_registered_upper_tol_and_config(tmp_path, monkeypatch):
    """A later config edit does not change the registered rules."""
    _setup(tmp_path, monkeypatch)
    alloc_forward.register("us")
    _extend("2017-07-21")
    base = alloc_forward.run("us")
    _set_upper_tol(tmp_path, 2.0)
    again = alloc_forward.run("us")
    pd.testing.assert_series_equal(base["equity"], again["equity"])


def test_run_refreshes_dividends_and_keeps_the_cache_on_failure(tmp_path, monkeypatch):
    """A distribution after the cache was written must reach the forward returns; a failed
    refresh falls back to the cache and is reported."""
    _setup(tmp_path, monkeypatch)
    old = pd.Series([0.5], index=pd.DatetimeIndex(["2016-06-15"]))
    monkeypatch.setattr(dv, "_fetch_dividends", lambda s: old)
    dv.load_dividends(["SPY", "BIL"])                       # the stale cache
    alloc_forward.register("us")
    _extend("2017-07-21")
    new = pd.Series([0.5, 5.0], index=pd.DatetimeIndex(["2016-06-15", "2017-07-12"]))

    def fetch(sym):
        if sym == "BIL":
            raise RuntimeError("no network")
        return new if sym == "SPY" else pd.Series(dtype=float)
    monkeypatch.setattr(dv, "_fetch_dividends", fetch)
    out = alloc_forward.run("us")
    cached = pd.read_parquet(dv.cache_dir() / "SPY.parquet")["dividend"]
    assert pd.Timestamp("2017-07-12") in cached.index
    assert "BIL" in out["missing_dividends"]
    close = store.load_daily("us", "SPY")["close"]
    day = pd.Timestamp("2017-07-12")
    got = out["spy_equity"].pct_change()[day]
    plain = close.pct_change()[day]
    assert got == pytest.approx(plain + 5.0 / close.shift(1)[day])


def test_a_returning_stock_never_changes_past_pooled_forecasts(tmp_path, monkeypatch):
    """qlgbm bags rows, so its fit depends on the training rows' order. A warm-up-only
    pool member entering the top list in a later forward quarter must not reorder the rows
    of earlier refits: forecasts at past anchors stay identical."""
    _env(tmp_path, monkeypatch)
    _extend("2017-10-20")
    say = lambda m: None                                              # noqa: E731

    def prepare(end):
        return alloc_run._prepare("us", CFG, START, date.fromisoformat(end), "forward", say,
                                  models=("qlgbm",), purge_h=1, refresh_dividends=True,
                                  join_order=True)
    first = prepare("2017-09-15")
    extras = [s for s in first["pool_since"] if s not in first["ever"]]
    assert len(extras) >= 2
    back = extras[-1]                      # moves ahead of the other warm-up-only members
    df = store.load_daily("us", back)
    df.loc[(df.index >= "2017-07-01") & (df.index < "2017-10-01"), "volume"] *= 1000
    store.save_daily("us", back, df[["open", "high", "low", "close", "volume"]])
    panel = alloc_run.load_run_panel("us", CFG, date(2017, 10, 20))
    universe = stock_universe(panel, panel.meta, CFG)
    assert back not in assets_on("2017-09-15", universe, CFG, True)
    assert back in assets_on("2017-10-06", universe, CFG, True)

    later = prepare("2017-10-20")
    assert back in later["ever"]
    keys = ["anchor", "symbol", "model"]
    cols = ["point", "q90", "q95", "fallback"]
    a = first["fc"].set_index(keys)[cols]
    assert len(a) and not a["fallback"].all()
    pd.testing.assert_frame_equal(later["fc"].set_index(keys).loc[a.index, cols], a,
                                  check_exact=True)


def test_run_orders_the_pool_by_join_date(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    alloc_forward.register("us")
    _extend("2017-07-21")
    seen = []
    real = alloc_run.walk_forward

    def spy(r, *a, **k):
        seen.append((list(r.columns), list(k["pool_since"])))
        return real(r, *a, **k)
    monkeypatch.setattr(alloc_run, "walk_forward", spy)
    alloc_forward.run("us")
    assert len(seen) == 1 and seen[0][0] == seen[0][1]


def test_load_dividends_refresh_falls_back_to_the_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADE_ALLOC_CACHE", str(tmp_path / "cache"))
    s = pd.Series([1.0], index=pd.DatetimeIndex(["2016-01-05"]))
    monkeypatch.setattr(dv, "_fetch_dividends", lambda sym: s)
    dv.reset_missing()
    dv.load_dividends(["X"])
    monkeypatch.setattr(dv, "_fetch_dividends", lambda sym: pd.Series(dtype=float))
    assert dv.load_dividends(["X"], refresh=True)["X"].tolist() == [1.0]
    assert dv.missing_dividends() == ["X"]


def test_cli_register(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch)
    r = CliRunner().invoke(app, ["alloc", "forward", "register", "--market", "us"])
    assert r.exit_code == 0, (r.output, r.exception)
    assert A in r.output and START.isoformat() in r.output
    assert (research / "forward-alloc-us.json").exists()
    r = CliRunner().invoke(app, ["alloc", "forward", "register", "--market", "us"])
    assert r.exit_code == 1 and "already registered" in r.output
