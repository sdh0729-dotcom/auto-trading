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
import yaml
from typer.testing import CliRunner

from autotrade import pipeline
from autotrade.alloc import dividends as dv
from autotrade.alloc import forward as alloc_forward
from autotrade.alloc import record as rec_mod
from autotrade.alloc import run as alloc_run
from autotrade.cli import app
from autotrade.data import store
from autotrade.validate import periods as period_store
from autotrade.validate.experiments import ExperimentLog
from autotrade.validate.seal import SealRegistry
from tests.fixtures import make_panel
from tests.test_alloc_run import CFG, SEALED, SYMBOLS, TRAIN, VALID, _listing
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
    local, notice = rec.pop("local"), rec.pop("notice")
    assert rec == _record(research) and notice
    assert [s["setting"] for s in rec["settings"]] == [A]
    s = rec["settings"][0]
    assert s["rule_id"] == rec_mod.alloc_rule_id(A, U) and s["twin"] == "hv|none|0.90"
    assert rec["start"] == START.isoformat() and rec["upper_tol"] == U
    assert rec["data_cutoff"] == SEALED[1].isoformat() and rec["benchmark"] == "SPY"
    assert rec["capital_krw"] == 5_000_000
    assert local["usd_krw"] == 1380.0 and local["capital"] == pytest.approx(CAPITAL)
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


# ---------------------------------------------------------------- FX stays out of research/
def _local_files() -> list[Path]:
    return sorted((store.data_root() / "forward").glob("*.json"))


def _walk(v):
    if isinstance(v, dict):
        for k, x in v.items():
            yield k, None
            yield from _walk(x)
    elif isinstance(v, list):
        for x in v:
            yield from _walk(x)
    else:
        yield None, v


def _set_usd_krw(root: Path, value: float) -> None:
    f = root / "synced.yaml"
    d = yaml.safe_load(f.read_text())
    d["usd_krw"] = value
    f.write_text(yaml.safe_dump(d))


def test_registration_file_holds_nothing_fx_derived(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch)
    alloc_forward.register("us")
    rec = _record(research)
    assert not {"usd_krw", "capital"} & set(rec)
    for key, value in _walk(rec):
        assert key is None or ("usd" not in key.lower() and key != "capital"), key
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            for secret in (1380.0, 1 / 1380.0, CAPITAL):
                assert not math.isclose(value, secret, rel_tol=1e-3), value
    for p in research.rglob("*"):
        if p.is_file():
            assert "usd_krw" not in p.read_text(encoding="utf-8"), p.name


def test_local_fx_file_round_trip(tmp_path, monkeypatch):
    """The rate frozen at registration is kept under the data root; run uses it, not a later
    synced rate."""
    research = _setup(tmp_path, monkeypatch)
    out = alloc_forward.register("us")
    [path] = _local_files()
    assert path.is_relative_to(tmp_path / "data")
    local = json.loads(path.read_text(encoding="utf-8"))
    assert local == out["local"]
    rec = _record(research)
    for k in ("registration_id", "pocket", "market", "start", "registered_at",
              "capital_krw"):
        assert local[k] == rec[k], k
    assert local["usd_krw"] == 1380.0 and local["capital"] == pytest.approx(CAPITAL)
    _set_usd_krw(tmp_path, 2000.0)
    _extend("2017-07-14")
    ran = alloc_forward.run("us")
    assert ran["capital"] == pytest.approx(CAPITAL)
    assert ran["equity"].iloc[0] == pytest.approx(CAPITAL)


def test_run_without_the_local_fx_file(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch)
    alloc_forward.register("us")
    [path] = _local_files()
    path.unlink()
    _set_usd_krw(tmp_path, 2000.0)
    before = _listing(research)
    with pytest.raises(pipeline.LabError, match="local forward file .* missing"):
        alloc_forward.run("us")
    r = CliRunner().invoke(app, ["alloc", "forward", "run", "--market", "us"])
    assert r.exit_code == 1 and "missing" in r.output
    assert _listing(research) == before and not _local_files()


@pytest.mark.parametrize("change", [
    {"registration_id": "0" * 32}, {"start": "2017-07-04"}, {"capital_krw": 1},
    {"market": "kr"}, {"registered_at": "2000-01-01T00:00:00+00:00"},
    {"usd_krw": 1500.0}, {"capital": 1.0}, {"usd_krw": 0}, {"usd_krw": "x"}, None])
def test_run_refuses_a_mismatched_local_fx_file(tmp_path, monkeypatch, change):
    _setup(tmp_path, monkeypatch)
    alloc_forward.register("us")
    [path] = _local_files()
    if change is None:
        path.write_text("{broken", encoding="utf-8")
    else:
        local = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**local, **change}), encoding="utf-8")
    with pytest.raises(pipeline.LabError, match="local forward file"):
        alloc_forward.run("us")


def test_run_refuses_a_registration_without_an_id(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch)
    alloc_forward.register("us")
    rec = _record(research)
    del rec["registration_id"]
    (research / "forward-alloc-us.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(pipeline.LabError, match="local forward file"):
        alloc_forward.run("us")


@pytest.mark.parametrize("failing", ["_write_local", "_write_once"])
def test_register_failure_is_recoverable(tmp_path, monkeypatch, failing):
    """A failed write leaves no registration; registering again works."""
    research = _setup(tmp_path, monkeypatch)

    def boom(*a, **k):
        raise OSError("disk full")
    with monkeypatch.context() as mp:
        mp.setattr(alloc_forward, failing, boom)
        with pytest.raises(OSError, match="disk full"):
            alloc_forward.register("us")
    assert not (research / "forward-alloc-us.json").exists()
    alloc_forward.register("us")
    _extend("2017-07-14")
    assert alloc_forward.run("us")["capital"] == pytest.approx(CAPITAL)


def test_losing_a_registration_race_keeps_the_winners_local_file(tmp_path, monkeypatch):
    """A second register that passed the exists() check cannot break the first one."""
    research = _setup(tmp_path, monkeypatch)
    real = alloc_forward._write_once

    def raced(path, rec):
        monkeypatch.setattr(alloc_forward, "_write_once", real)
        alloc_forward.register("us")                       # the winner, in between
        _set_usd_krw(tmp_path, 2000.0)
        real(path, rec)
    monkeypatch.setattr(alloc_forward, "_write_once", raced)
    with pytest.raises(pipeline.LabError, match="already registered"):
        alloc_forward.register("us")
    _extend("2017-07-14")
    assert alloc_forward.run("us")["capital"] == pytest.approx(CAPITAL)


# ---------------------------------------------------------------- registration notice
def _validate_row(setting, recommended=True, variant="with_stocks"):
    model, method, alpha = setting.split("|")
    params = {"model": model, "method": method, "alpha": float(alpha), "upper_tol": U,
              "variant": variant}
    metrics = {"validate_runs": 1, "recommended": recommended}
    line = ExperimentLog.format_row(
        "alloc", "us", "alloc", rec_mod.alloc_rule_id(setting, U), params, "alloc_validate",
        (VALID[0].isoformat(), VALID[1].isoformat()), metrics)
    ExperimentLog(pipeline.experiments_path()).append_lines([line])


def test_register_notice_names_what_can_never_be_added(tmp_path, monkeypatch):
    """A passed, B recommended but never verified, R verified and failed, one setting not
    recommended: only B is listed as lacking a final row."""
    research = _setup(tmp_path, monkeypatch, settings=(A,))
    _finals(R, passed=False)
    for s in (A, B, R):
        _validate_row(s)
    _validate_row("garch|time|0.90", recommended=False)
    _validate_row("har|time|0.90", variant="etf_only")
    registry = SealRegistry(pipeline.seal_path())
    registry.open("alloc", "us", rec_mod.alloc_rule_id(A, U))
    registry.open("alloc", "us", "alloc:oldcycle", cycle=2)
    registry.open("swing", "us", "swing:other")
    seal = pipeline.seal_path().read_bytes()
    out = alloc_forward.register("us")
    text = "\n".join(out["notice"])
    assert "registering 1 setting" in text
    assert "alloc tickets opened in cycle 1: 1 of 3" in text
    assert f"no `final` row: {B}" in text and "never be added" in text
    for other in (R, "garch|time|0.90", "har|time|0.90"):
        assert other not in text
    assert [s["setting"] for s in out["settings"]] == [A]
    assert "notice" not in _record(research)
    assert pipeline.seal_path().read_bytes() == seal


def test_cli_register_prints_the_notice(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, settings=(A,))
    _validate_row(A)
    _validate_row(B)
    r = CliRunner().invoke(app, ["alloc", "forward", "register", "--market", "us"])
    assert r.exit_code == 0, (r.output, r.exception)
    for text in ("registering 1 setting", "cycle 1: 0 of 3", f"no `final` row: {B}",
                 "never be added", "3,623.19 USD"):
        assert text in r.output, text


def test_register_notice_without_a_missing_recommendation(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, settings=(A,))
    _validate_row(A)
    text = "\n".join(alloc_forward.register("us")["notice"])
    assert "no `final` row: none" in text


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


def _shared_cache() -> dict:
    """The shared dividend cache (not the forward-only subdirectory): name -> (bytes, mtime)."""
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(dv.cache_dir().glob("*.parquet"))}


def _divs(**by_date) -> pd.Series:
    return pd.Series(list(by_date.values()),
                     index=pd.DatetimeIndex([d[1:].replace("_", "-") for d in by_date]),
                     dtype=float)


def test_forward_never_writes_the_shared_cache_and_appends_new_dividends(tmp_path,
                                                                       monkeypatch):
    """Register (regime h) and run: a distribution paid after the cache was written reaches
    the forward returns through the forward-only cache; the shared cache (validate / verify
    input) is untouched, also for symbols it lacks."""
    _setup(tmp_path, monkeypatch, settings=(R,))
    old = _divs(d2016_06_15=0.5)
    monkeypatch.setattr(dv, "_fetch_dividends", lambda s: old)
    dv.load_dividends(["SPY", "BIL"])                       # the stale shared cache
    before = _shared_cache()
    assert set(before) == {"SPY.parquet", "BIL.parquet"}
    new = _divs(d2016_06_15=0.5, d2017_07_12=5.0)

    def fetch(sym):
        if sym == "BIL":
            raise RuntimeError("no network")
        return new if sym == "SPY" else old
    monkeypatch.setattr(dv, "_fetch_dividends", fetch)
    alloc_forward.register("us")
    assert _shared_cache() == before
    _extend("2017-07-21")
    out = alloc_forward.run("us")
    assert _shared_cache() == before
    forward_cache = dv.cache_dir() / "forward"
    got = pd.read_parquet(forward_cache / "SPY.parquet")["dividend"]
    assert list(got) == [0.5, 5.0]
    assert (forward_cache / "QQQ.parquet").exists()
    assert "BIL" in out["missing_dividends"]
    close = store.load_daily("us", "SPY")["close"]
    day = pd.Timestamp("2017-07-12")
    assert out["spy_equity"].pct_change()[day] == pytest.approx(
        close.pct_change()[day] + 5.0 / close.shift(1)[day])


def test_forward_dividends_never_change_cached_history(tmp_path, monkeypatch):
    """Only ex-dates after the last cached one are appended: restated, removed or back-dated
    entries of a refetch are ignored, and a failed / empty one keeps the cache."""
    monkeypatch.setenv("AUTOTRADE_ALLOC_CACHE", str(tmp_path / "cache"))
    cached = _divs(d2016_03_15=1.0, d2016_06_15=2.0)
    monkeypatch.setattr(dv, "_fetch_dividends", lambda sym: cached)
    dv.reset_missing()
    dv.load_dividends(["X"])
    shared = _shared_cache()
    restated = _divs(d2016_01_15=9.0, d2016_06_15=7.0, d2016_09_15=3.0)
    monkeypatch.setattr(dv, "_fetch_dividends", lambda sym: restated)
    want = _divs(d2016_03_15=1.0, d2016_06_15=2.0, d2016_09_15=3.0)

    def check():
        got = dv.load_forward_dividends(["X"])["X"]
        pd.testing.assert_series_equal(got, want, check_names=False, check_index_type=False,
                                       check_freq=False)
    check()
    # the appended entry is cached history now: a later restatement changes nothing
    monkeypatch.setattr(dv, "_fetch_dividends",
                        lambda sym: _divs(d2016_09_15=8.0, d2016_08_15=4.0))
    check()
    assert dv.missing_dividends() == []
    monkeypatch.setattr(dv, "_fetch_dividends", lambda sym: pd.Series(dtype=float))
    check()
    assert dv.missing_dividends() == ["X"]

    def boom(sym):
        raise RuntimeError("no network")
    dv.reset_missing()
    monkeypatch.setattr(dv, "_fetch_dividends", boom)
    check()
    assert dv.missing_dividends() == ["X"]
    assert dv.load_forward_dividends(["Y"])["Y"].empty and "Y" in dv.missing_dividends()
    monkeypatch.setattr(dv, "_fetch_dividends", lambda sym: cached)
    assert list(dv.load_forward_dividends(["Y"])["Y"]) == [1.0, 2.0]    # new symbol
    assert _shared_cache() == shared
    assert dv.missing_dividends() == ["X"]


# ---------------------------------------------------------------- pooled-model symbol order
P_SETTINGS = ("qlgbm|rolling|0.90", "lgbm|rolling|0.90")
NEWCOMER = "A00"                       # sorts first; joins the top list in 2017 Q4


def _quiet(msg):
    pass


def _pooled_store(root: Path, mp: pytest.MonkeyPatch) -> str:
    """Register-ready pooled settings on a store extended to 2017-10-20 in which NEWCOMER
    (no volume before July) and one sealed-window warm-up-only pool member enter the top
    list in Q4. -> that returning member."""
    _setup(root, mp, settings=P_SETTINGS)
    _extend("2017-10-20")
    df = store.load_daily("us", "S01")[["open", "high", "low", "close", "volume"]].copy()
    df["volume"] = np.where(df.index < "2017-07-01", 1.0, 1e12)
    store.save_daily("us", NEWCOMER, df)
    meta = store.load_meta("us")
    row = meta.loc[["S01"]].rename(index={"S01": NEWCOMER})
    store.save_meta("us", pd.concat([meta, row]).rename_axis("symbol"))
    sealed = alloc_run._prepare("us", CFG, SEALED[0], SEALED[1], "sealed", _quiet,
                                models=("hv",))
    extras = [s for s in sealed["pool_since"] if s not in sealed["ever"]]
    assert len(extras) >= 2 and NEWCOMER not in sealed["pool_since"]
    back = extras[0]
    df = store.load_daily("us", back)[["open", "high", "low", "close", "volume"]].copy()
    df.loc[(df.index >= "2017-07-01") & (df.index < "2017-10-01"), "volume"] *= 1000
    store.save_daily("us", back, df)
    return back


def _spy_walk_forward(mp) -> list:
    seen = []
    real = alloc_run.walk_forward

    def spy(r, *a, **k):
        out = real(r, *a, **k)
        seen.append({"symbols": list(r.columns), "pool_since": k["pool_since"], "fc": out})
        return out
    mp.setattr(alloc_run, "walk_forward", spy)
    return seen


def _same_rows(base: pd.DataFrame, other: pd.DataFrame):
    keys, cols = ["anchor", "symbol", "model"], ["point", "q90", "q95", "fallback"]
    a = base.set_index(keys)[cols]
    assert len(a) and not a["fallback"].all()
    pd.testing.assert_frame_equal(other.set_index(keys).loc[a.index, cols], a,
                                  check_exact=True)


def test_forward_forecasts_match_verify_and_stay_stable(tmp_path, monkeypatch):
    """The bagged pooled fits depend on the training rows' order. Forward keeps the sealed
    run's symbol order and appends later newcomers: its forecasts over the sealed window
    equal the verify path's, and a later universe change never alters past forecasts."""
    back = _pooled_store(tmp_path, monkeypatch)
    seen = _spy_walk_forward(monkeypatch)
    frozen = alloc_run.frozen_choices("us", CFG, TRAIN, P_SETTINGS)
    ids = [x for s in P_SETTINGS for x in (s, s.replace("rolling", "none"))]
    alloc_run.evaluate_window("us", CFG, TRAIN, SEALED[0], SEALED[1], U, ids, frozen,
                              label="sealed")                       # verify's evaluation
    verify = seen.pop()
    rec = alloc_forward.register("us")
    assert rec["symbol_order"] == verify["symbols"]

    out = {}
    for end in ("2017-09-15", "2017-10-20"):
        monkeypatch.setattr(alloc_forward, "_last_bar",
                            lambda market, cfg, end=end: pd.Timestamp(end))
        alloc_forward.run("us")
        out[end] = seen.pop()
    for fwd in out.values():
        assert fwd["symbols"][:len(verify["symbols"])] == verify["symbols"]
        _same_rows(verify["fc"], fwd["fc"])                      # = the sealed run
    first, later = out["2017-09-15"], out["2017-10-20"]
    assert NEWCOMER not in first["symbols"]
    assert later["symbols"] == first["symbols"] + [NEWCOMER]
    assert pd.Timestamp(later["pool_since"][NEWCOMER]) == pd.Timestamp("2017-10-02")
    q4 = later["fc"][(later["fc"]["symbol"] == back)
                     & (later["fc"]["anchor"] >= "2017-10-01")]
    assert len(q4)
    _same_rows(first["fc"], later["fc"])                         # past refits unchanged


def test_cli_register(tmp_path, monkeypatch):
    research = _setup(tmp_path, monkeypatch)
    r = CliRunner().invoke(app, ["alloc", "forward", "register", "--market", "us"])
    assert r.exit_code == 0, (r.output, r.exception)
    assert A in r.output and START.isoformat() in r.output
    assert (research / "forward-alloc-us.json").exists()
    r = CliRunner().invoke(app, ["alloc", "forward", "register", "--market", "us"])
    assert r.exit_code == 1 and "already registered" in r.output
