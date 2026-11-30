"""Validate run (alloc.run.validate_run) and `lab alloc validate` on a synthetic store."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from autotrade import pipeline
from autotrade.alloc import dividends as dv
from autotrade.alloc import record as rec_mod
from autotrade.alloc import run as alloc_run
from autotrade.alloc.calibrate import CALIBRATIONS
from autotrade.alloc.models import MODELS
from autotrade.alloc.targets import label_end, purge, weekly_anchors
from autotrade.cli import app
from autotrade.validate.experiments import ExperimentLog
from tests.test_alloc_run import (CFG, NO_DIVS, STOCKS, TRAIN, VALID, _listing,
                                  _write_env)

U = 1.25
N_SETTINGS = len(MODELS) * len(CALIBRATIONS) * len(CFG.alphas)        # 48


def _set_upper_tol(root: Path, value) -> None:
    f = root / "config" / "alloc" / "us.yaml"
    d = yaml.safe_load(f.read_text())
    d["upper_tol"] = value
    f.write_text(yaml.safe_dump(d))


def _env(root: Path, mp: pytest.MonkeyPatch, upper_tol=U) -> Path:
    research = _write_env(root, mp)
    _set_upper_tol(root, upper_tol)
    return research


def _log_rows():
    rows = ExperimentLog(pipeline.experiments_path()).rows("alloc", "us")
    return rows[rows["stage"] == "alloc_validate"]


def _valid_anchors():
    idx = pd.bdate_range("2014-12-01", "2017-06-30")
    idx = idx[idx <= pd.Timestamp(VALID[1])]
    a = purge(weekly_anchors(idx), idx, VALID[1], CFG.horizon)
    return a[a >= pd.Timestamp(VALID[0])]


@pytest.fixture(scope="module")
def validated(tmp_path_factory):
    """Run 1: validate_run with spies; one stock's dividend fetch fails in the frozen-train
    stage only. Run 2: `lab alloc validate` (CLI) with the PBO stubbed to 0.3 (the ~13 valid
    weeks are too few for a real one), so recommendations reach the log. Run 3: crashes at
    the last step before any write (an unserializable log metric). Plus a train_run on the
    same store for comparison."""
    root = tmp_path_factory.mktemp("alloc-validate")
    with pytest.MonkeyPatch.context() as mp:
        research = _env(root, mp)
        ends, fm_calls, bt_calls, pbo_calls, flaky = [], [], [], [], []
        real_lp, real_fm, real_bt = (alloc_run.load_panel, alloc_run.forecast_metrics,
                                     alloc_run.run_backtest)
        real_pbo, real_fetch = alloc_run._variant_pbo, dv._fetch_dividends

        def flaky_fetch(sym):           # the first plain stock fails once (frozen stage)
            if not flaky and sym in STOCKS and sym != NO_DIVS:
                flaky.append(sym)
                raise RuntimeError("transient failure")
            return real_fetch(sym)

        def spy_pbo(returns, anchors, calendar):
            pbo_calls.append((returns, anchors, calendar))
            return real_pbo(returns, anchors, calendar)

        def spy_lp(market, symbols, start, end):
            ends.append(pd.Timestamp(end))
            return real_lp(market, symbols, start, end)

        def spy_fm(cal, alpha, hv):
            fm_calls.append(cal[["anchor"]].copy())
            return real_fm(cal, alpha, hv)

        def spy_bt(weights, panel, r_total, cm, start, end, **k):
            bt_calls.append((sorted(weights), pd.Timestamp(start), pd.Timestamp(end),
                             pd.Timestamp(r_total.index.max())))
            return real_bt(weights, panel, r_total, cm, start, end, **k)
        mp.setattr(alloc_run, "load_panel", spy_lp)
        mp.setattr(alloc_run, "forecast_metrics", spy_fm)
        mp.setattr(alloc_run, "run_backtest", spy_bt)
        mp.setattr(alloc_run, "_variant_pbo", spy_pbo)
        mp.setattr(dv, "_fetch_dividends", flaky_fetch)

        before = _listing(research)
        out1 = alloc_run.validate_run("us")
        rec1 = rec_mod.alloc_record("us")
        rows1 = _log_rows()
        n_ends1, n_fm1, n_bt1 = len(ends), len(fm_calls), len(bt_calls)
        mp.setattr(dv, "_fetch_dividends", real_fetch)
        mp.setattr(alloc_run, "_variant_pbo", lambda returns, anchors, calendar: 0.3)

        got = []
        real_vr = alloc_run.validate_run

        def keep(*a, **k):
            got.append(real_vr(*a, **k))
            return got[-1]
        mp.setattr(alloc_run, "validate_run", keep)
        cli = CliRunner().invoke(app, ["alloc", "validate", "--market", "us"])
        mp.setattr(alloc_run, "validate_run", real_vr)
        mp.setattr(alloc_run, "_variant_pbo", real_pbo)
        rec2 = rec_mod.alloc_record("us")
        rows2 = _log_rows()

        train = alloc_run.train_run("us")

        real_lf = alloc_run._log_frame

        def bad_frame(*a, **k):         # the LAST of the 96 rows cannot be serialized
            df = real_lf(*a, **k)
            df["sharpe"] = df["sharpe"].astype(object)
            df.loc[df.index[-1], "sharpe"] = object()
            return df
        mp.setattr(alloc_run, "_log_frame", bad_frame)
        with pytest.raises(TypeError, match="not JSON serializable"):
            alloc_run.validate_run("us")
        rec3 = rec_mod.alloc_record("us")
        rows3 = _log_rows()
    return {"out1": out1, "rec1": rec1, "rows1": rows1, "cli": cli,
            "out2": got[0] if got else None, "rec2": rec2, "rows2": rows2, "rec3": rec3,
            "rows3": rows3, "before": before, "ends": ends[:n_ends1],
            "fm_calls": fm_calls[:n_fm1], "bt_calls": bt_calls[:n_bt1], "train": train,
            "pbo_calls": pbo_calls, "flaky": flaky}


def test_validate_refuses_without_upper_tol(tmp_path, monkeypatch):
    research = _env(tmp_path, monkeypatch, upper_tol=None)
    before = _listing(research)
    with pytest.raises(pipeline.LabError, match="upper_tol"):
        alloc_run.validate_run("us")
    assert _listing(research) == before


def test_validate_shapes(validated):
    out = validated["out1"]
    fc, al = out["forecast"], out["alloc"]
    assert len(fc) == N_SETTINGS and fc["setting"].is_unique
    assert len(al) == N_SETTINGS * 2 + 3 * 2
    assert out["train"] == TRAIN and out["valid"] == VALID
    assert out["upper_tol"] == U and out["validate_runs"] == 1
    assert set(out["pbo"]) == {"with_stocks", "etf_only"}
    for v, p in out["pbo"].items():
        assert math.isnan(p), v                       # ~13 valid weeks < 32: not computed
        cand = al[(al["variant"] == v) & al["candidate"]]
        assert len(cand) == 36 and cand["pbo"].isna().all()
    assert al["pbo"].isna().all()
    assert out["recommended"] == []                   # NaN PBO -> nothing recommended
    reg = fc[fc["method"] == "regime"]
    assert set(out["regime"]) == set(reg["setting"])
    for sid, by_v in out["regime"].items():
        assert set(by_v) == {"with_stocks", "etf_only"}
        for v in by_v.values():
            assert v["h"] in (0.5, 1.0, 2.0)


def test_validate_never_reads_past_valid_end(validated):
    v1 = pd.Timestamp(VALID[1])
    assert validated["ends"] and all(e <= v1 for e in validated["ends"])
    assert pd.Timestamp(TRAIN[1]) in validated["ends"]          # the train-frozen pass
    assert all(rmax <= v1 for *_, rmax in validated["bt_calls"])
    assert validated["out1"]["last_anchor_label_end"] <= v1


def test_validate_metrics_only_valid_anchors(validated):
    v0, v1 = pd.Timestamp(VALID[0]), pd.Timestamp(VALID[1])
    va = _valid_anchors()
    out = validated["out1"]
    assert out["n_anchors"] == len(va) and out["n_anchors"] >= 10
    assert validated["fm_calls"]
    for cal in validated["fm_calls"]:
        if len(cal):
            assert cal["anchor"].min() >= va.min() and cal["anchor"].max() <= va.max()
    assert validated["bt_calls"]
    for keys, start, end, _ in validated["bt_calls"]:
        assert (start, end) == (v0, v1)
        assert all(v0 <= k <= v1 for k in keys)


def test_validate_regime_h_is_train_runs(validated):
    """The frozen h of every regime setting and variant is exactly train_run's choice."""
    out, train = validated["out1"], validated["train"]
    for sid, by_v in out["regime"].items():
        for v, info in by_v.items():
            assert info["h"] == train["regime"][sid]["regime_h"][v], (sid, v)
    fc = out["forecast"].set_index("setting")
    for sid, by_v in out["regime"].items():
        assert fc.loc[sid, "regime_h"] == by_v["with_stocks"]["h"]
        assert fc.loc[sid, "etf_regime_h"] == by_v["etf_only"]["h"]


def test_validate_uses_train_frozen_regime(validated, tmp_path, monkeypatch):
    """Perturbing every label realized after the train end changes valid results but leaves
    each variant's h and z statistics unchanged."""
    _env(tmp_path, monkeypatch)
    t1 = pd.Timestamp(TRAIN[1])
    real = alloc_run.forward_rv

    def perturbed(r, anchors, h=5):
        y = real(r, anchors, h)
        le = label_end(pd.DatetimeIndex(r.index), y.index, h)
        late = (le > t1).to_numpy()
        y.loc[late] = y.loc[late] * np.where(np.arange(late.sum()) % 2, 2.5, 0.3)[:, None]
        return y
    monkeypatch.setattr(alloc_run, "forward_rv", perturbed)
    out = alloc_run.validate_run("us")
    base = validated["out1"]
    assert set(out["regime"]) == set(base["regime"])
    for sid, by_v in base["regime"].items():
        for v, info in by_v.items():
            got = out["regime"][sid][v]
            assert got["h"] == info["h"], (sid, v)
            for k in ("mean", "std"):                      # NaN-aware equality
                pd.testing.assert_frame_equal(pd.DataFrame(got["stats"][k]),
                                              pd.DataFrame(info["stats"][k]))
    a = base["forecast"].set_index("setting")["coverage"]
    b = out["forecast"].set_index("setting")["coverage"]
    assert not np.allclose(a.to_numpy(), b.to_numpy())             # the perturbation bit


def test_validate_writes_record_and_log_once(validated):
    rec1, rec2, rows1, rows2 = (validated[k] for k in ("rec1", "rec2", "rows1", "rows2"))
    assert rec1.pocket == "alloc" and rec1.validate_runs == 1
    assert rec2.validate_runs == 2
    assert rec1.periods == rec2.periods and rec1.periods.train == TRAIN
    assert rec1.periods.valid == VALID and rec1.created_at == rec2.created_at
    assert len(rows1) == 96 and len(rows2) == 192
    out = validated["out1"]
    r = rows1.iloc[0]
    assert r["family"] == "alloc" and r["period"] == [str(VALID[0]), str(VALID[1])]
    assert set(r["params"]) == {"model", "method", "alpha", "upper_tol", "variant"}
    assert r["params"]["upper_tol"] == U
    sids = {rec_mod.alloc_rule_id(s, U) for s in out["forecast"]["setting"]}
    assert set(rows1["rule_id"]) == sids
    for m in rows1["metrics"]:
        assert {"sharpe", "exceed_rate", "coverage", "mean_width", "pbo", "recommended",
                "validate_runs", "pass_all", "check_bind_share"} <= set(m)
        assert m["validate_runs"] == 1
    assert all(m["validate_runs"] == 2 for m in rows2["metrics"].iloc[96:])
    assert not any(m["recommended"] for m in rows1["metrics"])      # PBO NaN in run 1
    out2 = validated["out2"]
    assert out2["pbo"] == {"with_stocks": 0.3, "etf_only": 0.3}
    al2 = out2["alloc"]
    want_rec = al2[(al2["variant"] == "with_stocks") & al2["candidate"]
                   & al2["pass_all"].map(lambda v: v is True)]
    want_rec = want_rec.sort_values("sharpe", ascending=False, kind="stable")
    assert out2["recommended"] == list(want_rec["setting"].head(3))
    rec = [(p["model"], p["method"], p["alpha"], p["variant"])
           for p, m in zip(rows2["params"].iloc[96:], rows2["metrics"].iloc[96:])
           if m["recommended"]]
    want = [tuple(s.split("|")[:2]) + (float(s.split("|")[2]), "with_stocks")
            for s in out2["recommended"]]
    assert sorted(rec) == sorted(want)
    assert all(m["pbo"] == 0.3 for m in rows2["metrics"].iloc[96:])
    # each row carries its variant's SPY and 60/40 baseline metrics
    al = out["alloc"]
    for p, m in zip(rows1["params"], rows1["metrics"]):
        for kind, pre in (("spy", "spy_"), ("6040", "b6040_")):
            b = al[(al["setting"] == kind) & (al["variant"] == p["variant"])].iloc[0]
            for k in ("exceed_rate", "cvar95", "mdd", "sharpe", "cagr"):
                assert m[pre + k] == pytest.approx(float(b[k]), nan_ok=True), (pre, k)
    for p, m in zip(rows1["params"], rows1["metrics"]):
        pbo = out["pbo"][p["variant"]]
        assert m["pbo"] == pytest.approx(pbo, nan_ok=True)
        if p["variant"] == "etf_only":
            fc = out["forecast"].set_index("setting")
            sid = alloc_run.setting_id(p["model"], p["method"], p["alpha"])
            assert m["coverage"] == pytest.approx(fc.loc[sid, "etf_coverage"], nan_ok=True)


def test_validate_crash_after_success_writes_nothing(validated):
    """Run 3 fails serializing its last log row: no record bump, not one row appended."""
    assert validated["rec3"] == validated["rec2"]
    assert len(validated["rows3"]) == len(validated["rows2"])


def test_validate_unions_both_stages_dividend_gaps(validated):
    out, (flaky,) = validated["out1"], validated["flaky"]
    assert out["missing_dividends"] == sorted({NO_DIVS, flaky})     # flaky: frozen stage only
    nh = out["no_dividend_history"]
    assert nh == sorted(set(nh)) and "SPY" in nh and flaky in nh    # refetched fine in valid


def test_validate_pbo_uses_weekly_valid_returns(validated):
    """PBO is fed the valid anchors and calendar; the candidates' daily returns compound
    into one return per valid anchor-to-anchor week."""
    calls = validated["pbo_calls"]
    assert len(calls) == 2                               # one per variant
    va = _valid_anchors()
    for returns, anchors, calendar in calls:
        assert len(returns) == 36
        assert list(pd.DatetimeIndex(anchors)) == list(va)
        assert pd.DatetimeIndex(calendar).max() <= pd.Timestamp(VALID[1])
        wk = alloc_run.weekly_returns(returns, anchors, calendar)
        assert len(wk) == len(va) and list(wk.index) == list(va)
        s = next(iter(returns))
        d = returns[s]
        first = d.index[d.index > va[0]][0]
        nxt = d.index[d.index > va[1]][0]
        span = d[(d.index >= first) & (d.index < nxt)]
        assert wk.loc[va[0], s] == pytest.approx(float(np.prod(1 + span) - 1))


def test_validate_crash_writes_nothing(tmp_path, monkeypatch):
    research = _env(tmp_path, monkeypatch)
    before = _listing(research)

    def boom(*a, **k):
        raise RuntimeError("backtest exploded")
    monkeypatch.setattr(alloc_run, "run_backtest", boom)
    with pytest.raises(RuntimeError, match="backtest exploded"):
        alloc_run.validate_run("us")
    assert _listing(research) == before
    assert not pipeline.periods_path("alloc", "us").exists()
    assert not pipeline.experiments_path().exists()


def _alloc_frame(rows):
    df = pd.DataFrame(rows, columns=["setting", "variant", "candidate", "pass_all", "sharpe"])
    df["pass_all"] = df["pass_all"].astype(object)
    return df


def test_validate_recommendation_rules():
    rows = [("a", "with_stocks", True, True, 0.5), ("b", "with_stocks", True, True, 1.5),
            ("c", "with_stocks", True, False, 3.0), ("d", "with_stocks", True, None, 2.5),
            ("e", "with_stocks", True, True, 0.9), ("f", "with_stocks", True, True, 1.2),
            ("g", "etf_only", True, True, 9.0), ("h", "with_stocks", False, True, 8.0),
            ("i", "with_stocks", True, True, float("nan"))]
    al = _alloc_frame(rows)
    al.loc[al["setting"] == "h", "pass_all"] = None
    assert alloc_run._recommend(al, 0.2, 0.5) == ["b", "f", "e"]
    assert alloc_run._recommend(al, 0.5, 0.5) == ["b", "f", "e"]          # <= pbo_max
    assert alloc_run._recommend(al, 0.51, 0.5) == []
    assert alloc_run._recommend(al, float("nan"), 0.5) == []
    assert alloc_run._recommend(al.iloc[[0]], 0.1, 0.5) == ["a"]


def _weekly_fixture(n_weeks, n_cands=5, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2017-01-02", periods=5 * n_weeks + 1)
    anchors = days[4::5][:n_weeks]                        # Fridays; fills on Mondays
    rets = {f"s{i}": pd.Series(rng.normal(0, 0.01, len(days) - 5), index=days[5:])
            for i in range(n_cands)}
    return rets, anchors, days


def test_weekly_returns_compound_anchor_to_anchor():
    rets, anchors, days = _weekly_fixture(4)
    wk = alloc_run.weekly_returns(rets, anchors, days)
    assert list(wk.index) == list(anchors) and list(wk.columns) == list(rets)
    for k, a in enumerate(anchors):
        span = rets["s1"].iloc[5 * k:5 * k + 5]           # Monday after a .. next Friday
        assert span.index[0] > a and (k + 1 == len(anchors) or span.index[-1] <= anchors[k + 1])
        assert wk.loc[a, "s1"] == pytest.approx(float(np.prod(1 + span) - 1))
    # a day missing for one candidate makes that week NaN for it only
    holed = dict(rets, s2=rets["s2"].drop(rets["s2"].index[7]))
    wk2 = alloc_run.weekly_returns(holed, anchors, days)
    assert math.isnan(wk2.loc[anchors[1], "s2"]) and wk2.drop(columns="s2").notna().all().all()
    assert wk2.drop(index=anchors[1]).notna().all().all()


def test_variant_pbo_rules():
    rets, anchors, days = _weekly_fixture(80)
    p = alloc_run._variant_pbo(rets, anchors, days)
    assert 0.0 <= p <= 1.0
    assert p == alloc_run.pbo_cscv(alloc_run.weekly_returns(rets, anchors, days), n_splits=16)
    # a candidate starting later: the weeks it lacks are dropped for every candidate
    late = dict(rets, s0=rets["s0"].iloc[10 * 5:])
    perf = alloc_run.weekly_returns(rets, anchors, days).iloc[10:]
    assert alloc_run._variant_pbo(late, anchors, days) == alloc_run.pbo_cscv(perf, n_splits=16)
    assert math.isnan(alloc_run._variant_pbo({"s0": rets["s0"]}, anchors, days))
    # boundary: 31 weeks -> NaN, 32 weeks -> computed
    r31, a31, d31 = _weekly_fixture(31)
    assert len(alloc_run.weekly_returns(r31, a31, d31)) == 31
    assert math.isnan(alloc_run._variant_pbo(r31, a31, d31))
    r32, a32, d32 = _weekly_fixture(32)
    assert len(alloc_run.weekly_returns(r32, a32, d32)) == 32
    assert 0.0 <= alloc_run._variant_pbo(r32, a32, d32) <= 1.0
    assert alloc_run.MIN_PBO_WEEKS == 32


def test_cli_alloc_validate(validated):
    r = validated["cli"]
    assert r.exit_code == 0, (r.output, r.exception)
    out = validated["out2"]
    assert out is not None and out["validate_runs"] == 2
    assert "valid 2017-01-02 ~ 2017-03-31" in r.output
    assert "upper_tol: 1.25" in r.output
    assert "coverage" in r.output and "exceed_rate" in r.output and "pbo" in r.output
    assert "PBO with_stocks" in r.output and "etf_only" in r.output
    assert "recommended" in r.output
    if not out["recommended"]:
        assert "(none)" in r.output
    assert "validate_runs: 2" in r.output
    assert "alloc verify --final" in r.output and "--i-confirm-opening-the-seal" in r.output


def test_cli_alloc_validate_refuses_without_upper_tol(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch, upper_tol=None)
    r = CliRunner().invoke(app, ["alloc", "validate", "--market", "us"])
    assert r.exit_code == 1 and "upper_tol" in r.output
