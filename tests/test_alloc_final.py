"""`lab alloc verify --final` (alloc.final.verify_final) on a synthetic store with a
synthetic alloc period record and a synthetic prior alloc validate log."""
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from autotrade import pipeline
from autotrade.alloc import final as alloc_final
from autotrade.alloc import record as rec_mod
from autotrade.alloc import run as alloc_run
from autotrade.alloc.metrics import passes
from autotrade.cli import app
from autotrade.data import store
from autotrade.validate import periods as period_store
from autotrade.validate.experiments import ExperimentLog
from autotrade.validate.seal import SealLimitError, SealRegistry, SealReuseError
from tests.test_alloc_run import CFG, SEALED, TRAIN, VALID, _listing
from tests.test_alloc_validate import U, _env, _set_upper_tol

# 4 synthetic recommendations (a real run recommends at most 3; the 4th exercises the
# registry's limit); cheap models only. C is a regime setting (train-frozen h).
A, B, C, D = "hv|rolling|0.90", "ewma|time|0.95", "har|regime|0.90", "hv|time|0.90"
NOT_REC = "garch|rolling|0.90"


def _validate_rows(market="us", period=VALID, upper_tol=U, runs=1,
                   recommended=(A, B, C, D), extra=(NOT_REC,)):
    lines = []
    for sid in list(recommended) + list(extra):
        model, method, alpha = sid.split("|")
        for variant in ("with_stocks", "etf_only"):
            params = {"model": model, "method": method, "alpha": float(alpha),
                      "upper_tol": float(upper_tol), "variant": variant}
            metrics = {"sharpe": 1.0, "validate_runs": runs,
                       "recommended": sid in recommended and variant == "with_stocks"}
            lines.append(ExperimentLog.format_row(
                "alloc", market, "alloc", rec_mod.alloc_rule_id(sid, upper_tol), params,
                "alloc_validate", (str(period[0]), str(period[1])), metrics))
    rec_mod.append_lines(lines)


def _store(root: Path, mp, runs=1, **kw) -> Path:
    """Synthetic store + alloc record (validate_runs = runs) + validate log rows."""
    research = _env(root, mp)
    rec_mod.alloc_record("us", create=True)
    for _ in range(runs):
        rec_mod.bump_validate_runs("us")
    _validate_rows(runs=runs, **kw)
    return research


def _final_rows():
    rows = ExperimentLog(pipeline.experiments_path()).rows("alloc", "us")
    return rows[rows["stage"] == "final"]


def _registry():
    return SealRegistry(pipeline.seal_path())


@pytest.fixture(scope="module")
def finals(tmp_path_factory):
    """verify A (direct), A again (reuse), B via the CLI, C (regime), D (4th -> limit).
    Every load_panel call is recorded with the number of seal tickets at that moment."""
    root = tmp_path_factory.mktemp("alloc-final")
    with pytest.MonkeyPatch.context() as mp:
        research = _store(root, mp)
        loads, bt = [], []
        real_lp, real_bt = alloc_run.load_panel, alloc_run.run_backtest

        def spy_lp(market, symbols, start, end):
            loads.append((pd.Timestamp(end), len(_registry().tickets("alloc", "us"))))
            return real_lp(market, symbols, start, end)

        def spy_bt(weights, panel, r_total, cm, start, end, **k):
            bt.append((sorted(weights), pd.Timestamp(start), pd.Timestamp(end),
                       pd.Timestamp(r_total.index.max()), pd.Timestamp(panel.close.index.max())))
            return real_bt(weights, panel, r_total, cm, start, end, **k)
        mp.setattr(alloc_run, "load_panel", spy_lp)
        mp.setattr(alloc_run, "run_backtest", spy_bt)

        out_a = alloc_final.verify_final("us", A)
        loads_a, bt_a = list(loads), list(bt)
        reg_after_a = pipeline.seal_path().read_text()
        rows_after_a = _final_rows()
        with pytest.raises(SealReuseError):
            alloc_final.verify_final("us", A)
        reg_after_reuse = pipeline.seal_path().read_text()
        rows_after_reuse = _final_rows()

        got, real_vf = [], alloc_final.verify_final

        def keep(*a, **k):
            got.append(real_vf(*a, **k))
            return got[-1]
        mp.setattr(alloc_final, "verify_final", keep)
        cli = CliRunner().invoke(app, ["alloc", "verify", "--final", "--market", "us",
                                       "--setting", B, "--i-confirm-opening-the-seal"])
        mp.setattr(alloc_final, "verify_final", real_vf)
        out_c = alloc_final.verify_final("us", C)
        before_d = _listing(research)
        with pytest.raises(SealLimitError):
            alloc_final.verify_final("us", D)
        after_d = _listing(research)
        frozen_all, _ = alloc_run._frozen_regime_h("us", CFG, *TRAIN, lambda m: None)
        prices = {}
        for sym in store.stored_symbols("us"):
            df = store.load_daily("us", sym)
            if df is not None:
                prices[sym] = df
        rows, tickets = _final_rows(), _registry().tickets("alloc", "us")
    return {"out_a": out_a, "loads_a": loads_a, "bt_a": bt_a, "reg_after_a": reg_after_a,
            "rows_after_a": rows_after_a, "reg_after_reuse": reg_after_reuse,
            "rows_after_reuse": rows_after_reuse, "cli": cli, "out_b": got[0] if got else None,
            "out_c": out_c, "before_d": before_d, "after_d": after_d, "research": research,
            "rows": rows, "tickets": tickets,
            "frozen_all": frozen_all, "prices": prices}


def test_opens_one_ticket_then_reads_sealed_data(finals):
    out = finals["out_a"]
    reg = json.loads(finals["reg_after_a"])["tickets"]
    assert len(reg) == 1
    t = reg[0]
    assert t["pocket"] == "alloc" and t["market"] == "us"
    assert t["rule_id"] == out["rule_id"] == rec_mod.alloc_rule_id(A, U)
    assert (t["sealed_start"], t["sealed_end"]) == (SEALED[0].isoformat(),
                                                    SEALED[1].isoformat())
    assert t["data_cutoff"] == SEALED[1].isoformat() and t["n_symbols"] > 0
    assert out["ticket"].opened_at == t["opened_at"]
    s1, v1 = pd.Timestamp(SEALED[1]), pd.Timestamp(VALID[1])
    loads = finals["loads_a"]
    assert loads and all(end <= s1 for end, _ in loads)            # never past the sealed end
    sealed_loads = [(end, n) for end, n in loads if end > v1]
    assert sealed_loads and all(n == 1 for _, n in sealed_loads)   # only after the ticket
    assert out["tickets_remaining"] == 2


def test_evaluates_the_sealed_window_only(finals):
    s0, s1 = pd.Timestamp(SEALED[0]), pd.Timestamp(SEALED[1])
    assert finals["bt_a"]
    for keys, start, end, rmax, pmax in finals["bt_a"]:
        assert (start, end) == (s0, s1)
        assert all(s0 <= k <= s1 for k in keys)
        assert rmax <= s1 and pmax <= s1


def test_alloc_table_setting_twin_baselines(finals):
    out = finals["out_a"]
    al = out["alloc"]
    assert out["twin"] == "hv|none|0.90"
    assert len(al) == 10                                  # (setting, twin, 3 baselines) x 2
    assert set(al["setting"]) == {A, "hv|none|0.90", "spy", "6040", "equal"}
    assert set(al["variant"]) == {"with_stocks", "etf_only"}
    for v in ("with_stocks", "etf_only"):
        row = al[(al["setting"] == A) & (al["variant"] == v)].iloc[0]
        spy = al[(al["setting"] == "spy") & (al["variant"] == v)].iloc[0]
        raw = al[(al["setting"] == "hv|none|0.90") & (al["variant"] == v)].iloc[0]
        cols = ["exceed_rate", "cvar95", "mdd", "sharpe"]
        want = passes({k: float(row[k]) for k in cols}, {k: float(spy[k]) for k in cols},
                      {k: float(raw[k]) for k in cols}, 0.90)
        for k, val in want.items():
            assert row[f"pass_{k}"] == val, (v, k)
    ws = al[(al["setting"] == A) & (al["variant"] == "with_stocks")].iloc[0]
    assert out["passed"] is (ws["pass_all"] is True)


def test_regime_setting_uses_train_frozen_h(finals):
    out = finals["out_c"]
    assert set(out["regime"]) == {C}
    for v, d in out["regime"][C].items():
        assert d["h"] == finals["frozen_all"][C][v], v      # = validate's (all models) choice


def test_log_rows_final(finals):
    rows = finals["rows"]
    assert len(finals["rows_after_a"]) == 2
    assert len(rows) == 6                                   # A, B, C x 2 variants
    for sid, out in (("A", finals["out_a"]), ("B", finals["out_b"]), ("C", finals["out_c"])):
        mine = rows[rows["rule_id"] == out["rule_id"]]
        assert len(mine) == 2, sid
        assert sorted(p["variant"] for p in mine["params"]) == ["etf_only", "with_stocks"]
        for p, m, fam, per in zip(mine["params"], mine["metrics"], mine["family"],
                                  mine["period"]):
            assert fam == "alloc" and per == [SEALED[0].isoformat(), SEALED[1].isoformat()]
            assert p["upper_tol"] == U
            assert m["passed"] is out["passed"] and isinstance(m["passed"], bool)
            assert m["ticket_opened_at"] == out["ticket"].opened_at
            assert m["decision_variant"] == "with_stocks"
            assert "pbo" not in m and "recommended" not in m
            for k in ("sharpe", "exceed_rate", "cvar95", "mdd", "cagr", "pass_all",
                      "pass_beats_raw", "coverage", "spy_sharpe", "b6040_mdd",
                      "raw_exceed_rate", "validate_runs", "cycle"):
                assert k in m, k
            row = out["alloc"][(out["alloc"]["setting"] == out["setting"])
                               & (out["alloc"]["variant"] == p["variant"])].iloc[0]
            assert m["sharpe"] == pytest.approx(float(row["sharpe"]), nan_ok=True)
            assert m["pass_all"] == row["pass_all"]
    assert all(m["validate_runs"] == 1 for m in rows["metrics"])


def test_reuse_and_limit_write_nothing(finals):
    assert finals["reg_after_reuse"] == finals["reg_after_a"]
    assert len(finals["rows_after_reuse"]) == len(finals["rows_after_a"])
    assert finals["after_d"] == finals["before_d"]
    tickets = finals["tickets"]
    assert len(tickets) == 3
    assert {t.rule_id for t in tickets} == {rec_mod.alloc_rule_id(s, U) for s in (A, B, C)}


def _numbers(text: str) -> list[str]:
    text = re.sub(r"\d{4}-\d{2}-\d{2}(T[\d:.+]+)?", " ", text)       # dates / timestamps
    return re.findall(r"-?\d+\.\d+", text)


def test_card_metrics_only(finals):
    for key, sid in (("out_a", A), ("out_b", B), ("out_c", C)):
        out = finals[key]
        path = Path(out["card_path"])
        assert path == finals["research"] / "cards" / (
            f"alloc-us-{out['rule_id'].split(':')[1]}.md")
        text = path.read_text(encoding="utf-8")
        assert sid in text and out["rule_id"] in text and out["ticket"].opened_at in text
        assert f"{SEALED[0]} ~ {SEALED[1]}" in text
        assert "생존편향" in text and ("PASS" in text or "FAIL" in text)
        assert "SPY" in text and "60/40" in text and "etf_only" in text
        header = [ln for ln in text.splitlines() if ln.startswith("| row |")]
        assert len(header) == 2
        for h in header:
            cols = {c.strip().lower() for c in h.strip("|").split("|")}
            assert not cols & {"close", "open", "high", "low", "price", "volume"}
        nums = _numbers(text)
        assert nums
        for df in finals["prices"].values():
            vals = df[["open", "high", "low", "close"]].to_numpy(float).ravel()
            vals = vals[np.isfinite(vals)]
            for tok in nums:
                dec = len(tok.split(".")[1])
                assert not np.any(np.round(vals, dec) == float(tok)), tok


def test_cli_verify_happy_path(finals):
    r = finals["cli"]
    assert r.exit_code == 0, (r.output, r.exception)
    out = finals["out_b"]
    assert out is not None and out["setting"] == B
    assert "seal opened" in r.output and out["rule_id"] in r.output
    assert "tickets remaining for alloc/us (cycle 1): 1" in r.output
    assert "verdict" in r.output and str(out["card_path"]) in r.output


# ---------------------------------------------------------------- refusals (no writes)
def _refused(research: Path, setting: str, match: str):
    before = _listing(research)
    with pytest.raises(pipeline.LabError, match=match):
        alloc_final.verify_final("us", setting)
    assert _listing(research) == before
    assert not pipeline.seal_path().exists()


def test_cli_refuses_without_confirm_flag(tmp_path, monkeypatch):
    research = _store(tmp_path, monkeypatch)
    before = _listing(research)
    called = []
    monkeypatch.setattr(alloc_final, "verify_final", lambda *a, **k: called.append(a))
    for args in (["--final", "--market", "us", "--setting", A],
                 ["--market", "us", "--setting", A, "--i-confirm-opening-the-seal"]):
        r = CliRunner().invoke(app, ["alloc", "verify", *args])
        assert r.exit_code == 1, r.output
        assert "error" in r.output
    assert "--i-confirm-opening-the-seal" in CliRunner().invoke(
        app, ["alloc", "verify", "--final", "--market", "us", "--setting", A]).output
    assert not called and _listing(research) == before
    assert not pipeline.seal_path().exists()


def test_refuses_not_recommended(tmp_path, monkeypatch):
    research = _store(tmp_path, monkeypatch)
    _refused(research, NOT_REC, "not recommended")
    _refused(research, "hv|none|0.90", "comparison row")
    _refused(research, "hv|rolling", "model|method|alpha")
    _refused(research, "foo|rolling|0.90", "unknown model")
    _refused(research, "hv|rolling|0.80", "alpha")


def test_refuses_stale_valid_period(tmp_path, monkeypatch):
    old = (VALID[0], pd.Timestamp("2017-02-28").date())
    research = _store(tmp_path, monkeypatch, period=old)
    _refused(research, A, "no `lab alloc validate` run on the current valid period")


def test_refuses_an_older_run(tmp_path, monkeypatch):
    """Run 2 (latest) recommends only B: A (recommended by run 1) is refused."""
    research = _store(tmp_path, monkeypatch)
    rec_mod.bump_validate_runs("us")
    _validate_rows(runs=2, recommended=(B,), extra=(A,))
    _refused(research, A, "not recommended by the latest")


def test_refuses_missing_latest_run_rows(tmp_path, monkeypatch):
    research = _store(tmp_path, monkeypatch)
    rec_mod.bump_validate_runs("us")                 # a run whose rows never got logged
    _refused(research, A, "latest run's rows are missing")


def test_refuses_upper_tol_mismatch(tmp_path, monkeypatch):
    research = _store(tmp_path, monkeypatch)
    _set_upper_tol(tmp_path, 1.5)
    _refused(research, A, "upper_tol changed since validate")
    _set_upper_tol(tmp_path, None)
    _refused(research, A, "upper_tol is not set")


def test_refuses_without_alloc_record(tmp_path, monkeypatch):
    research = _env(tmp_path, monkeypatch)
    _validate_rows()
    _refused(research, A, "no alloc period record")


def test_refuses_data_cutoff_before_sealed_end(tmp_path, monkeypatch):
    research = _store(tmp_path, monkeypatch)
    path = pipeline.periods_path("alloc", "us")
    rec = period_store.load_record(path)
    period_store.save_record(path, replace(rec, data_cutoff=pd.Timestamp(
        "2017-05-31").date()))
    _refused(research, A, "data cutoff")


# ---------------------------------------------------------------- crash after the opening
def test_crash_after_open_keeps_ticket_writes_no_rows(tmp_path, monkeypatch):
    research = _store(tmp_path, monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("backtest exploded")
    monkeypatch.setattr(alloc_run, "run_backtest", boom)
    with pytest.raises(alloc_final.SealOpenedError, match="seal WAS opened") as e:
        alloc_final.verify_final("us", A)
    assert "no final log row was written" in str(e.value) and "backtest exploded" in str(e.value)
    tickets = _registry().tickets("alloc", "us")
    assert [t.rule_id for t in tickets] == [rec_mod.alloc_rule_id(A, U)]
    assert _final_rows().empty
    assert not (research / "cards").exists()
    # the CLI says so too (another setting; one more ticket used)
    r = CliRunner().invoke(app, ["alloc", "verify", "--final", "--market", "us", "--setting",
                                 B, "--i-confirm-opening-the-seal"])
    assert r.exit_code == 1 and "seal WAS opened" in r.output
    assert "no final log row was written" in r.output
    assert len(_registry().tickets("alloc", "us")) == 2 and _final_rows().empty


def test_crash_serializing_writes_no_rows(tmp_path, monkeypatch):
    research = _store(tmp_path, monkeypatch)
    real = alloc_final._final_rows

    def bad(*a, **k):
        df = real(*a, **k)
        df["sharpe"] = df["sharpe"].astype(object)
        df.loc[df.index[-1], "sharpe"] = object()
        return df
    monkeypatch.setattr(alloc_final, "_final_rows", bad)
    with pytest.raises(alloc_final.SealOpenedError, match="not JSON serializable"):
        alloc_final.verify_final("us", A)
    assert len(_registry().tickets("alloc", "us")) == 1
    assert _final_rows().empty and not (research / "cards").exists()


def test_setting_parse_canonical():
    assert alloc_final.parse_setting("qlgbm|rolling|0.9", CFG.alphas)[3] == "qlgbm|rolling|0.90"
    assert alloc_final.parse_setting(" har|regime|0.95 ", CFG.alphas)[3] == "har|regime|0.95"
    assert math.isclose(alloc_final.parse_setting(A, CFG.alphas)[2], 0.90)


def test_model_subset_walk_forward_matches_all_models(tmp_path, monkeypatch):
    """verify --final runs the walk-forward with only the setting's model; its rows must be
    exactly validate's (all six models), pooled LightGBM models included."""
    _env(tmp_path, monkeypatch)
    say = lambda m: None                                              # noqa: E731
    full = alloc_run._prepare("us", CFG, TRAIN[0], TRAIN[1], "train", say)["fc"]
    for model in ("qlgbm", "lgbm", "garch", "har"):
        one = alloc_run._prepare("us", CFG, TRAIN[0], TRAIN[1], "train", say,
                                 models=(model,))["fc"]
        want = full[full["model"] == model].reset_index(drop=True)
        assert len(want) > 0, model
        pd.testing.assert_frame_equal(one.reset_index(drop=True), want, obj=model)
