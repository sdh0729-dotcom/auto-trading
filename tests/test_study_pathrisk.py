"""Path-risk study helpers: start spread, path-free view, the decision rule and the log."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from autotrade import pipeline
from autotrade.flows import simulate
from autotrade.study import pathrisk
from tests.fixtures import make_panel


class Free:
    def fill_cash(self, symbol, side, qty, price):
        return qty * price


def _daily_scores(panel, days, symbols, seed=0) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([days, symbols], names=["date", "symbol"])
    return pd.Series(rng.random(len(idx)), index=idx)


def test_accounts_keep_the_capital_and_split_it():
    for k, a in pathrisk.ACCOUNTS.items():
        assert a.capital == pathrisk.CAPITAL
        assert a.slots * a.max_per_name == pytest.approx(pathrisk.CAPITAL)
    assert pathrisk.ACCOUNTS["S10c3"] == simulate.Account(5_000_000, 10, 500_000, None, 3)
    assert pathrisk.ACCOUNTS["R"].max_buys_per_day is None
    assert pathrisk.ACCOUNTS["S20c1"].max_per_name == 250_000


def test_start_spread_runs_each_offset_on_the_same_window():
    syms = [f"S{i}" for i in range(12)]
    panel = make_panel(140, syms, seed=3)
    idx = panel.close.index
    start, end = idx[60].date(), idx[130].date()
    scores = _daily_scores(panel, idx[60:131], syms)
    acct = simulate.Account(1_000_000, 4, 250_000, None, 1)
    res = pathrisk.start_spread(scores, panel, Free(), start, end, acct, offsets=3)
    assert len(res["annual"]) == 3 and res["stats"]["n"] == 3
    days = idx[(idx > pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]
    assert res["averaged"].index.equals(days)
    one, _ = pathrisk.run_account(scores, panel, Free(), start, end, acct)
    assert res["annual"][0] == pytest.approx(one["annual"])
    assert res["days_to_full_offset0"] == 3            # one entry a day, 4 slots: day 0..3
    assert res["daily_cap_days"] > 0 and res["too_small"] == 0
    assert 0.9 < res["fill_ratio"] <= 1.0
    # averaged account = the daily mean of the offsets' returns
    rets = [pathrisk.run_account(pathrisk.overlay.offset_scores(scores, idx, start, k), panel,
                                 Free(), start, end, acct)[0]["returns"] for k in range(3)]
    pd.testing.assert_series_equal(res["averaged"], pd.concat(rets, axis=1).mean(axis=1),
                                   check_names=False)


def test_usage_counts_too_small_and_held_slots():
    panel = make_panel(80, ["A", "B"], seed=4)
    idx = panel.close.index
    scores = _daily_scores(panel, idx[40:42], ["A", "B"])
    acct = simulate.Account(1_000, 2, 50.0, None, None)   # prices ~100: nothing affordable
    fig, result = pathrisk.run_account(scores, panel, Free(), idx[40].date(), idx[70].date(),
                                       acct)
    u = pathrisk.usage(result, acct, idx[41:71])
    assert u["buys"] == 0 and u["too_small"] == 4 and u["mean_held"] == 0
    assert u["too_small_price"] == 4 and u["too_small_cash"] == 0
    assert math.isnan(u["fill_ratio"]) and u["days_to_full"] is None


def test_usage_tells_cash_shortage_from_a_slot_below_one_share():
    panel = make_panel(80, ["A", "B"], seed=4)
    idx = panel.close.index
    p0 = float(panel.open.loc[idx[41]].max())
    # one share of either fits a slot, but after the first buy the cash is below one share
    acct = simulate.Account(p0 * 1.5, 2, p0 * 1.5, None, None)
    scores = _daily_scores(panel, idx[40:41], ["A", "B"])
    _, result = pathrisk.run_account(scores, panel, Free(), idx[40].date(), idx[70].date(), acct)
    u = pathrisk.usage(result, acct, idx[41:71])
    assert u["buys"] == 1 and u["too_small_cash"] == 1 and u["too_small_price"] == 0


def test_spread_stats():
    s = pathrisk.spread_stats([0.1, -0.1, 0.3])
    assert s["mean"] == pytest.approx(0.1) and s["median"] == pytest.approx(0.1)
    assert s["sd"] == pytest.approx(0.2) and s["range"] == pytest.approx(0.4)


def test_compare_is_annualised_nw_difference():
    days = pd.bdate_range("2021-01-04", periods=50)
    a = pd.Series(0.001, index=days)
    b = pd.Series(0.0, index=days)
    a.iloc[::2] = 0.002
    c = pathrisk.compare(a, b, lag=0)
    assert c["mean"] == pytest.approx(0.0015) and c["annual_diff"] == pytest.approx(0.378)
    assert c["t"] > 0 and c["annual_lo"] < c["annual_diff"] < c["annual_hi"]


def test_path_free_is_the_top_n_mean():
    days = pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-06"])
    fwd = pd.DataFrame([[0.1, 0.2, 0.3], [0.0, 0.1, 0.6], [0.2, 0.2, 0.2]], index=days,
                       columns=list("ABC"))
    idx = pd.MultiIndex.from_product([days, list("ABC")], names=["date", "symbol"])
    s = pd.Series([3, 2, 1] * 3, index=idx, dtype=float)
    got = pathrisk.path_free(s, fwd, n=1, lag=0)
    assert got["mean"] == pytest.approx(0.1) and got["n"] == 3
    rev = pd.Series([1, 2, 3] * 3, index=idx, dtype=float)
    d = pathrisk.path_free_diff(rev, s, fwd, n=1, lag=0)
    assert d["mean"] == pytest.approx((0.2 + 0.6 + 0.0) / 3)


def test_forward_window_never_reads_past_the_end():
    panel = make_panel(60, ["A", "B"], seed=5)
    idx = panel.close.index
    mask = panel.close.notna()
    fwd = pathrisk.forward_window(panel, mask, idx[50].date(), h=5)
    last = fwd.index.max()
    assert idx.get_loc(last) + 1 + 5 <= 50              # t+1+h open is inside the window


def test_train_pick_and_verdict():
    rows = {"X": {"sd_ratio": 0.5, "annual_diff": -0.01, "sd": 0.05, "mean": 0.10},
            "Y": {"sd_ratio": 0.4, "annual_diff": -0.03, "sd": 0.04, "mean": 0.12},
            "Z": {"sd_ratio": 0.6, "annual_diff": 0.00, "sd": 0.06, "mean": 0.11}}
    assert pathrisk.train_pick(rows) == "X"            # Y loses too much mean
    assert pathrisk.train_pick({"Z": {**rows["Z"], "sd_ratio": 0.8}}) is None
    v = pathrisk.verdict(0.5, 0.6, -0.01, -1.0, False, 0.01)
    assert v["all"]
    assert not pathrisk.verdict(0.5, 0.75, -0.01, -1.0, False, 0.01)["a_spread"]
    assert not pathrisk.verdict(0.5, 0.6, -0.01, -3.5, True, 0.01)["b_mean"]
    assert pathrisk.verdict(0.5, 0.6, 0.05, 3.5, True, 0.01)["b_mean"]   # better is fine
    assert not pathrisk.verdict(0.5, 0.6, -0.03, -1.0, False, 0.01)["b_mean"]
    assert not pathrisk.verdict(0.5, 0.6, -0.01, -1.0, False, 0.06)["c_feasible"]


def test_share_above():
    got = pathrisk.share_above(pd.Series([100_000, 300_000, 400_000, np.nan]),
                               [250_000, 333_333.3])
    assert got == {"250000": pytest.approx(2 / 3), "333333": pytest.approx(1 / 3)}


def test_log_is_its_own_file_and_refuses_a_second_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "research_root", lambda: tmp_path)
    assert pathrisk.log_path() == tmp_path / "path-risk-log.jsonl"
    pathrisk.append({"variant": "S20c1", "stage": "train", "sd": 0.1})
    pathrisk.append({"variant": "S20c1", "stage": "valid", "diff": {"t": -0.5}})
    pathrisk.append({"variant": "S10c1", "stage": "valid", "diff": {"t": 2.5}})
    assert pathrisk.validated("S20c1") and not pathrisk.validated("S15c3")
    with pytest.raises(pipeline.LabError):
        pathrisk.append({"variant": "S20c1", "stage": "valid", "diff": {"t": 1.0}})
    fam = pathrisk.family()
    assert fam["hypotheses"] == 2 and set(fam["tests"]) == {"S20c1", "S10c1"}
    assert not (tmp_path / "seven-overlay-log.jsonl").exists()
