"""AI-4's ranking: a 5-day volume jump of 3x over the 60 sessions before, with institutions and
foreigners both net buying. Record of what the rule picks; nothing here trades."""
from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

from autotrade.bot import paths, surge

DATES = pd.bdate_range("2026-06-01", periods=70)
ASOF = DATES[-1]


def frames(spec: dict[str, dict]):
    """spec[symbol] = {base, recent, foreign, inst, eligible}: base volume on the 60 sessions
    before the last 5, `recent` on the last 5, daily net buys of the two groups."""
    volume, foreign, inst, mask = {}, {}, {}, {}
    for symbol, s in spec.items():
        v = [float(s.get("early", s["base"]))] * 5 + [float(s["base"])] * 60 + [float(s["recent"])] * 5
        volume[symbol] = v
        foreign[symbol] = [0.0] * 65 + [float(s["foreign"])] * 5
        inst[symbol] = [0.0] * 65 + [float(s["inst"])] * 5
        mask[symbol] = [s.get("eligible", True)] * 70
    make = lambda d: pd.DataFrame(d, index=DATES)  # noqa: E731
    return make(volume), make(foreign), make(inst), make(mask)


def spec(**kw):
    return {"base": 1000, "recent": 3000, "foreign": 100, "inst": 100, **kw}


def test_three_times_the_volume_passes_and_just_under_does_not():
    got = surge.candidates(*frames({"A": spec(recent=3000), "B": spec(recent=2990)}), ASOF)
    assert list(got.index) == ["A"]
    assert got.loc["A", "ratio"] == pytest.approx(3.0)


def test_the_last_five_days_are_not_part_of_their_own_baseline():
    # a baseline that included the jump would be 1,167 and the ratio 2.57: it must stay 3.0
    got = surge.candidates(*frames({"A": spec()}), ASOF)
    assert got.loc["A", "ratio"] == pytest.approx(3.0)


def test_both_institutions_and_foreigners_must_be_net_buyers():
    got = surge.candidates(*frames({"A": spec(), "F": spec(foreign=-1), "I": spec(inst=0),
                                    "N": spec(foreign=float("nan"))}), ASOF)
    assert list(got.index) == ["A"]


def test_a_stock_outside_the_universe_or_without_volume_is_left_out():
    got = surge.candidates(*frames({"A": spec(), "X": spec(eligible=False),
                                    "Z": spec(base=0, recent=0)}), ASOF)
    assert list(got.index) == ["A"]


def test_nothing_after_the_day_is_read():
    volume, foreign, inst, mask = frames({"A": spec(recent=1000)})   # no jump up to the day
    volume.loc[ASOF + pd.Timedelta(days=1)] = 9e9
    foreign.loc[ASOF + pd.Timedelta(days=1)] = 9e9
    inst.loc[ASOF + pd.Timedelta(days=1)] = 9e9
    mask.loc[ASOF + pd.Timedelta(days=1)] = True
    assert surge.candidates(volume, foreign, inst, mask, ASOF).empty


def test_the_order_follows_the_average_of_the_two_percentiles():
    # B: bigger jump, small buying; C: smaller jump, big buying; A is best at both
    got = surge.candidates(*frames({
        "A": spec(recent=6000, foreign=500, inst=500),
        "B": spec(recent=5000, foreign=10, inst=10),
        "C": spec(recent=3000, foreign=300, inst=300)}), ASOF)
    assert list(got.index) == ["A", "B", "C"] or list(got.index) == ["A", "C", "B"]
    assert got.index[0] == "A"
    assert got["score"].is_monotonic_decreasing


def test_no_passing_stock_gives_an_empty_table():
    assert surge.candidates(*frames({"A": spec(recent=1000)}), ASOF).empty


def _stub_inputs(monkeypatch, share=1.0, spec_=None):
    volume, foreign, inst, mask = frames(spec_ or {"A": spec(),
                                                "B": spec(recent=5000, foreign=300, inst=300)})
    monkeypatch.setattr(surge, "_inputs", lambda today: (volume, foreign, inst, mask, share))
    monkeypatch.setattr(surge, "_names", lambda: {"A": "에이", "B": "비이"})


def test_run_stores_the_top_in_the_score_file_shape(monkeypatch):
    _stub_inputs(monkeypatch)
    out = surge.run(date(2026, 9, 7))
    assert out["asof"] == ASOF.date().isoformat() and out["version"] == paths.SURGE_VERSION
    assert [r["symbol"] for r in out["top"]] == ["B", "A"] and out["top"][0]["rank"] == 1
    assert set(out["top"][0]) == {"rank", "symbol", "name", "score"}
    stored = json.loads((paths.surge_dir() / f"{ASOF.date()}.json").read_text(encoding="utf-8"))
    assert stored == out


def test_run_twice_returns_the_stored_file_unchanged(monkeypatch):
    _stub_inputs(monkeypatch)
    first = surge.run(date(2026, 9, 7))
    _stub_inputs(monkeypatch, spec_={"A": spec(recent=1000)})      # the data changed since
    assert surge.run(date(2026, 9, 7)) == first


def test_a_day_without_passing_stocks_stores_an_empty_top(monkeypatch):
    _stub_inputs(monkeypatch, spec_={"A": spec(recent=1000)})
    assert surge.run(date(2026, 9, 7))["top"] == []


def test_a_day_with_too_few_investor_rows_is_not_ranked(monkeypatch):
    _stub_inputs(monkeypatch, share=0.5)
    with pytest.raises(surge.NotReady, match="수급"):
        surge.run(date(2026, 9, 7))
    assert not paths.surge_dir().exists() or not list(paths.surge_dir().glob("*.json"))
