"""The shadow replay of the stored scores through two account structures (record only)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from autotrade.bot import ladder, paths

from tests.test_flows_simulate import COSTS, DATES, panel, scores


def test_the_two_structures_are_the_current_one_and_the_twenty_slot_ladder():
    assert ladder.ACCOUNTS["now"].slots == 10 and ladder.ACCOUNTS["now"].max_buys_per_day == 3
    assert ladder.ACCOUNTS["ladder"].slots == 20 and ladder.ACCOUNTS["ladder"].max_buys_per_day == 1
    assert ladder.ACCOUNTS["ladder"].max_per_name == 250_000


def test_the_ladder_buys_one_a_day_and_the_current_account_three():
    names = {s: [100.0] * 12 for s in "ABCD"}
    p = panel(names)
    s = scores({(1, "A"): 4.0, (1, "B"): 3.0, (1, "C"): 2.0, (1, "D"): 1.0})
    got = ladder.replay(s, p, COSTS)
    assert got["now"]["buys"] == 3 and got["ladder"]["buys"] == 1
    assert got["now"]["capital"] == got["ladder"]["capital"] == 5_000_000
    assert got["ladder"]["value"] == pytest.approx(5_000_000, rel=0.01)   # flat prices: costs only


def test_a_rise_shows_in_value_and_a_fall_in_drawdown():
    up = [100.0] * 4 + [110.0] * 8
    down = [100.0] * 4 + [80.0] * 8
    for prices, sign in ((up, 1), (down, -1)):
        got = ladder.replay(scores({(1, "A"): 1.0}), panel({"A": prices}), COSTS)
        assert (got["now"]["rate"] > 0) == (sign > 0)
    assert got["now"]["drawdown"] > 0


def test_stored_scores_become_a_date_symbol_series(tmp_path):
    folder = paths.scores_dir()
    folder.mkdir(parents=True)
    for day, top in (("2026-12-09", [("A", 0.9), ("B", 0.8)]), ("2026-12-10", [("B", 0.7)])):
        (folder / f"{day}.json").write_text(json.dumps(
            {"asof": day, "top": [{"symbol": s, "score": v, "rank": i + 1, "name": s}
                                  for i, (s, v) in enumerate(top)]}))
    got = ladder.stored_scores()
    assert list(got.index.names) == ["date", "symbol"] and len(got) == 3
    assert got.loc[(pd.Timestamp("2026-12-09"), "A")] == 0.9


def test_too_few_days_is_said_plainly():
    assert "모자랍니다" in ladder.section(None)
