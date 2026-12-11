"""V5 forward record: records only, idempotent, and the original score is left exactly as it is."""
from __future__ import annotations

import inspect
import json

import pandas as pd
import pytest

from autotrade.bot import score, v5shadow
from autotrade.flows import data, features, model
from autotrade.study import combined as C
from autotrade.study import fundamentals
from autotrade.study import overlay, seven

from tests.test_bot_score import DAYS, LAST, SYMBOLS, TOMORROW, ready  # noqa: F401
from tests.test_study_combined import lab  # noqa: F401


def scored():
    out = score.run(TOMORROW)
    path = score.scores_dir() / f"{out['asof']}.json"
    return out, path


def test_record_writes_both_tops_and_no_score_values(ready):
    out, _ = scored()
    assert v5shadow.record() == {"status": "recorded", "asof": out["asof"]}
    (row,) = v5shadow.read_records()
    assert row["asof"] == out["asof"] == LAST.date().isoformat()
    assert [r["symbol"] for r in row["base"]] == [r["symbol"] for r in out["top"][:10]]
    assert [r["rank"] for r in row["v5"]] == list(range(1, 11))
    assert {frozenset(r) for r in row["v5"] + row["base"]} == {frozenset({"rank", "symbol"})}
    assert len({r["symbol"] for r in row["v5"]}) == 10
    assert v5shadow.records_path().is_relative_to(score.bot_root() / "v5shadow")


def test_v5_is_the_research_model_with_ret_1_and_ret_3(ready):
    scored()
    v5shadow.record()
    (row,) = v5shadow.read_records()
    panel, X, mask = C.frames(*data.load(until=LAST.date()), fundamentals.load(), LAST.date())
    add = overlay.extra_features(panel, mask, "short")
    start = score.block_start(panel.close.index, LAST)
    s = model.walk_forward(X.join(add), features.label(panel, mask, C.HORIZON), panel.close.index,
                           start.date(), LAST.date(), C.HORIZON).loc[LAST]
    pool = s[s.index.isin([x for x in SYMBOLS if x != SYMBOLS[-1]])]
    want = list(pool.sort_index().sort_values(ascending=False, kind="stable").head(10).index)
    assert [r["symbol"] for r in row["v5"]] == want


def test_a_day_is_recorded_once_and_never_overwritten(ready):
    scored()
    v5shadow.record()
    first = v5shadow.records_path().read_bytes()
    assert v5shadow.record()["status"] == "skipped"
    assert v5shadow.records_path().read_bytes() == first


def test_same_input_same_record(ready, tmp_path):
    scored()
    v5shadow.record()
    first = v5shadow.records_path().read_bytes()
    v5shadow.records_path().unlink()
    v5shadow.record()
    assert v5shadow.records_path().read_bytes() == first


def test_the_original_score_is_untouched(ready):
    out, path = scored()
    before = path.read_bytes()
    files = sorted(p.name for p in score.bot_root().rglob("*") if p.is_file())
    v5shadow.record()
    assert path.read_bytes() == before
    after = sorted(p.name for p in score.bot_root().rglob("*") if p.is_file())
    assert after == sorted([*files, "records.jsonl"])
    assert score.run(TOMORROW) == out                  # a stored day is returned as is


def test_score_module_does_not_know_the_record():
    assert "v5shadow" not in inspect.getsource(score)
    cli = __import__("autotrade.cli", fromlist=["x"])
    body = inspect.getsource(cli.bot_score)
    assert "v5" not in body


def test_no_stored_score_records_nothing(ready):
    with pytest.raises(score.NotReady, match="점수"):
        v5shadow.record()
    assert not v5shadow.records_path().exists()


# --- report ---------------------------------------------------------------------

def rows(n, v5=0.02, base=0.01):
    return [{"asof": f"2026-01-{i + 1:02d}", "v5": v5, "base": base, "overlap": 0.5}
            for i in range(n)]


def test_report_with_few_days_says_only_how_many_and_draws_no_conclusion():
    text = v5shadow.summarize(rows(7), recorded=30)
    assert "아직 7일 쌓임" in text
    assert "차이" not in text and "%" not in text


def test_report_with_enough_days_gives_means_difference_n_and_overlap():
    text = v5shadow.summarize(rows(25, v5=0.03, base=0.01), recorded=40)
    assert "표본 25일" in text and "+3.00%" in text and "+1.00%" in text
    assert "+2.00%p" in text and "50%" in text


def test_overlap_counts_shared_symbols():
    row = {"v5": [{"rank": 1, "symbol": "A"}, {"rank": 2, "symbol": "B"}],
           "base": [{"rank": 1, "symbol": "B"}, {"rank": 2, "symbol": "C"}]}
    assert v5shadow.overlap(row) == 0.5


def test_only_records_with_a_closed_20_day_window_count(lab):
    from autotrade.data.store import load_panel
    from datetime import date
    panel = load_panel("kr", SYMBOLS, date(2018, 1, 1), date(2024, 9, 30))
    mask = C.universe(panel)
    fwd = seven.forward_excess(panel, mask, 20)
    days = panel.close.index
    early, late = days[300], days[-5]
    recs = [{"asof": d.date().isoformat(),
             "v5": [{"rank": 1, "symbol": SYMBOLS[0]}, {"rank": 2, "symbol": SYMBOLS[1]}],
             "base": [{"rank": 1, "symbol": SYMBOLS[1]}, {"rank": 2, "symbol": SYMBOLS[2]}]}
            for d in (early, late)]
    got = v5shadow.matured_rows(recs, days, fwd)
    assert [g["asof"] for g in got] == [early.date().isoformat()]
    want = fwd.loc[early, [SYMBOLS[0], SYMBOLS[1]]].mean()
    assert got[0]["v5"] == pytest.approx(want) and got[0]["overlap"] == 0.5
    assert pd.notna(got[0]["base"])
