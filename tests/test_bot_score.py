"""The live score of the combined model: the same inputs and settings as the validation,
not capped at the research cutoff, and never computed from missing inputs."""
from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

from autotrade.bot import refresh, score
from autotrade.data.store import load_bars, save_daily
from autotrade.disclosure import store as events_store
from autotrade.flows import collect, data, evaluate, features, model
from autotrade.study import combined as C
from autotrade.study import fundamentals

from tests.test_study_combined import DAYS, SYMBOLS, lab  # noqa: F401  (data through 2024-09-30)

CUT = pd.Timestamp(data.CUTOFF)
END = date(2024, 9, 30)


def live(until: date, end: date):
    return C.frames(*data.load(until=until), fundamentals.load(), end)


def test_research_inputs_still_stop_at_the_cutoff(lab):
    panel, X, mask = C.inputs(END)
    assert X.index.get_level_values("date").max() <= CUT and mask.index.max() <= CUT
    _, flows = data.load_research()
    assert max(f.index.max() for f in flows.values()) <= CUT


def test_live_frames_equal_research_up_to_the_cutoff(lab):
    _, X, mask = C.inputs(data.CUTOFF)
    _, other, other_mask = live(data.CUTOFF, data.CUTOFF)
    pd.testing.assert_frame_equal(other, X)
    pd.testing.assert_frame_equal(other_mask, mask)


def test_live_frames_reach_past_the_cutoff_without_lookahead(lab):
    _, X, mask = live(END, END)
    assert X.index.get_level_values("date").max() == pd.Timestamp(END)
    earlier = mask.index[-6]
    _, short, short_mask = live(earlier.date(), earlier.date())
    pd.testing.assert_frame_equal(X.loc[[earlier]], short.loc[[earlier]])
    pd.testing.assert_series_equal(mask.loc[earlier], short_mask.loc[earlier])


# --- the score -------------------------------------------------------------------

LAST = DAYS[-1]
TOMORROW = date(2024, 10, 1)


def add_filing(day: pd.Timestamp, tag: str) -> None:
    events_store.append_filings("kr", pd.DataFrame(
        [{"filing_id": f"{s}-{tag}", "symbol": s, "corp_code": "c", "filed_date": day.date(),
          "title": "횡령ㆍ배임혐의발생", "kind": "B", "filer": "f", "remark": ""}
         for s in SYMBOLS]))


@pytest.fixture
def ready(lab, monkeypatch):
    monkeypatch.setattr(score, "MIN_CANDIDATES", 5)
    add_filing(DAYS[-3], "recent")
    add_filing(LAST, "last")


def failures():
    path = score.failures_path()
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def refused(match: str, today: date = TOMORROW):
    with pytest.raises(score.NotReady, match=match):
        score.run(today)
    assert not list(score.scores_dir().glob("*.json"))
    assert match in failures()[-1]["reason"]


def test_score_is_the_walk_forward_of_that_day(lab, monkeypatch):
    monkeypatch.setattr(score, "MIN_CANDIDATES", 5)
    day = pd.Timestamp("2023-06-14")
    add_filing(day, "now")
    out = score.run(date(2023, 6, 15))
    panel, X, mask = C.inputs(day.date())
    expected = model.walk_forward(X, features.label(panel, mask, C.HORIZON), panel.close.index,
                                  evaluate.VALID[0], day.date(), C.HORIZON).loc[day]
    got = {r["symbol"]: r["score"] for r in out["top"]}
    assert out["asof"] == "2023-06-14" and got == pytest.approx(expected.to_dict())
    assert [r["score"] for r in out["top"]] == sorted(got.values(), reverse=True)
    assert [r["rank"] for r in out["top"]] == list(range(1, len(got) + 1))
    assert out["train_through"] < out["block_start"] <= out["asof"]


def test_the_file_holds_no_prices(ready):
    out = score.run(TOMORROW)
    assert out["asof"] == LAST.date().isoformat()
    assert {frozenset(r) for r in out["top"]} == {frozenset({"rank", "symbol", "name", "score"})}
    assert out["top"][0]["name"].startswith("name-")
    assert SYMBOLS[-1] not in {r["symbol"] for r in out["top"]}


def test_a_day_is_scored_once(ready):
    first = score.run(TOMORROW)
    path = score.scores_dir() / f"{first['asof']}.json"
    path.write_text(json.dumps({**first, "version": "kept"}))
    assert score.run(TOMORROW)["version"] == "kept"


def test_missing_flows_for_the_day_fail(ready):
    for symbol in SYMBOLS[:4]:
        path = collect.flow_path("investor-trading", symbol)
        pd.read_parquet(path).iloc[:-1].to_parquet(path)
    refused("수급")


def test_missing_bars_for_the_day_fail(ready):
    for symbol in SYMBOLS[:4]:
        save_daily("kr", symbol, load_bars("kr", symbol).iloc[:-1])
    refused("일봉")


def test_stale_financials_fail(ready):
    table = fundamentals.load()
    fundamentals.save(table[table["year"] <= 2021])
    refused("재무")


def test_old_filings_fail(lab, monkeypatch):
    monkeypatch.setattr(score, "MIN_CANDIDATES", 5)
    refused("공시")


def test_too_few_candidates_fail(lab):
    add_filing(LAST, "last")
    refused("후보")


def test_newer_statements_come_from_the_live_file(ready):
    table = fundamentals.load()
    fundamentals.save(table[table["year"] <= 2021])
    path = refresh.live_financials_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    table[table["year"] == 2023].assign(year=2024).to_parquet(path)
    assert score.run(TOMORROW)["data"]["financial_share"] == 1.0
