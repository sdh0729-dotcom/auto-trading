"""V6 forward record: seven market-state and sector columns, records only, nothing else moves."""
from __future__ import annotations

import inspect
import json

import numpy as np
import pandas as pd
import pytest

from autotrade.bot import score, v5shadow, v6shadow
from autotrade.flows import data
from autotrade.study import combined as C

from tests.test_bot_score import LAST, SYMBOLS, TOMORROW, ready  # noqa: F401
from tests.test_study_combined import lab  # noqa: F401


def bars(days=320, names=12, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2025-01-01", periods=days)
    cols = [f"{i:06d}" for i in range(names)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (days, names)), axis=0)),
                         index=idx, columns=cols)
    return close, pd.DataFrame(True, index=idx, columns=cols)


def test_a_value_dated_t_reads_bars_through_t_only():
    close, elig = bars()
    sectors = {c: "A" if i < 7 else "B" for i, c in enumerate(close.columns)}
    full = {**v6shadow.market_frames(close, elig), **v6shadow.sector_frames(close, elig, sectors)}
    cut = {**v6shadow.market_frames(close.iloc[:250], elig.iloc[:250]),
           **v6shadow.sector_frames(close.iloc[:250], elig.iloc[:250], sectors)}
    assert set(full) == set(v6shadow.FEATURES)
    for name in v6shadow.FEATURES:
        pd.testing.assert_frame_equal(full[name].iloc[:250], cut[name])


def test_sector_mean_leaves_the_stock_itself_out():
    close, elig = bars(names=8)
    sectors = {c: "A" for c in close.columns}
    got = v6shadow.sector_frames(close, elig, sectors)["sec_ret_20"]
    r20 = (close / close.shift(20) - 1).clip(*v6shadow.SECTOR_CLIP)
    day = r20.index[100]
    first = close.columns[0]
    want = r20.loc[day].drop(first).mean()
    assert got.loc[day, first] == pytest.approx(want)
    assert got.loc[day, first] != pytest.approx(r20.loc[day].mean())


def test_a_sector_with_too_few_peers_has_no_value():
    close, elig = bars(names=8)
    sectors = {c: "A" for c in close.columns[:5]}          # 5 stocks: 4 peers each
    sectors.update({c: "B" for c in close.columns[5:]})     # 3 stocks: 2 peers each
    got = v6shadow.sector_frames(close, elig, sectors)
    assert got["sec_ret_20"].iloc[100, :5].isna().all()
    assert got["sec_ret_20"].iloc[100, 5:].isna().all()
    sectors = {c: "A" for c in close.columns[:6]} | {c: "B" for c in close.columns[6:]}
    got = v6shadow.sector_frames(close, elig, sectors)
    assert got["sec_ret_20"].iloc[100, :6].notna().all()
    assert got["sec_ret_20"].iloc[100, 6:].isna().all()


def test_a_stock_without_a_sector_has_no_sector_value():
    close, elig = bars(names=8)
    sectors = {c: "A" for c in close.columns[:7]}
    got = v6shadow.sector_frames(close, elig, sectors)
    assert got["rel_sec_20"].iloc[100, 7:].isna().all()


def test_market_columns_are_the_same_for_every_stock_on_a_day():
    close, elig = bars()
    got = v6shadow.market_frames(close, elig)
    for name in ("mkt_ret_20", "mkt_breadth_200", "mkt_vol_20"):
        assert (got[name].nunique(axis=1).dropna() <= 1).all()
    assert got["beta_60"].iloc[-1].nunique() > 1
    assert got["mkt_breadth_200"].iloc[-1].between(0, 1).all()


def test_beta_of_the_market_itself_is_one():
    idx = pd.bdate_range("2025-01-01", periods=120)
    rng = np.random.default_rng(1)
    base = pd.Series(rng.normal(0, 0.01, len(idx)), index=idx)
    close = pd.DataFrame({f"{i:06d}": 100 * np.exp(base.cumsum()) for i in range(6)})
    close.index = idx
    elig = pd.DataFrame(True, index=idx, columns=close.columns)
    beta = v6shadow.market_frames(close, elig)["beta_60"].iloc[-1]
    assert beta.to_numpy() == pytest.approx(1.0, abs=0.05)


# --- records --------------------------------------------------------------------

def scored():
    out = score.run(TOMORROW)
    return out, score.scores_dir() / f"{out['asof']}.json"


def test_record_writes_both_tops_the_sector_file_date_and_no_score_values(ready):
    out, _ = scored()
    assert v6shadow.record() == {"status": "recorded", "asof": out["asof"]}
    (row,) = v6shadow.read_records()
    assert row["asof"] == LAST.date().isoformat()
    assert [r["symbol"] for r in row["base"]] == [r["symbol"] for r in out["top"][:10]]
    assert [r["rank"] for r in row["v6"]] == list(range(1, 11))
    assert {frozenset(r) for r in row["v6"] + row["base"]} == {frozenset({"rank", "symbol"})}
    assert row["features"] == list(v6shadow.FEATURES) and "sectors_updated" in row
    assert "backfilled" not in row
    assert v6shadow.records_path().is_relative_to(score.bot_root() / "v6shadow")


def test_a_day_is_recorded_once_and_never_overwritten(ready):
    scored()
    v6shadow.record()
    first = v6shadow.records_path().read_bytes()
    assert v6shadow.record()["status"] == "skipped"
    assert v6shadow.records_path().read_bytes() == first


def test_backfill_marks_its_rows_and_skips_recorded_days(ready):
    out, _ = scored()
    assert v6shadow.backfill() == [{"status": "recorded", "asof": out["asof"]}]
    (row,) = v6shadow.read_records()
    assert row["backfilled"] is True
    assert v6shadow.backfill() == [{"status": "skipped", "asof": out["asof"]}]


def test_the_original_score_and_v5_are_untouched(ready):
    out, path = scored()
    before = path.read_bytes()
    files = sorted(p.name for p in score.bot_root().rglob("*") if p.is_file())
    v6shadow.record()
    assert path.read_bytes() == before
    after = sorted(p.name for p in score.bot_root().rglob("*") if p.is_file())
    assert after == sorted([*files, "records.jsonl"])
    assert not v5shadow.records_path().exists()
    assert score.run(TOMORROW) == out


def test_nothing_else_knows_the_record():
    assert "v6shadow" not in inspect.getsource(score)
    cli = __import__("autotrade.cli", fromlist=["x"])
    assert "v6" not in inspect.getsource(cli.bot_score)
    for name in ("trader", "trader3", "plan", "pick", "surge", "weekly"):
        mod = __import__(f"autotrade.bot.{name}", fromlist=["x"])
        assert "v6shadow" not in inspect.getsource(mod)


def test_no_stored_score_records_nothing(ready):
    with pytest.raises(score.NotReady, match="점수"):
        v6shadow.record()
    assert not v6shadow.records_path().exists()


# --- report ---------------------------------------------------------------------

def rows(n, v6=0.02, base=0.01):
    return [{"asof": f"2026-01-{i + 1:02d}", "v5": v6, "base": base, "overlap": 0.5}
            for i in range(n)]


def test_report_with_few_days_says_only_how_many():
    text = v6shadow.summarize(rows(7), recorded=30)
    assert "아직 7일 쌓임" in text and "차이" not in text and "%" not in text


def test_report_with_enough_days_gives_means_difference_and_overlap():
    text = v6shadow.summarize(rows(25, v6=0.03, base=0.01), recorded=40)
    assert "표본 25일" in text and "V6" in text and "+3.00%" in text and "+1.00%" in text
    assert "+2.00%p" in text and "50%" in text
