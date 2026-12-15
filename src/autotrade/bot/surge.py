"""AI-4's ranking (spec 2026-12-16-ai4-surge-design.md): among the stocks whose investor rows the
daily run renews, those whose volume of the last 5 sessions is at least
3x the average of the 60 sessions before them, while institutions and foreigners both net bought
over those 5 sessions. The numbers were fixed before the first run and are not tuned on results.
Only data through the last session is read; no Claude, no orders."""
from __future__ import annotations

import json
from datetime import date, timedelta

import pandas as pd

from autotrade.bot import refresh
from autotrade.bot.paths import SURGE_VERSION, surge_dir
from autotrade.data.store import load_meta
from autotrade.disclosure import store as events_store
from autotrade.flows import data

RECENT = 5                      # sessions of the jump
BASE = 60                       # sessions before them: the 3 months
MIN_RATIO = 3.0
TOP = 20
MIN_SHARE = 0.9                 # of the universe with investor rows on the day
FOREIGN, INSTITUTION = "foreigner.netBuyVolume", "institution.netBuyVolume"


class NotReady(Exception):
    """The day cannot be ranked; the message says why."""


def candidates(volume: pd.DataFrame, foreign: pd.DataFrame, inst: pd.DataFrame,
               mask: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """The passing stocks on `asof` (index symbol; `ratio`, `share`, `score`), best first.
    Nothing dated after `asof` is read."""
    volume, foreign, inst = (f.loc[:asof] for f in (volume, foreign, inst))
    recent = volume.iloc[-RECENT:]
    base = volume.iloc[-(RECENT + BASE):-RECENT]
    inside = (mask.loc[asof].reindex(volume.columns, fill_value=False).astype(bool)
              if asof in mask.index else pd.Series(False, index=volume.columns))
    full = (recent.count() == RECENT) & (base.count() == BASE)
    base_mean, recent_sum = base.mean(), recent.sum()
    ratio = recent.mean() / base_mean.where(base_mean > 0)
    f_sum = foreign.iloc[-RECENT:].reindex(columns=volume.columns).sum(min_count=RECENT)
    i_sum = inst.iloc[-RECENT:].reindex(columns=volume.columns).sum(min_count=RECENT)
    passing = (inside & full & (recent_sum > 0) & (ratio >= MIN_RATIO) & (f_sum > 0)
               & (i_sum > 0))
    share = ((f_sum + i_sum) / recent_sum.where(recent_sum > 0))[passing]
    ratio = ratio[passing]
    out = pd.DataFrame({"ratio": ratio, "share": share}).sort_index()
    out["score"] = (out["ratio"].rank(pct=True) + out["share"].rank(pct=True)) / 2
    return out.sort_values("score", ascending=False, kind="stable")


def _names() -> dict:
    return load_meta("kr")["name"].to_dict()


def _inputs(today: date):
    """(volume, foreign net, institution net, universe mask, share of the universe with
    investor rows on the last session) through the session before `today`."""
    panel, flows = data.load(until=today - timedelta(days=1))
    if len(panel.close.index) < RECENT + BASE:
        raise NotReady("일봉이 모자라요")
    index = panel.close.index
    # the pool: the stocks whose investor rows the daily run renews (~1,450). The swing
    # universe filter would leave ~180 of them and about one passing stock a day.
    covered = set(refresh.flow_symbols())
    mask = pd.DataFrame(False, index=index, columns=panel.close.columns)
    mask.loc[:, mask.columns.isin(covered)] = True

    def net(column: str) -> pd.DataFrame:
        return pd.DataFrame({s: f[column].reindex(index) for s, f in flows.items()
                             if column in f}, index=index)

    foreign, inst = net(FOREIGN), net(INSTITUTION)
    inside = mask.loc[index[-1]]
    have = foreign.loc[index[-1]].notna().reindex(inside.index, fill_value=False)
    share = float((have & inside).sum() / max(int(inside.sum()), 1))
    return panel.volume, foreign, inst, mask, share


def run(today: date) -> dict:
    """Rank the last session before `today`; a stored ranking is returned as it is."""
    volume, foreign, inst, mask, share = _inputs(today)
    asof = volume.index[-1]
    path = surge_dir() / f"{asof.date()}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if share < MIN_SHARE:
        raise NotReady(f"{asof.date()} 수급이 덜 들어왔어요 ({share:.0%})")
    found = candidates(volume, foreign, inst, mask, asof)
    names = _names()
    out = {"asof": asof.date().isoformat(), "version": SURGE_VERSION,
           "candidates": int(len(found)), "investor_share": share,
           "top": [{"rank": i + 1, "symbol": str(s), "name": str(names.get(s, s)),
                    "score": float(row["score"])}
                   for i, (s, row) in enumerate(found.head(TOP).iterrows())]}
    events_store.write_json(path, out)
    return out
