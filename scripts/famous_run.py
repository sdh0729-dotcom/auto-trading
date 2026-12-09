"""Famous strategies study runner (docs/superpowers/specs/2026-12-10-famous-strategies-design.md).

  uv run python scripts/famous_run.py coverage          # candidates per day only, no returns
  uv run python scripts/famous_run.py run OUT.json      # both periods, once

Prints and writes aggregate figures only (no symbols, no prices). Data and research roots come
from AUTOTRADE_DATA / AUTOTRADE_RESEARCH; nothing is written under them."""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from autotrade.flows import data
from autotrade.study import combined, famous

RANDOM_RUNS = 50


def coverage() -> None:
    for period in famous.PERIODS:
        panel, _, mask = combined.inputs(period.end)
        _, flows = data.load_research()
        flows = {s: f.loc[f.index <= pd.Timestamp(period.end)] for s, f in flows.items()}
        x = famous.build(panel, flows, mask, period.end)
        rows = (mask.index >= pd.Timestamp(period.start)) & (mask.index <= pd.Timestamp(period.end))
        m = mask.loc[rows]
        cap = x.mktcap.loc[rows].where(m)
        print(period.name, "universe per day", round(float(m.sum(axis=1).mean()), 1),
              "mktcap known", round(float(cap.notna().sum().sum() / max(m.sum().sum(), 1)), 3),
              "share_chg known",
              round(float(x.share_chg.loc[rows].where(m).notna().sum().sum()
                          / max(m.sum().sum(), 1)), 3),
              "market filter on (12m>0)",
              round(float((x.market_ret_250.loc[rows] > 0).mean()), 3),
              "market above 200d", round(float(x.market_above_200.loc[rows].mean()), 3))
        for name, c in famous.coverage(x, period.start, period.end).items():
            print(f"  {name:15s} candidates/day {c['mean']:7.1f}  <10 days {c['under_10']:.2f}"
                  f"  none {c['none']:.2f}  inputs known/day {c['known_mean']:.1f}")


def run(path: str) -> None:
    out = []
    for period in famous.PERIODS:
        t = time.time()
        out.append(famous.run_period(period, RANDOM_RUNS))
        print(period.name, "done in", round(time.time() - t), "s", flush=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    np.seterr(all="ignore")
    if sys.argv[1] == "coverage":
        coverage()
    else:
        run(sys.argv[2])
