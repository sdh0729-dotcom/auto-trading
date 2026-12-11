"""POST-HOC cost sensitivity for candidate 2 (written after the pre-registered run; not a new
variant and not a verdict). Buying in the closing auction and selling in the opening auction
fills at the auction price itself, so the one-tick slippage of the project cost model may be
too strict there. Recomputes the overnight legs with commission only (no slippage, ETF no tax).

    uv run python scripts/shortterm_sensitivity.py OUT.json"""
from __future__ import annotations

import json
import sys
from dataclasses import replace

import numpy as np

from autotrade.config import load_market
from autotrade.costs.model import CostModel
from autotrade.data.store import load_bars
from autotrade.study import shortterm as st


def main(out_path: str) -> None:
    market = replace(load_market("kr"), slippage_ticks=0)
    costs = CostModel(market, lambda s: "etf")
    bench = load_bars("kr", "069500")
    out = []
    for period, (start, end) in st.PERIODS["swing"].items():
        st.guard(end, "swing")
        hold, n_days = st.hold_annual(bench["close"].loc[:end.isoformat()], start, end)
        for sym in ("069500", "102110", "229200"):
            bars = load_bars("kr", sym).loc[:end.isoformat()]
            night = st.overnight_legs(bars, start, end)
            net = st.net_returns(costs, [sym] * len(night), night["entry"], night["exit"])
            s = st.summarize(net, n_days)
            years = {}
            for y in sorted(set(night.index.year)):
                sel = np.asarray(night.index.year == y)
                years[int(y)] = float(np.prod(1 + net[sel]) - 1)
            out.append({"variant": f"overnight:{sym}", "period": period, "slippage_ticks": 0,
                        **s, "kodex200": hold, "by_year_total": years})
    with open(out_path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    for r in out:
        print(r["variant"], r["period"], f"annual {r['annual']:.4f} mean {r['mean']:.5f} "
              f"t {r['t']:.2f} mdd {r['mdd']:.3f} pf {r['profit_factor']:.3f}", r["by_year_total"])


if __name__ == "__main__":
    main(*sys.argv[1:])
