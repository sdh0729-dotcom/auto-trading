"""Run the four pre-registered short-term candidates once (spec:
docs/superpowers/specs/2026-12-10-short-term-candidates-design.md).

    uv run python scripts/shortterm_run.py OUT.json [RECORD.jsonl]

Reads data/ (AUTOTRADE_DATA) only; writes OUT.json and appends one line per run to RECORD."""
from __future__ import annotations

import json
import sys
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from autotrade.config import load_market, load_market_raw
from autotrade.costs.model import CostModel
from autotrade.data.minute_store import load_minutes
from autotrade.data.sessions import sessions as day_sessions
from autotrade.data.store import load_bars, load_meta, load_panel, stored_symbols
from autotrade.study import shortterm as st

BENCH = "069500"
SEED = 20261210


def _costs():
    meta = load_meta("kr")
    prod = meta["product"].to_dict()
    return CostModel(load_market("kr"),
                     lambda s: prod.get(s) if prod.get(s) in ("stock", "etf") else "stock")


def _pct(x):
    return float(np.percentile(x, 95)), float(np.median(x))


def _ann_of(nets: np.ndarray, n_days: int) -> float:
    return st.annualized(float(np.prod(1 + nets)), n_days)


# ---------------------------------------------------------------- candidate 1
def run_c1(costs) -> list[dict]:
    out = []
    pocket = "daytrade"
    bench = load_bars("kr", BENCH)
    for period, (start, end) in st.PERIODS[pocket].items():
        st.guard(end, pocket)
        sess = day_sessions("kr", pd.Timestamp(start) - pd.Timedelta(days=10), end)
        n_days = int(((sess.index >= pd.Timestamp(start)) & (sess.index <= pd.Timestamp(end))).sum())
        hold, _ = st.hold_annual(bench["close"].loc[:pd.Timestamp(end)], start, end)
        for sym in ("069500", "102110"):
            m = load_minutes("kr", sym, (pd.Timestamp(start) - pd.Timedelta(days=10)).date(), end)
            daily = load_bars("kr", sym)["close"].loc[:pd.Timestamp(end)]
            days = st.close30_days(m, sess, daily)
            days = days.loc[pd.Timestamp(start):pd.Timestamp(end)]
            net_all = st.net_returns(costs, [sym] * len(days), days["entry"].to_numpy(),
                                     days["exit"].to_numpy())
            always = st.summarize(net_all, n_days)
            rng = np.random.default_rng(SEED)
            for direction in ("momentum", "reversal"):
                take = st.close30_take(days, direction).to_numpy()
                net = net_all[take]
                s = st.summarize(net, n_days)
                k = int(take.sum())
                rand = np.array([_ann_of(net_all[rng.choice(len(net_all), k, replace=False)],
                                         n_days) for _ in range(1000)])
                p95, med = _pct(rand)
                out.append({"candidate": 1, "variant": f"{direction}:{sym}", "period": period,
                            "start": str(start), "end": str(end), "days": len(days),
                            "n_days": n_days, **s, "random_p95": p95, "random_median": med,
                            "random_runs": 1000, "kodex200": hold,
                            "always_long_annual": always["annual"],
                            "always_long_mean": always["mean"],
                            "gross_mean": float((days["exit"] / days["entry"] - 1)[take].mean())})
    return out


# ---------------------------------------------------------------- candidate 2
def run_c2(costs) -> list[dict]:
    out = []
    pocket = "swing"
    bench = load_bars("kr", BENCH)
    for period, (start, end) in st.PERIODS[pocket].items():
        st.guard(end, pocket)
        hold, n_days = st.hold_annual(bench["close"].loc[:pd.Timestamp(end)], start, end)
        for sym in ("069500", "102110", "229200"):
            bars = load_bars("kr", sym).loc[:pd.Timestamp(end)]
            night = st.overnight_legs(bars, start, end)
            day = st.intraday_legs(bars, start, end)
            nn = st.net_returns(costs, [sym] * len(night), night["entry"], night["exit"])
            dn = st.net_returns(costs, [sym] * len(day), day["entry"], day["exit"])
            s = st.summarize(nn, n_days)
            d = st.summarize(dn, n_days)
            # random half-day: for night leg i (t->t+1) the alternative is day t+1's session
            alt = dn[1:len(nn) + 1]
            rng = np.random.default_rng(SEED)
            rand = []
            for _ in range(1000):
                pick = rng.random(len(nn)) < 0.5
                rand.append(_ann_of(np.where(pick, nn, alt), n_days))
            p95, med = _pct(np.array(rand))
            out.append({"candidate": 2, "variant": f"overnight:{sym}", "period": period,
                        "start": str(start), "end": str(end), "n_days": n_days, **s,
                        "random_p95": p95, "random_median": med, "random_runs": 1000,
                        "kodex200": hold, "intraday_annual": d["annual"],
                        "intraday_mean": d["mean"],
                        "gross_mean": float((night["exit"] / night["entry"] - 1).mean())})
    return out


# ---------------------------------------------------------------- shared stock panel
def stock_panel(end: date):
    st.guard(end, "swing")
    meta = load_meta("kr")
    keep = meta[(meta["product"] == "stock") & (meta["is_common_share"] == True)]  # noqa: E712
    have = set(stored_symbols("kr"))
    syms = sorted(str(s) for s in keep.index if str(s) in have)
    panel = load_panel("kr", syms, date(2015, 6, 1), end)
    words = load_market_raw("kr").exclude_name_keywords
    names = meta["name"].reindex(panel.close.columns).astype(str)
    ok = ~names.apply(lambda n: any(w in n for w in words))
    return panel, ok


def _rows(index: pd.DatetimeIndex, start: date, end: date) -> tuple[int, int]:
    first = int(index.searchsorted(pd.Timestamp(start), "left"))
    last = int(index.searchsorted(pd.Timestamp(end), "right")) - 1
    return first, last


# ---------------------------------------------------------------- candidate 3
TOP, PICKS = 200, 10


def run_c3(costs, panel, ok) -> list[dict]:
    out = []
    close, volume = panel.close, panel.volume
    O, C = panel.open.to_numpy(), close.to_numpy()
    col = {s: i for i, s in enumerate(close.columns)}
    bench = load_bars("kr", BENCH)
    for period, (start, end) in st.PERIODS["swing"].items():
        hold, n_days = st.hold_annual(bench["close"].loc[:pd.Timestamp(end)], start, end)
        first, last = _rows(close.index, start, end)
        for lookback in (5, 10, 20):
            for h in (5, 10):
                rng = np.random.default_rng(SEED)
                rets, nets, rand_rets = [], [], []
                for r in range(first, last + 1, h):
                    entry_row, exit_row = r + 1, r + 1 + h
                    if exit_row > last:
                        break
                    uni = st.eligible_universe(close, volume, ok, r, TOP, lookback=lookback)
                    if len(uni) < PICKS:
                        continue
                    ent = np.array([O[entry_row, col[s]] for s in uni])
                    ext = np.array([st.exit_price(O, C, col[s], exit_row) for s in uni])
                    good = np.isfinite(ent) & np.isfinite(ext)
                    uni_net = np.full(len(uni), np.nan)
                    uni_net[good] = st.net_returns(costs, [s for s, g in zip(uni, good) if g],
                                                   ent[good], ext[good])
                    ret = close.iloc[r][uni] / close.iloc[r - lookback][uni] - 1
                    order = np.argsort(ret.to_numpy(), kind="mergesort")[:PICKS]
                    chosen = uni_net[order]
                    chosen = chosen[np.isfinite(chosen)]
                    if not len(chosen):
                        continue
                    nets += list(chosen)
                    rets.append(chosen.mean())
                    pool = uni_net[np.isfinite(uni_net)]
                    rand_rets.append([rng.choice(pool, PICKS, replace=False).mean()
                                      for _ in range(200)])
                rets = np.array(rets)
                s = st.summarize(rets, n_days)              # per rebalance, compounded
                nets = np.array(nets)
                gains, losses = nets[nets > 0].sum(), -nets[nets < 0].sum()
                rand = np.array(rand_rets)                   # rebalances x 200
                rand_ann = np.array([_ann_of(rand[:, j], n_days) for j in range(rand.shape[1])])
                p95, med = _pct(rand_ann)
                out.append({"candidate": 3, "variant": f"L{lookback}:H{h}", "period": period,
                            "start": str(start), "end": str(end), "n_days": n_days,
                            "rebalances": int(len(rets)), "trades": int(len(nets)),
                            "mean": float(nets.mean()), "t": s["t"],
                            "win_rate": float((nets > 0).mean()),
                            "profit_factor": float(gains / losses) if losses else float("inf"),
                            "total": s["total"], "annual": s["annual"], "mdd": s["mdd"],
                            "rebalance_mean": s["mean"],
                            "random_p95": p95, "random_median": med, "random_runs": 200,
                            "kodex200": hold})
    return out


# ---------------------------------------------------------------- candidate 4
HOLD4, MIN_VALUE, MIN_PRICE = 20, 1e9, 1000.0


def run_c4(costs, panel) -> list[dict]:
    from autotrade.data.store import data_root
    q = pd.read_parquet(data_root() / "kr" / "quarters.parquet")
    q = q[q[["rev", "rev_prev", "op", "op_prev"]].notna().all(axis=1) & (q["rev_prev"] > 0)]
    q = q.assign(symbol=q["symbol"].astype(str),
                 surprise=(q["op"] - q["op_prev"]) / q["rev_prev"]).reset_index(drop=True)
    q = q.assign(threshold=st.surprise_threshold(q))
    picked = q[q["surprise"] >= q["threshold"]]
    close, volume = panel.close, panel.volume
    O, C = panel.open.to_numpy(), close.to_numpy()
    value20 = (close * volume).rolling(20, min_periods=20).mean().to_numpy()
    col = {s: i for i, s in enumerate(close.columns)}
    idx = close.index
    bench = load_bars("kr", BENCH)
    bopen = bench["open"].reindex(idx).to_numpy()
    out = []
    eligible_at = {}

    def eligible(row):
        if row not in eligible_at:
            e = (value20[row] >= MIN_VALUE) & (C[row] >= MIN_PRICE) & np.isfinite(O[row + 1])
            eligible_at[row] = np.flatnonzero(e)
        return eligible_at[row]

    for period, (start, end) in st.PERIODS["swing"].items():
        hold, n_days = st.hold_annual(bench["close"].loc[:pd.Timestamp(end)], start, end)
        first, last = _rows(idx, start, end)
        ev = []
        for r in picked.itertuples(index=False):
            if r.symbol not in col:
                continue
            entry = int(idx.searchsorted(pd.Timestamp(r.filed_date), "right"))
            if entry < first or entry + HOLD4 > last or entry < 21:
                continue
            c = col[r.symbol]
            sig = entry - 1
            if not (value20[sig, c] >= MIN_VALUE and C[sig, c] >= MIN_PRICE
                    and np.isfinite(O[entry, c])):
                continue
            ev.append((entry, -r.surprise, c, r.symbol))
        ev.sort()
        entries = np.array([e[0] for e in ev])
        exits = entries + HOLD4
        syms = [e[3] for e in ev]
        ent = np.array([O[e[0], e[2]] for e in ev])
        ext = np.array([st.exit_price(O, C, e[2], e[0] + HOLD4) for e in ev])
        net = st.net_returns(costs, syms, ent, ext)
        bret = bopen[exits] / bopen[entries] - 1
        excess = net - bret
        months = idx[entries].to_period("M")
        monthly = pd.Series(excess).groupby(np.asarray(months)).mean()
        mt = float(monthly.mean() / (monthly.std(ddof=1) / np.sqrt(len(monthly))))
        top_removed = float(np.sort(excess)[:-5].mean())
        total, used = st.slot_account(entries, exits, net)
        path, _ = st.slot_equity_path(entries, exits, net)
        rng = np.random.default_rng(SEED)
        rand_mean, rand_ann = [], []
        for _ in range(200):
            cols = np.array([rng.choice(eligible(e - 1)) for e in entries])
            rs = [close.columns[c] for c in cols]
            rn = st.net_returns(costs, rs, O[entries, cols],
                                np.array([st.exit_price(O, C, c, x) for c, x in zip(cols, exits)]))
            rand_mean.append(float((rn - bret).mean()))
            rt, _ = st.slot_account(entries, exits, rn)
            rand_ann.append(st.annualized(1 + rt, n_days))
        p95m, medm = _pct(np.array(rand_mean))
        p95a, meda = _pct(np.array(rand_ann))
        taken = net[used]
        gains, losses = taken[taken > 0].sum(), -taken[taken < 0].sum()
        checks = {"enough": len(ev) >= 60, "positive": bool(excess.mean() > 0 and mt >= 2.0),
                  "beats_random": bool(excess.mean() > p95m), "without_top": top_removed > 0}
        out.append({"candidate": 4, "variant": "surprise_top10:H20", "period": period,
                    "start": str(start), "end": str(end), "n_days": n_days,
                    "events": len(ev), "trades": int(used.sum()),
                    "mean": float(taken.mean()), "event_mean_net": float(net.mean()),
                    "event_mean_excess": float(excess.mean()), "monthly_t": mt,
                    "without_top5_excess": top_removed,
                    "win_rate": float((taken > 0).mean()),
                    "profit_factor": float(gains / losses) if losses else float("inf"),
                    "total": total, "annual": st.annualized(1 + total, n_days),
                    "mdd": st.max_drawdown(path),
                    "random_p95": p95a, "random_median": meda,
                    "random_excess_p95": p95m, "random_excess_median": medm,
                    "random_runs": 200, "kodex200": hold, "checks": checks,
                    "passed": all(checks.values())})
        if period == "train" and not all(checks.values()):
            break                                     # spec: valid only after a train pass
    return out


def main(out_path: str, record: str | None = None) -> None:
    costs = _costs()
    results = run_c1(costs) + run_c2(costs)
    panel, ok = stock_panel(st.PERIODS["swing"]["valid"][1])
    results += run_c3(costs, panel, ok)
    results += run_c4(costs, panel)
    with open(out_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=float)
    if record:
        stamp = datetime.now(timezone.utc).isoformat()
        with open(record, "a") as f:
            for r in results:
                f.write(json.dumps({"at": stamp, "spec": "2026-12-10-short-term-candidates-design",
                                    **r}, ensure_ascii=False, default=float) + "\n")
    print(f"{len(results)} results -> {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
