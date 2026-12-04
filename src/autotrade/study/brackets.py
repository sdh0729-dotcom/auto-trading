"""Do −3 % / +6 % exits help? Exit rules compared on the same entries, without any model.
A description, not a pass test: docs/superpowers/specs/2026-12-05-more-study-design.md."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from autotrade.config import MarketConfig, load_lab, load_market
from autotrade.data.store import load_panel
from autotrade.flows import data
from autotrade.types import Panel

HORIZONS = (5, 20, 60)
RULES = {  # name: (stop, take, target_first)
    "hold": (None, None, False),
    "bracket": (0.03, 0.06, False),
    "bracket(익절 우선)": (0.03, 0.06, True),
    "stop": (0.03, None, False),
    "target": (None, 0.06, False),
    "wide": (0.06, 0.12, False),
}
LARGE = 30                        # the most traded by trailing value


def trades(panel: Panel, mask: pd.DataFrame, horizon: int, stop: float | None,
           take: float | None, target_first: bool = False) -> pd.DataFrame:
    """One trade per True of `mask` (signal day t): bought at the open of t+1, sold at a
    stop / target or at the open `horizon` days later. A gap beyond a level fills at the open;
    a halted exit waits for the next open; without any later price, the last close."""
    opens, highs, lows = (f.to_numpy(dtype=float) for f in (panel.open, panel.high, panel.low))
    n = len(panel.close.index)
    keep = mask.reindex(index=panel.close.index, columns=panel.close.columns,
                        fill_value=False).to_numpy(dtype=bool).copy()
    keep[max(n - horizon - 1, 0):] = False              # the horizon must fit
    t, j = np.nonzero(keep)
    e = t + 1
    bought = ~np.isnan(opens[e, j])
    t, j, e = t[bought], j[bought], e[bought]
    entry = opens[e, j]
    low_level = entry * (1 - stop) if stop is not None else np.full(len(t), -np.inf)
    high_level = entry * (1 + take) if take is not None else np.full(len(t), np.inf)

    price = np.full(len(t), np.nan)
    day = np.zeros(len(t), dtype=int)
    reason = np.full(len(t), "time", dtype=object)
    alive = np.ones(len(t), dtype=bool)

    def leave(hit, at, k, why):
        price[hit], day[hit], reason[hit] = at[hit], (e + k)[hit], why
        alive[hit] = False

    for k in range(horizon):
        o, h, l = opens[e + k, j], highs[e + k, j], lows[e + k, j]
        if k:
            leave(alive & (o <= low_level), o, k, "stop")
            leave(alive & (o >= high_level), o, k, "target")
        checks = [(l <= low_level, low_level, "stop"), (h >= high_level, high_level, "target")]
        for hit, level, why in (checks[::-1] if target_first else checks):
            leave(alive & hit, level, k, why)

    # time exit: the first open from e + horizon on, else the last close there is
    index = pd.DataFrame(np.where(np.isnan(opens), np.nan, np.arange(n)[:, None]))
    next_day = index.bfill().to_numpy()
    last_close = panel.close.ffill().to_numpy(dtype=float)
    present = panel.close.notna().to_numpy()
    last_day = n - 1 - np.argmax(present[::-1], axis=0)
    rest = np.nonzero(alive)[0]
    later = next_day[e[rest] + horizon, j[rest]]
    found = ~np.isnan(later)
    a, b = rest[found], rest[~found]
    day[a] = later[found].astype(int)
    price[a] = opens[day[a], j[a]]
    day[b] = np.maximum(last_day[j[b]], e[b])
    price[b] = last_close[day[b], j[b]]

    return pd.DataFrame({"date": panel.close.index[t], "symbol": panel.close.columns[j],
                         "entry": entry, "exit": price, "days": day - e, "reason": reason})


def returns(frame: pd.DataFrame, market: MarketConfig) -> pd.DataFrame:
    """Adds `gross` and `net` (commission, sell tax and slippage ticks of a stock)."""
    uppers = np.array([u for u, _ in market.tick_table["stock"]], dtype=float)
    ticks = np.array([x for _, x in market.tick_table["stock"]], dtype=float)

    def slip(p):
        return market.slippage_ticks * ticks[np.minimum(
            np.searchsorted(uppers, p, side="right"), len(ticks) - 1)]

    entry, out = frame["entry"].to_numpy(), frame["exit"].to_numpy()
    c, tax = market.commission_rate, market.sell_tax_rate["stock"]
    paid = (entry + slip(entry)) * (1 + c)
    got = (out - slip(out)) * (1 - c - tax)
    return frame.assign(gross=out / entry - 1, net=got / paid - 1)


def newey_west_t(x, lag: int) -> float:
    """t of the mean with Bartlett-weighted autocovariances up to `lag` (overlapping data)."""
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    n = len(a)
    if n < 2:
        return float("nan")
    d = a - a.mean()
    var = d @ d / n
    for k in range(1, min(lag, n - 1) + 1):
        var += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    if not var > 1e-18:
        return float("nan")
    return float(a.mean() / np.sqrt(var / n))


def summary(frame: pd.DataFrame, hold: pd.DataFrame, horizon: int) -> dict:
    """Figures of one rule's trades; `hold` has the same entries in the same order."""
    extra = frame["net"].to_numpy() - hold["net"].to_numpy()
    by_date = pd.Series(extra, index=frame["date"].to_numpy()).groupby(level=0).mean()
    return {
        "n": len(frame), "days": float(frame["days"].mean()),
        "stopped": float(frame["reason"].eq("stop").mean()),
        "targeted": float(frame["reason"].eq("target").mean()),
        "wins": float((frame["net"] > 0).mean()),
        "gross": float(frame["gross"].mean()), "net": float(frame["net"].mean()),
        "vs_hold": float(by_date.mean()), "t": newey_west_t(by_date.to_numpy(), horizon),
        "by_year": by_date.groupby(by_date.index.year).mean().to_dict(),
    }


def study(panel: Panel, mask: pd.DataFrame, large: pd.DataFrame, market: MarketConfig) -> list:
    """[{group, horizon, rule, ...summary}] over HORIZONS x RULES, all and large."""
    start = pd.Timestamp(load_lab().swing_start)
    mask = mask.copy()
    mask.loc[mask.index < start] = False
    out = []
    for horizon in HORIZONS:
        made = {name: returns(trades(panel, mask, horizon, *rule), market)
                for name, rule in RULES.items()}
        hold = made["hold"]
        row = panel.close.index.get_indexer(hold["date"])
        col = panel.close.columns.get_indexer(hold["symbol"])
        big = large.reindex(index=panel.close.index, columns=panel.close.columns,
                            fill_value=False).to_numpy(dtype=bool)[row, col]
        for group, pick in (("대상 200종목", np.ones(len(hold), dtype=bool)),
                            (f"거래대금 상위 {LARGE}종목", big)):
            for name, frame in made.items():
                if pick.any():
                    out.append({"group": group, "horizon": horizon, "rule": name,
                                **summary(frame[pick], hold[pick], horizon)})
    return out


def _pct(v: float) -> str:
    return "-" if np.isnan(v) else f"{v * 100:.2f}%"


def report(rows: list, start: date, end: date) -> str:
    lines = [
        "# −3%/+6% 점검 (국내)", "",
        f"진입 {start} ~ {end}, 대상인 모든 종목-날짜의 다음 날 시가 매수. 모델 없음. 평균은 거래 1건당이다.",
        "합격 시험이 아니라 사실 확인이다. 표에서 좋아 보이는 줄을 골라 쓰면 과최적화가 된다.", "",
        "- `hold` 기간 보유 · `bracket` −3%/+6% · `stop` −3%만 · `target` +6%만 · `wide` −6%/+12%",
        "- 안 닿으면 H거래일 뒤 시가. 같은 날 둘 다 닿으면 손절(익절 우선 줄은 반대 가정).",
        "- `보유 대비`: 같은 진입을 그냥 보유한 것보다 얼마나 더 벌었나(날짜별 평균). t는 겹침 보정.", "",
    ]
    keys = []
    for r in rows:
        if (r["group"], r["horizon"]) not in keys:
            keys.append((r["group"], r["horizon"]))
    for group, horizon in keys:
        part = [r for r in rows if (r["group"], r["horizon"]) == (group, horizon)]
        lines += [f"## {group}, 최대 {horizon}거래일", "",
                  "| 방식 | 거래 | 평균 보유일 | 손절 | 익절 | 승률 | 비용 전 | 비용 후 | 하루당(비용 후) | 보유 대비 | t |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in part:
            t = "-" if np.isnan(r["t"]) else f"{r['t']:.1f}"
            lines.append(
                f"| {r['rule']} | {r['n']:,} | {r['days']:.1f} | {r['stopped'] * 100:.0f}% "
                f"| {r['targeted'] * 100:.0f}% | {r['wins'] * 100:.0f}% | {_pct(r['gross'])} "
                f"| {_pct(r['net'])} | {_pct(r['net'] / r['days'] if r['days'] else float('nan'))} "
                f"| {_pct(r['vs_hold'])} | {t} |")
        bracket = next(r for r in part if r["rule"] == "bracket")
        years = " · ".join(f"{y} {_pct(v)}" for y, v in sorted(bracket["by_year"].items()))
        lines += ["", f"`bracket`의 연도별 보유 대비: {years}", ""]
    lines += [
        "## 한계",
        "- 일봉 계산이라 하루 안의 순서를 모른다. 두 가정의 차이가 불확실 범위다.",
        "- 앱의 실제 보호 주문(지정가 미체결, 만료)은 반영하지 않았다.",
        "- 상장폐지 직전 폭락이 가격 자료에 없으면 보유 쪽이 실제보다 좋게 나온다.",
        "- 2024-09-05 뒤의 자료는 읽지 않았다.", "",
    ]
    return "\n".join(lines)


def run(path) -> list:
    """Read the stored prices, write the markdown report to `path`, return the rows."""
    lab = load_lab()
    market = load_market("kr")
    panel = load_panel("kr", data.stock_symbols(), lab.history_start, data.CUTOFF)
    mask = data.eligible(panel, listed_only=False)
    value = (panel.close * panel.volume).rolling(lab.adv_window).mean().shift(1)
    large = mask & (value[mask.columns].where(mask).rank(axis=1, ascending=False) <= LARGE)
    rows = study(panel, mask, large, market)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report(rows, lab.swing_start, data.CUTOFF), encoding="utf-8")
    return rows
