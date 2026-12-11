"""Shadow replay of the stored daily scores through two account structures (record only).

`now` is the current AI account structure (10 slots of 500,000, up to 3 entries a day); `ladder`
is the 20-slot variant (20 slots of 250,000, 1 entry a day) that research/path-risk-report-kr.md
found far steadier across start days but could not call better on average. Both read only the
top 20 each stored score file holds and the stored daily bars, and are simulated with the same
code and costs as the research. No order, no account and no AI input reads this; a stored
score is never changed. It adds the part of the weekly scorecard that says how the two
structures would have done on the days we have actually lived through."""
from __future__ import annotations

import json
from datetime import date

import pandas as pd

from autotrade.bot.paths import scores_dir
from autotrade.flows import simulate
from autotrade.study import pathrisk

ACCOUNTS = {"now": pathrisk.account_of(10, 3), "ladder": pathrisk.account_of(20, 1)}
TITLES = {"now": "지금 구조 (10칸·하루 3건)", "ladder": "20칸·하루 1건"}
HORIZON = pathrisk.HORIZON
MIN_DAYS = 2                     # stored score days before a replay says anything


def stored_scores() -> pd.Series:
    """(date, symbol) -> score of every stored score file's top list."""
    tuples, values = [], []
    folder = scores_dir()
    for path in sorted(folder.glob("*.json")) if folder.exists() else []:
        body = json.loads(path.read_text(encoding="utf-8"))
        for row in body.get("top", []):
            tuples.append((pd.Timestamp(body["asof"]), str(row["symbol"])))
            values.append(float(row["score"]))
    index = pd.MultiIndex.from_tuples(tuples, names=["date", "symbol"])
    return pd.Series(values, index=index, dtype=float)


def replay(scores: pd.Series, panel, costs) -> dict[str, dict]:
    out = {}
    for name, account in ACCOUNTS.items():
        result = simulate.run(scores, panel, costs, account, HORIZON, "time")
        equity = result.equity.astype(float)
        full = pd.concat([pd.Series([float(account.capital)]), equity.reset_index(drop=True)],
                         ignore_index=True)
        skipped = result.skipped
        reasons = (skipped["reason"].value_counts().to_dict() if len(skipped) else {})
        out[name] = {"capital": account.capital, "value": float(full.iloc[-1]),
                     "rate": float(full.iloc[-1] / account.capital - 1),
                     "drawdown": float((1 - full / full.cummax()).max()),
                     "buys": int(len(result.fills)), "skipped": reasons,
                     "days": int(len(equity))}
    return out


def section(today: date | None) -> str:
    """The text block for the weekly scorecard ('' never: it always says something)."""
    from autotrade.config import load_lab
    from autotrade.data.store import load_panel
    from autotrade.flows import evaluate

    scores = stored_scores()
    days = scores.index.get_level_values("date").unique()
    if len(days) < MIN_DAYS:
        return "구조 비교(기록): 저장된 점수가 모자랍니다. 며칠 더 쌓이면 보여 드립니다.\n"
    symbols = sorted(set(scores.index.get_level_values("symbol")))
    panel = load_panel("kr", symbols, (days.min() - pd.Timedelta(days=10)).date(),
                       today or date.today())
    got = replay(scores, panel, evaluate._costs(panel))
    lines = [f"구조 비교(기록, 저장된 점수 {len(days)}일을 같은 규칙으로 되돌려 계산한 값이며 "
             "실제 계좌가 아닙니다. 주문과 연결되지 않습니다):"]
    for name, r in got.items():
        why = ", ".join(f"{k} {v}" for k, v in sorted(r["skipped"].items())) or "없음"
        lines.append(f"  {TITLES[name]}: 수익 {r['rate'] * 100:+.1f}% · 최대 낙폭 "
                     f"{r['drawdown'] * 100:.1f}% · 매수 {r['buys']}건 · 못 산 사유 {why}")
    lines.append("  ※ 점수 상위 20곳만 저장돼 있어 20칸 쪽은 후보가 조금 모자랄 수 있습니다.")
    return "\n".join(lines) + "\n"
