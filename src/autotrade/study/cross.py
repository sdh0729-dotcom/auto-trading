"""What buying golden crosses did in the past, two ways out. A description for the page of the
auto-buy rule, not a pass test: docs/superpowers/specs/2026-12-05-cross-past-test.md."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from autotrade.config import load_lab
from autotrade.data.store import load_panel
from autotrade.flows import data, evaluate, simulate
from autotrade.types import Panel

START, END = date(2020, 7, 1), date(2022, 7, 7)
SHORT, LONG = 5, 20
STOP, TAKE = 0.06, 0.12
NEVER = 10**6                    # no time exit
EXITS = {"bracket": "손절 −6% / 익절 +12%", "dead_cross": "데드크로스"}


def crosses(close: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(golden, dead): date x symbol, True on the day the 5-day line of closes went over /
    under the 20-day line. Days without a close are left out of both lines."""
    golden = pd.DataFrame(False, index=close.index, columns=close.columns)
    dead = golden.copy()
    for symbol in close.columns:
        own = close[symbol].dropna()
        short, long = own.rolling(SHORT).mean(), own.rolling(LONG).mean()
        gap = (short - long).where(long.notna())
        before = gap.shift(1)
        golden.loc[own.index, symbol] = ((gap > 1e-9) & (before <= 1e-9)).to_numpy()
        dead.loc[own.index, symbol] = ((gap < -1e-9) & (before >= -1e-9)).to_numpy()
    return golden, dead


def _figures(result, capital: float) -> dict:
    out = evaluate._plain(evaluate._figures(result, capital))
    pnl = result.fills["net_pnl"].to_numpy(dtype=float)
    out["wins"] = float((pnl > 0).mean()) if len(pnl) else float("nan")
    return out


def study(panel: Panel, mask: pd.DataFrame, costs, value: pd.DataFrame,
          start: date = START, end: date = END) -> tuple[dict, pd.DatetimeIndex]:
    """({exit: figures}, the traded days). `value` ranks the signals of a day."""
    golden, dead = crosses(panel.close)
    chosen = golden & mask.reindex(index=golden.index, columns=golden.columns,
                                   fill_value=False).astype(bool)
    chosen.loc[(chosen.index < pd.Timestamp(start)) | (chosen.index > pd.Timestamp(end))] = False
    scores = value.reindex(index=chosen.index, columns=chosen.columns).where(chosen).stack()
    scores.index.names = ["date", "symbol"]
    made = {
        "bracket": simulate.run(scores, panel, costs, simulate.SIGNAL, NEVER, "bracket",
                                end=end, stop=STOP, target=TAKE),
        "dead_cross": simulate.run(scores, panel, costs, simulate.SIGNAL, NEVER, "time",
                                   end=end, sell_signal=dead),
    }
    days = made["bracket"].equity.index
    return {k: _figures(v, simulate.SIGNAL.capital) for k, v in made.items()}, days


def _pct(v: float) -> str:
    return "-" if pd.isna(v) else f"{v * 100:.1f}%"


def report(rows: dict, index: dict) -> str:
    lines = [
        "# 골든크로스 매수 과거 시험 (국내, 설명용 · **검증 안 됨**)", "",
        f"{START} ~ {END}. 그날 거래대금 상위 200종목에서 골든크로스(5일선이 20일선 위로)가 난 다음 날 "
        "시가 매수. 500만 원, 10종목, 비용 포함. 합격 시험이 아니다.", "",
        "| 파는 방법 | 총수익 | 연환산 | 최대 낙폭 | 거래 | 승률 | 손익비 |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, label in EXITS.items():
        r = rows[key]
        lines.append(f"| {label} | {_pct(r['total'])} | {_pct(r['annual'])} | {_pct(r['mdd'])} "
                     f"| {r['n_trades']} | {_pct(r['wins'])} | {r['profit_factor']:.2f} |")
    lines += [
        f"| 비교: KODEX200 보유 | {_pct(index['total'])} | {_pct(index['annual'])} "
        f"| {_pct(index['mdd'])} | - | - | - |", "",
        "## 한계",
        "- 한 기간의 결과 하나다. 좋아 보여도 앞으로의 성과를 뜻하지 않는다.",
        "- 앱의 자동 매수는 바구니 종목만, 작은 금액으로 산다. 이 시험의 대상·계좌와 다르다.",
        "- 일봉 계산이라 하루 안의 순서를 모른다(같은 날 둘 다 닿으면 손절).",
        "- 2024-09-05 뒤의 자료는 읽지 않았다.", "",
    ]
    return "\n".join(lines)


def run(path: Path) -> dict:
    """Read the stored prices, write the report to `path`, return the rows."""
    lab = load_lab()
    panel = load_panel("kr", data.stock_symbols(), lab.history_start, data.CUTOFF)
    panel = panel.slice(date(1900, 1, 1), END)
    mask = data.eligible(panel, listed_only=False)
    value = (panel.close * panel.volume).rolling(lab.adv_window, min_periods=1).mean()
    rows, days = study(panel, mask, evaluate._costs(panel), value)
    returns = evaluate._index_returns(days)
    equity = (1 + returns).cumprod()
    index = {"total": float(equity.iloc[-1] - 1),
             "annual": evaluate._annual(float(equity.iloc[-1] - 1), len(returns)),
             "mdd": evaluate.max_drawdown(pd.concat([pd.Series([1.0]), equity]))}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report(rows, index), encoding="utf-8")
    return rows
