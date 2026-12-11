"""Famous strategies (Greenblatt, Piotroski, Antonacci, O'Neil, Lynch, two extras) on the
combined model's footing: same universe, account, costs, 20-day hold and periods.
Definitions are fixed in docs/superpowers/specs/2026-12-10-famous-strategies-design.md
before any result; each strategy runs once per period. Nothing is written to research/
logs; the runner script prints aggregate figures only (no symbols, no prices)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd

from autotrade.data.store import data_root, load_bars
from autotrade.flows import data, evaluate, simulate
from autotrade.study import combined, fundamentals, us_stocks
from autotrade.types import Panel

HORIZON = 20
STALE_DAYS = fundamentals.STALE_DAYS          # annual statements: 450 calendar days
QUARTER_STALE_DAYS = 200                      # a quarterly report until the next (or ~6 months)
KRX_FROM = date(2018, 1, 1)                   # 250 rows of share history before 2019-07
ISSUE_TOLERANCE = 0.01                        # Piotroski EQ_OFFER: share change above 1%
GROWTH = 1.25                                 # O'Neil: +25%
NEAR_HIGH = 0.85                              # O'Neil N: within 15% of the 52-week high
RS_MIN = 0.80                                 # O'Neil L: relative strength rating >= 80
F_MIN = 5                                     # Piotroski "high": 5 or 6 of the 6 buildable
VALUE_FIFTH = 0.80                            # Piotroski: top book-to-market quintile
PEG_MAX = 1.0                                 # Lynch: PEG below 1
INST_DAYS = 60
STRATEGIES = ("magic_formula", "piotroski", "dual_momentum", "canslim", "canslim_relaxed",
              "peg", "low_volatility", "value_momentum")
NAMES = {"magic_formula": "마법공식(그린블랫)", "piotroski": "피오트로스키 F점수",
         "dual_momentum": "이중 모멘텀(안토나치)", "canslim": "CANSLIM(오닐, 일부)",
         "canslim_relaxed": "CANSLIM 완화(A=최근 1년)",
         "peg": "PEG(린치)", "low_volatility": "저변동성(추가)",
         "value_momentum": "가치+모멘텀(아스니스, 추가)", "combined": "결합 모델(재계산)"}


# ---------------------------------------------------------------- point-in-time inputs
def krx_pivot(rows: pd.DataFrame, dates: pd.DatetimeIndex, symbols: list[str],
              column: str) -> pd.DataFrame:
    """One KRX column on the panel grid (date x symbol); a missing day stays NaN."""
    wide = rows.pivot_table(index="date", columns="symbol", values=column, aggfunc="last")
    return wide.reindex(index=dates, columns=symbols).astype(float)


def load_krx(end: date) -> pd.DataFrame:
    """KRX daily snapshots (KOSPI and KOSDAQ: market cap, listed shares) dated in
    [KRX_FROM, end]. Read only; nothing is fetched."""
    parts = []
    for service in ("stk", "ksq"):
        for file in sorted((data_root() / "kr" / "krx_api" / service).glob("*.parquet")):
            if f"{KRX_FROM:%Y%m%d}" <= file.stem <= f"{end:%Y%m%d}":
                parts.append(pd.read_parquet(file, columns=["date", "symbol", "mktcap",
                                                             "shares"]))
    if not parts:
        raise ValueError("no KRX snapshots stored under data/kr/krx_api")
    out = pd.concat(parts, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    out["symbol"] = out["symbol"].astype(str)
    return out[out["mktcap"] > 0]


def share_change(mktcap: pd.DataFrame, adjusted: pd.DataFrame, n: int) -> pd.DataFrame:
    """Share count change over n rows net of splits and bonus issues: market-cap ratio over
    split-adjusted price ratio, minus 1."""
    return (mktcap / mktcap.shift(n)) / (adjusted / adjusted.shift(n)) - 1


def with_previous(table: pd.DataFrame) -> pd.DataFrame:
    """Annual rows with figures of the same symbol's earlier years (_1, _2, _3)."""
    take = {1: ["net_income", "assets", "liabilities", "op_income", "op_income_prev"],
            2: ["op_income", "op_income_prev"], 3: ["net_income"]}
    out = table.copy()
    for lag, columns in take.items():
        earlier = table[["symbol", "year", *columns]].copy()
        earlier["year"] = earlier["year"] + lag
        earlier = earlier.drop_duplicates(["symbol", "year"], keep="last")
        out = out.merge(earlier.rename(columns={c: f"{c}_{lag}" for c in columns}),
                        on=["symbol", "year"], how="left")
    return out


def as_of(table: pd.DataFrame, dates: pd.DatetimeIndex, symbols: list[str],
          names: list[str], stale_days: int = STALE_DAYS) -> dict[str, pd.DataFrame]:
    """{column: date x symbol}: a row is used from the trading day after `rcept_date` for
    `stale_days`; a later filing of an older `year` never replaces a newer one (the rule of
    fundamentals.factors)."""
    wide = {name: np.full((len(dates), len(symbols)), np.nan) for name in names}
    column = {s: j for j, s in enumerate(symbols)}
    for symbol, group in table.groupby("symbol"):
        j = column.get(symbol)
        if j is None:
            continue
        newest = -np.inf
        for r in group.sort_values(["rcept_date", "year"]).to_dict("records"):
            if r["year"] < newest:
                continue
            newest = r["year"]
            start = dates.searchsorted(r["rcept_date"], side="right")
            stop = dates.searchsorted(r["rcept_date"] + pd.Timedelta(days=stale_days),
                                      side="right")
            for name in names:
                wide[name][start:stop, j] = r[name]
    return {name: pd.DataFrame(v, index=dates, columns=symbols) for name, v in wide.items()}


def statement_signals(t: pd.DataFrame) -> pd.DataFrame:
    """Row-level: f_stmt (Piotroski's five buildable statement signals, 0-5), a_ok (O'Neil
    A: operating profit +25% in each of the last three years), ni_cagr (3-year net income
    growth for Lynch's PEG). NaN when an input is missing."""
    def pos(s):
        return s.where(s > 0)

    roa, roa_1 = t["net_income"] / pos(t["assets"]), t["net_income_1"] / pos(t["assets_1"])
    lev, lev_1 = t["liabilities"] / pos(t["assets"]), t["liabilities_1"] / pos(t["assets_1"])
    margin = t["op_income"] / pos(t["revenue"])
    margin_1 = t["op_income_prev"] / pos(t["revenue_prev"])
    turn, turn_1 = t["revenue"] / pos(t["assets"]), t["revenue_prev"] / pos(t["assets_1"])
    parts = [(roa, roa > 0), (pd.concat([roa, roa_1], axis=1), roa > roa_1),
             (pd.concat([lev, lev_1], axis=1), lev < lev_1),
             (pd.concat([margin, margin_1], axis=1), margin > margin_1),
             (pd.concat([turn, turn_1], axis=1), turn > turn_1)]
    known = np.logical_and.reduce([p[0].notna().to_numpy().reshape(len(t), -1).all(axis=1)
                                   for p in parts])
    f = sum(p[1].astype(float) for p in parts).where(known)

    def grew(now, before):
        ok = (now > 0) & (before > 0) & (now >= GROWTH * before)
        return ok.astype(float).where(now.notna() & before.notna())

    years = [grew(t["op_income"], t["op_income_prev"]),
             grew(t["op_income_1"], t["op_income_prev_1"]),
             grew(t["op_income_2"], t["op_income_prev_2"])]
    a_ok = pd.concat(years, axis=1).min(axis=1, skipna=False)
    a1_ok = years[0]
    both = (t["net_income"] > 0) & (t["net_income_3"] > 0)
    cagr = ((t["net_income"] / t["net_income_3"]) ** (1 / 3) - 1).where(both)
    return t.assign(f_stmt=f, a_ok=a_ok, a1_ok=a1_ok, ni_cagr=cagr)


# ---------------------------------------------------------------- strategies
# Each returns (score, known): date x symbol frames. score NaN = not a candidate that day;
# known = every input of the strategy exists (the random baseline's own universe).
def _rank(values: pd.DataFrame, where: pd.DataFrame) -> pd.DataFrame:
    return values.where(where).rank(axis=1, pct=True)


def magic_formula(x) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = x.stat
    ev = x.mktcap + s["liabilities"]
    ey = s["op_income"] / ev
    roc = s["op_income"] / s["assets"].where(s["assets"] > 0)
    known = x.mask & ey.notna() & roc.notna()
    return (_rank(ey, known) + _rank(roc, known)).where(known), known


def piotroski(x) -> tuple[pd.DataFrame, pd.DataFrame]:
    bm = x.stat["equity"].where(x.stat["equity"] > 0) / x.mktcap
    issued = (x.share_chg > ISSUE_TOLERANCE).astype(float).where(x.share_chg.notna())
    f = x.stat["f_stmt"] + (1 - issued)
    known = x.mask & bm.notna() & f.notna()
    bm_rank = _rank(bm, known)
    cheap = known & (bm_rank > VALUE_FIFTH)
    pick = cheap & (f >= F_MIN)
    return (f + bm_rank * 0.1).where(pick), known          # ties on F: higher book/market


def _market(series: pd.Series, like: pd.DataFrame) -> pd.DataFrame:
    on = series.reindex(like.index).fillna(False).astype(bool).to_numpy()
    return pd.DataFrame(np.repeat(on[:, None], like.shape[1], axis=1), index=like.index,
                        columns=like.columns)


def dual_momentum(x) -> tuple[pd.DataFrame, pd.DataFrame]:
    known = x.mask & x.ret_250.notna()
    on = _market(x.market_ret_250 > 0, known)
    return x.ret_250.where(known & on), known


def canslim(x, annual: str = "a_ok") -> tuple[pd.DataFrame, pd.DataFrame]:
    s = x.stat
    known = (x.mask & x.ret_250.notna() & x.q_op.notna() & x.q_op_prev.notna()
             & s[annual].notna() & x.high_250.notna() & x.inst_60.notna())
    rs = _rank(x.ret_250, x.mask & x.ret_250.notna())
    c = (x.q_op > 0) & (x.q_op_prev > 0) & (x.q_op >= GROWTH * x.q_op_prev)
    a = s[annual] == 1
    n = x.close >= NEAR_HIGH * x.high_250
    i = x.inst_60 > 0
    m = _market(x.market_above_200, known)
    return rs.where(known & c & a & n & (rs >= RS_MIN) & i & m), known


def canslim_relaxed(x) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CANSLIM with A cut to the latest year (+25%): the full rule leaves almost no
    candidate in this universe (fixed from coverage, before any return)."""
    return canslim(x, "a1_ok")


def peg(x) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = x.stat
    known = x.mask & x.mktcap.notna() & s["net_income"].notna()
    pe = x.mktcap / s["net_income"].where(s["net_income"] > 0)
    ratio = pe / (s["ni_cagr"].where(s["ni_cagr"] > 0) * 100)
    return (-ratio).where(known & (ratio < PEG_MAX)), known


def low_volatility(x) -> tuple[pd.DataFrame, pd.DataFrame]:
    known = x.mask & x.vol_250.notna()
    return (-x.vol_250).where(known), known


def value_momentum(x) -> tuple[pd.DataFrame, pd.DataFrame]:
    bm = x.stat["equity"].where(x.stat["equity"] > 0) / x.mktcap
    known = x.mask & bm.notna() & x.ret_12_1.notna()
    return ((_rank(bm, known) + _rank(x.ret_12_1, known)) / 2).where(known), known


# ---------------------------------------------------------------- building the inputs
def build(panel: Panel, flows: dict[str, pd.DataFrame], mask: pd.DataFrame,
          end: date) -> SimpleNamespace:
    """Every input on the panel grid, nothing dated after `end`."""
    dates, symbols = panel.close.index, list(panel.close.columns)
    cut = pd.Timestamp(end)
    krx = load_krx(end)
    mktcap = krx_pivot(krx, dates, symbols, "mktcap")
    table = fundamentals.load()
    table = statement_signals(with_previous(table))
    table = table[table["rcept_date"] <= cut]
    stat = as_of(table, dates, symbols,
                 ["op_income", "net_income", "assets", "liabilities", "equity", "f_stmt",
                  "a_ok", "a1_ok", "ni_cagr"])
    quarters = pd.read_parquet(data_root() / "kr" / "quarters.parquet")
    quarters = quarters[quarters["filed_date"] <= cut].sort_values(["symbol", "filed_date",
                                                                     "rcept_no"])
    quarters = quarters.assign(rcept_date=quarters["filed_date"],
                               year=quarters.groupby("symbol").cumcount())
    q = as_of(quarters, dates, symbols, ["op", "op_prev"], QUARTER_STALE_DAYS)
    inst = pd.DataFrame(np.nan, index=dates, columns=symbols)
    for symbol, f in flows.items():
        if symbol in inst.columns and "institution.netBuyVolume" in f.columns:
            net = f["institution.netBuyVolume"].reindex(dates)
            inst[symbol] = net.rolling(INST_DAYS, min_periods=INST_DAYS * 2 // 3).sum()
    close = panel.close
    daily = close.pct_change(fill_method=None)
    bars = load_bars("kr", evaluate.INDEX_SYMBOL)
    market = bars["close"].loc[bars.index <= cut].reindex(dates).ffill()
    return SimpleNamespace(
        mask=mask, close=close, mktcap=mktcap, stat=stat, q_op=q["op"], q_op_prev=q["op_prev"],
        share_chg=share_change(mktcap, close, 250), inst_60=inst,
        ret_250=close / close.shift(250) - 1,
        ret_12_1=close.shift(21) / close.shift(250) - 1,
        vol_250=daily.rolling(250, min_periods=200).std(),
        high_250=panel.high.rolling(250, min_periods=200).max(),
        market_ret_250=market / market.shift(250) - 1,
        market_above_200=market > market.rolling(200, min_periods=200).mean())


def stack(score: pd.DataFrame, mask: pd.DataFrame, start: date, end: date) -> pd.Series:
    rows = (score.index >= pd.Timestamp(start)) & (score.index <= pd.Timestamp(end))
    out = score.loc[rows].where(mask.loc[rows]).stack().dropna()
    out.index.names = ["date", "symbol"]
    return out


# ---------------------------------------------------------------- accounts
def padded(result, capital: float, days: pd.DatetimeIndex) -> SimpleNamespace:
    """The equity on every day of the fixed window: cash before the first entry."""
    equity = result.equity.astype(float).reindex(days).ffill().fillna(capital)
    return SimpleNamespace(equity=equity.rename("equity"), fills=result.fills)


def window(panel: Panel, start: date, end: date) -> pd.DatetimeIndex:
    """Trading days of a period's account: the day after the first signal day to `end`."""
    idx = panel.close.index
    return idx[(idx > pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]


def account(scores: pd.Series, panel: Panel, costs, start: date, end: date) -> dict:
    result = simulate.run(scores, panel, costs, simulate.SIGNAL, HORIZON, "time", end=end)
    return evaluate._figures(padded(result, simulate.SIGNAL.capital,
                                    window(panel, start, end)), simulate.SIGNAL.capital)


def random_annuals(known: pd.DataFrame, panel: Panel, costs, start: date, end: date,
                   runs: int) -> list[float]:
    rows = (known.index >= pd.Timestamp(start)) & (known.index <= pd.Timestamp(end))
    part = known.loc[rows]
    return [account(us_stocks.random_scores(part, seed), panel, costs, start, end)["annual"]
            for seed in range(runs)]


@dataclass(frozen=True)
class Period:
    name: str
    start: date
    end: date


PERIODS = (Period("train", evaluate.TRAIN_PREDICT_FROM, evaluate.TRAIN[1]),
           Period("valid", evaluate.VALID[0], evaluate.VALID[1]))


def coverage(x, start: date, end: date) -> dict[str, dict]:
    """Candidates per day (no returns): mean, share of days with fewer than 10, with none."""
    out = {}
    for name in STRATEGIES:
        score, known = globals()[name](x)
        rows = (score.index >= pd.Timestamp(start)) & (score.index <= pd.Timestamp(end))
        n = score.loc[rows].where(x.mask.loc[rows]).notna().sum(axis=1)
        k = known.loc[rows].sum(axis=1)
        out[name] = {"mean": float(n.mean()), "under_10": float((n < 10).mean()),
                     "none": float((n == 0).mean()), "known_mean": float(k.mean())}
    return out


def run_period(period: Period, runs: int, log=print) -> dict:
    """Every strategy, the recomputed combined model and their random baselines on one
    period. Aggregate figures only."""
    panel, X, mask = combined.inputs(period.end)
    _, flows = data.load_research()
    flows = {s: f.loc[f.index <= pd.Timestamp(period.end)] for s, f in flows.items()}
    costs = evaluate._costs(panel)
    x = build(panel, flows, mask, period.end)
    days = window(panel, period.start, period.end)
    index_total = evaluate._total(evaluate._index_returns(days))
    out = {"period": period.name, "start": str(period.start), "end": str(period.end),
           "days": len(days), "index_annual": evaluate._annual(index_total, len(days)),
           "coverage": coverage(x, period.start, period.end), "rows": {}}
    universe_random = random_annuals(mask, panel, costs, period.start, period.end, runs)
    out["universe_random_median"] = float(np.median(universe_random))
    out["universe_random_p95"] = float(np.percentile(universe_random, 95))
    for name in STRATEGIES:
        score, known = globals()[name](x)
        got = evaluate._plain(account(stack(score, mask, period.start, period.end), panel,
                                      costs, period.start, period.end))
        randoms = random_annuals(known, panel, costs, period.start, period.end, runs)
        out["rows"][name] = {**got, "random_median": float(np.median(randoms)),
                             "random_p95": float(np.percentile(randoms, 95)),
                             "random_runs": runs}
        log(f"{period.name} {name}: annual {got['annual']:.3f}")
    scores = combined._scores(panel, X, mask, period.start, period.end)
    got = evaluate._plain(account(scores, panel, costs, period.start, period.end))
    out["rows"]["combined"] = {**got, "random_median": out["universe_random_median"],
                               "random_p95": out["universe_random_p95"], "random_runs": runs}
    log(f"{period.name} combined: annual {got['annual']:.3f}")
    return out
