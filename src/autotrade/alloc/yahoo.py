"""Yahoo (yfinance) data for reproducing the alloc train run without Toss keys (spec 6.9).

Reproduction only: no decision, period record or experiment-log row ever uses it. It needs
no .env, data/ directory, research/ file or config/synced.yaml, and writes only under
<alloc cache>/yahoo/ (alloc cache: ~/.cache/autotrade-alloc, env AUTOTRADE_ALLOC_CACHE):
prices/ and dividends/, apart from the Toss path's dividend caches.

A response can be cut short without being empty. A price cache is stamped as covering a
requested end only when its last bar is within MAX_GAP_DAYS of it (else only through that
bar, so a later run refetches), a refetch lacking any cached date never replaces the cache,
and incomplete_symbols lists what a panel is missing.

Prices are yfinance's daily bars with auto_adjust=False: split-adjusted, not
dividend-adjusted (`Adj Close` is not used: total_log_returns adds the dividends itself).
Stocks are a fixed list of 30 *current* US large caps (config key `yahoo_stocks`), so the
stock universe is survivorship-biased: delisted or shrunken names cannot enter it.

The yahoo_* keys of config/alloc/us.yaml hold the path's own defaults: the stock list, the
train period (Toss path: research/periods-swing-us.json) and the commission rate (Toss
path: config/synced.yaml).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from autotrade import pipeline
from autotrade.alloc import dividends as dv
from autotrade.alloc.config import load_alloc_config
from autotrade.config import ConfigError, _config_root, _read
from autotrade.data.store import CALENDAR_MIN_SHARE, PRICE_COLUMNS, write_parquet_atomic
from autotrade.types import META_COLUMNS, Panel

MARKET = "us"       # the only market with an alloc config and a Yahoo stock list
MAX_GAP_DAYS = 7    # calendar days: more than any ordinary market closure
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class YahooConfig:
    stocks: list[str]
    train: tuple[date, date]
    commission_rate: float      # per side, a fraction (an assumption, not a synced rate)


def load_yahoo_config(market: str = MARKET) -> YahooConfig:
    d = _read(_config_root() / "alloc" / f"{market}.yaml")
    try:
        t0, t1 = (date.fromisoformat(str(x)) for x in d["yahoo_train"])
        stocks = [str(s) for s in d["yahoo_stocks"]]
        rate = float(d["yahoo_commission_rate"])
        if not t0 < t1:
            raise ValueError(f"yahoo_train must be [start, end] with start < end: {t0}, {t1}")
        if not stocks or len(set(stocks)) != len(stocks):
            raise ValueError("yahoo_stocks must be a non-empty list without duplicates")
        if not 0 <= rate < pipeline.MAX_COMMISSION:
            raise ValueError(f"yahoo_commission_rate must be a fraction, got {rate}")
    except (KeyError, TypeError, ValueError) as e:
        raise ConfigError(f"invalid yahoo settings in the alloc config for {market}: "
                          f"{e!r}") from e
    return YahooConfig(stocks, (t0, t1), rate)


def price_dir() -> Path:
    return dv.cache_dir() / "yahoo" / "prices"


def dividend_dir() -> Path:
    return dv.cache_dir() / "yahoo" / "dividends"


def yahoo_meta(symbols: list[str]) -> pd.DataFrame:
    """META_COLUMNS rows for `symbols`: product etf (the config's ETFs and cash) or stock
    (`yahoo_stocks`); any other symbol is an error."""
    cfg = load_alloc_config(MARKET)
    etfs = set(cfg.etfs) | {cfg.cash}
    stocks = set(load_yahoo_config(MARKET).stocks)
    unknown = [s for s in symbols if s not in etfs | stocks]
    if unknown:
        raise pipeline.LabError(f"not in the Yahoo ETF / stock lists of config/alloc/"
                                f"{MARKET}.yaml: {', '.join(unknown)}")
    etf = [s in etfs for s in symbols]
    meta = pd.DataFrame({
        "name": list(symbols),
        "security_type": ["ETF" if e else "STOCK" for e in etf],
        "product": ["etf" if e else "stock" for e in etf],
        "is_common_share": [not e for e in etf],
        "delisted": False,
        "source": "yahoo",
        "leverage_factor": [1.0 if e else np.nan for e in etf],
        "english_name": None,
    }, index=pd.Index(list(symbols), name="symbol"))
    return meta[META_COLUMNS]


def _fetch_ohlcv(sym: str, start: date, end: date) -> pd.DataFrame:
    """yfinance's daily bars over [start, end] (yfinance's own `end` is exclusive)."""
    import yfinance  # lazy: optional `alloc` extra

    return yfinance.Ticker(dv.yf_symbol(sym)).history(
        start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
        auto_adjust=False, actions=False)


def _normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """PRICE_COLUMNS on a tz-naive date index; rows without a close are dropped."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS, index=pd.DatetimeIndex([], name="date"),
                            dtype=float)
    idx = pd.DatetimeIndex(raw.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)       # keeps the exchange's local date
    out = pd.DataFrame({c: raw[c.capitalize()].to_numpy(dtype=float) for c in PRICE_COLUMNS},
                       index=pd.DatetimeIndex(idx.normalize(), name="date"))
    out = out[out["close"].notna()]
    return out[~out.index.duplicated(keep="last")].sort_index()


def _last_closed_day(end: date) -> date:
    """`end`, but never today or later: today's bar may still be forming."""
    return min(end, date.today() - timedelta(days=1))


def _load_symbol(sym: str, start: date, end: date) -> pd.DataFrame | None:
    """The symbol's bars in [start, end]: from the cache when it was fetched for a range
    covering this one (no network), else fetched over the union of both ranges and cached.
    None when the fetch fails or returns nothing (not cached: a later run retries). A
    response lacking cached dates is discarded and the cached bars are returned (partial);
    one ending early is cached as covering only through its last bar."""
    path = price_dir() / f"{sym}.parquet"
    lo, hi, old = start, end, None
    if path.exists():
        old = pd.read_parquet(path)
        c0, c1 = (date.fromisoformat(old.attrs[k]) for k in ("start", "end"))
        if c0 <= start and end <= c1:
            return old.loc[pd.Timestamp(start):pd.Timestamp(end)]
        lo, hi = min(c0, start), max(c1, end)
    try:
        df = _normalize(_fetch_ohlcv(sym, lo, hi))
    except ImportError as e:
        raise pipeline.LabError("yfinance is not installed: install the alloc extra "
                                "(`uv sync --extra alloc`)") from e
    except Exception as e:
        log.warning("price fetch failed for %s: %r", sym, e)
        return None
    if df.empty:
        return None
    if old is not None:
        lost = old.index.difference(df.index)
        if len(lost):       # never mixed: a split between fetches rescales the history
            log.warning("%s: the new Yahoo response lacks %d cached dates (first %s): kept "
                        "the old cache and used it (delete %s to refetch from scratch)", sym,
                        len(lost), lost[0].date(), path)
            return old.loc[pd.Timestamp(start):pd.Timestamp(end)]
    covered, last = _last_closed_day(hi), df.index[-1].date()
    if (covered - last).days > MAX_GAP_DAYS:
        log.warning("%s: Yahoo's prices end %s, requested through %s: cached only through "
                    "the last bar (a later run refetches)", sym, last, covered)
        covered = last
    df.attrs = {"start": lo.isoformat(), "end": covered.isoformat()}
    write_parquet_atomic(df, path)
    return df.loc[pd.Timestamp(start):pd.Timestamp(end)]


def _trading_days(frames: list[pd.DataFrame]) -> pd.DatetimeIndex:
    """The dates on which at least CALENDAR_MIN_SHARE of the symbols whose history spans
    the date have a bar (a stray bar cannot punch holes into every other symbol)."""
    union = pd.DatetimeIndex(sorted(set().union(*(f.index for f in frames))), name="date")
    present, active = np.zeros(len(union)), np.zeros(len(union))
    for f in frames:
        present += union.isin(f.index)
        active += (union >= f.index[0]) & (union <= f.index[-1])
    return union[present >= CALENDAR_MIN_SHARE * active]


def incomplete_symbols(panel: Panel, start, end) -> dict[str, str]:
    """{symbol: what is missing} for a yahoo_panel over [start, end]: any symbol whose last
    bar is more than MAX_GAP_DAYS before the end, and an ETF (cash included) whose first bar
    is that much after the start (a stock's late first bar can be its listing date)."""
    s = pd.Timestamp(start).date()
    e = _last_closed_day(pd.Timestamp(end).date())
    out = {}
    for sym in panel.close.columns:
        close = panel.close[sym].dropna()
        if close.empty:         # only stray dates, all outside the panel's calendar
            out[sym] = "no bars"
            continue
        first, last = close.index[0].date(), close.index[-1].date()
        why = []
        if panel.meta.loc[sym, "product"] == "etf" and (first - s).days > MAX_GAP_DAYS:
            why.append(f"starts {first}")
        if (e - last).days > MAX_GAP_DAYS:
            why.append(f"ends {last}")
        if why:
            out[sym] = ", ".join(why)
    return out


def yahoo_panel(symbols: list[str], start, end) -> Panel:
    """Daily OHLCV panel over [start, end] (inclusive) from the Yahoo cache / yfinance, with
    yahoo_meta. Symbols whose fetch fails or has no bar in the range are left out of the
    columns (the caller lists them: requested minus panel.symbols); partial ones stay
    (incomplete_symbols lists them)."""
    s, e = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    frames: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = _load_symbol(sym, s, e)
        if df is not None and not df.empty:
            frames[sym] = df
    cols = list(frames)
    index = (_trading_days(list(frames.values())) if frames
             else pd.DatetimeIndex([], name="date"))

    def wide(col: str) -> pd.DataFrame:
        return pd.DataFrame({c: frames[c][col] for c in cols}, index=index, columns=cols,
                            dtype=float)

    return Panel(*(wide(c) for c in PRICE_COLUMNS), yahoo_meta(cols), index)
