from __future__ import annotations

import contextlib
import contextvars
import os
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from autotrade.types import META_COLUMNS, Market, Panel

PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
DAILY_COLUMNS = PRICE_COLUMNS + ["source"]
CALENDAR_WINDOW_DAYS = 10     # a symbol counts as active on d if it has a bar within +-10 days
CALENDAR_MIN_SHARE = 0.5      # d is a trading day if >= 50% of the active symbols have a bar


def data_root() -> Path:
    from autotrade.config import env_path, repo_root

    return env_path("AUTOTRADE_DATA", repo_root() / "data")


MODES = ("paper", "live")


_MODE: contextvars.ContextVar[str | None] = contextvars.ContextVar("autotrade_mode", default=None)


@contextlib.contextmanager
def use_mode(mode: str):
    """Run the code inside as the paper or the live app, whatever the process default is. One
    process serves both (`lab app run`): each request of the live app, and the live engine's
    thread, run inside `use_mode("live")`. A thread started inside inherits nothing: it must
    enter the mode itself."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)} (got {mode!r})")
    token = _MODE.set(mode)
    try:
        yield
    finally:
        _MODE.reset(token)


def app_mode() -> str:
    """"paper" (default) or "live": which app the running code is. Set by `use_mode`, else by
    `lab app run --mode live` / the environment variable AUTOTRADE_MODE; anything else is an
    error, never a silent fallback to a different mode."""
    chosen = _MODE.get()
    if chosen is not None:
        return chosen
    value = os.environ.get("AUTOTRADE_MODE", "").strip() or "paper"
    if value not in MODES:
        raise ValueError(f"AUTOTRADE_MODE must be one of {', '.join(MODES)} (got {value!r})")
    return value


def app_dir() -> Path:
    """Where the app keeps its own files (password, ledger, limits, stop flag, rules). The paper
    app and the live app each have their own folder and share nothing in it; market data, the
    AI accounts (data/bot) and the logs stay under `data_root()` for both.
    AUTOTRADE_APP_DIR overrides the folder (tests)."""
    from autotrade.config import env_path

    if os.environ.get("AUTOTRADE_APP_DIR"):
        return env_path("AUTOTRADE_APP_DIR", data_root())
    return data_root() / "app" if app_mode() == "paper" else data_root() / "live" / "app"


def auth_dir() -> Path:
    """Where the login (password, session key) lives: the same for the paper and the live app,
    so that one login opens both. The PIN, not the login, is the live app's own gate."""
    from autotrade.config import env_path

    if os.environ.get("AUTOTRADE_APP_DIR"):
        return env_path("AUTOTRADE_APP_DIR", data_root())
    return data_root() / "app"


def _daily_dir(market: Market) -> Path:
    return data_root() / market / "1d"


def _meta_path(market: Market) -> Path:
    return data_root() / market / "meta.parquet"


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    """Write to a temp file next to `path`, then os.replace: readers see the old file or the
    complete new one, never a partial write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        df.to_parquet(tmp)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_daily(market: Market, symbol: str, df: pd.DataFrame) -> None:
    """Atomic. `df.attrs` (e.g. `history_from`, see data.collect) are stored with the file."""
    out = df.copy()
    if "source" not in out.columns:
        out["source"] = "toss"
    out = out[DAILY_COLUMNS]
    out.index = pd.DatetimeIndex(out.index, name="date")
    out.attrs = dict(df.attrs)
    write_parquet_atomic(out, _daily_dir(market) / f"{symbol}.parquet")


def load_daily(market: Market, symbol: str) -> pd.DataFrame | None:
    path = _daily_dir(market) / f"{symbol}.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def stored_dates(market: Market, symbol: str) -> pd.DatetimeIndex | None:
    """The dates of a stored daily file, read without any price (only the `source` column,
    as `calendar` does); None when the symbol has no file."""
    path = _daily_dir(market) / f"{symbol}.parquet"
    if not path.exists():
        return None
    return pd.DatetimeIndex(pd.read_parquet(path, columns=["source"]).index)


def load_bars(market: Market, symbol: str) -> pd.DataFrame | None:
    """The bars research uses: the stored daily file, with (KR) the KRX regular-session
    overlay in place of the KRX+NXT combined rows from NXT_START (see data.krx_overlay).
    A KR row with a price <= 0 (KRX returns O/H/L = 0 on some halted days) is left out like
    a day without trades; the stored files are not changed."""
    df = load_daily(market, symbol)
    if df is None or market != "kr":
        return df
    from autotrade.data.krx_overlay import apply_overlay, load_overlay

    out = apply_overlay(df, load_overlay(symbol))
    return out[~(out[["open", "high", "low", "close"]] <= 0).any(axis=1)]


def save_meta(market: Market, df: pd.DataFrame) -> None:
    write_parquet_atomic(df, _meta_path(market))


def load_meta(market: Market) -> pd.DataFrame:
    return pd.read_parquet(_meta_path(market))


def _stored_symbols(market: Market) -> list[str]:
    d = _daily_dir(market)
    return sorted(p.stem for p in d.glob("*.parquet")) if d.exists() else []


def stored_symbols(market: Market) -> list[str]:
    """Symbols with a stored daily file (no file is read)."""
    return _stored_symbols(market)


def calendar(market: Market) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """(trading dates, dropped dates) over all stored daily files, read without any price.

    A stored date is a trading day when at least CALENDAR_MIN_SHARE of the symbols that have
    any bar within +-CALENDAR_WINDOW_DAYS calendar days have a bar on it; other dates (a
    stray bar on a holiday/weekend) are dropped so they cannot punch NaN holes into every
    other symbol's rolling statistics. Uses only which dates exist, never prices."""
    per_symbol = []
    for sym in _stored_symbols(market):
        idx = pd.read_parquet(_daily_dir(market) / f"{sym}.parquet", columns=["source"]).index
        per_symbol.append(np.unique(idx.values.astype("datetime64[D]")))
    empty = pd.DatetimeIndex([], name="date")
    if not per_symbol:
        return empty, empty
    union = np.unique(np.concatenate(per_symbol))
    w = np.timedelta64(CALENDAR_WINDOW_DAYS, "D")
    active = np.zeros(len(union))
    present = np.zeros(len(union))
    for d in per_symbol:
        active += np.searchsorted(d, union + w, "right") > np.searchsorted(d, union - w, "left")
        present += np.isin(union, d, assume_unique=True)
    keep = present >= CALENDAR_MIN_SHARE * active

    def ix(a):
        return pd.DatetimeIndex(a.astype("datetime64[ns]"), name="date")
    return ix(union[keep]), ix(union[~keep])


def trading_dates(market: Market, start: date, end: date) -> pd.DatetimeIndex:
    """Trading days (see `calendar`) in [start, end]: the index `load_panel` builds."""
    kept, _ = calendar(market)
    return kept[(kept >= pd.Timestamp(start)) & (kept <= pd.Timestamp(end))]


def load_panel(market: Market, symbols: list[str] | None, start: date, end: date) -> Panel:
    """Wide OHLCV panel over [start, end] (inclusive) on the market's trading calendar
    (dates dropped by `calendar` are left out). Days a symbol lacks are NaN. `Panel.calendar`
    is every stored trading date (dates only, also past `end`)."""
    syms = symbols if symbols is not None else _stored_symbols(market)
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    frames: dict[str, pd.DataFrame] = {}
    for sym in syms:
        df = load_bars(market, sym)
        if df is None:
            continue
        frames[sym] = df.loc[(df.index >= s) & (df.index <= e)]
    cols = list(frames)
    index = pd.DatetimeIndex([], name="date")
    kept = None
    if frames:
        have = pd.DatetimeIndex(sorted(set().union(*(f.index for f in frames.values()))))
        kept, _ = calendar(market)
        index = kept[(kept >= s) & (kept <= e)]
        index = index[index.isin(have)]

    def wide(col: str) -> pd.DataFrame:
        return pd.DataFrame({c: frames[c][col] for c in cols}, index=index, columns=cols,
                            dtype=float)

    try:
        meta = load_meta(market).reindex(cols)
    except FileNotFoundError:
        meta = pd.DataFrame(index=pd.Index(cols, name="symbol"))
    for c in META_COLUMNS:
        if c not in meta.columns:
            meta[c] = pd.Series(dtype=object)
    meta = meta[META_COLUMNS + [c for c in meta.columns if c not in META_COLUMNS]]
    return Panel(wide("open"), wide("high"), wide("low"), wide("close"), wide("volume"), meta,
                 kept)
