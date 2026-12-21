from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal

import httpx
import pandas as pd
from dotenv import load_dotenv

from autotrade.toss.auth import BASE, TossApiError, TossAuth, parse_error
from autotrade.toss.ratelimit import RateLimiter

__all__ = ["BASE", "TossApiError", "TossClient", "CandlePage", "make_client_from_env", "RATES"]

# Per-second limits (Rate Limits Group per endpoint, from docs/toss/openapi.json).
# MARKET_INFO 3/s per Toss overview Rate Limits table.
STOCKS_PER_CALL = 200
PRICES_PER_CALL = 200
MAX_ORDER_PAGES = 20
ORDERS_PER_PAGE = 100
SYMBOL_RE = re.compile(r"[A-Za-z0-9.\-]+")
SECTOR_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,40}")
RANKING_KINDS = ("MARKET_TRADING_AMOUNT", "MARKET_TRADING_VOLUME", "TOP_GAINERS", "TOP_LOSERS",
                 "TOSS_SECURITIES_TRADING_AMOUNT", "TOSS_SECURITIES_TRADING_VOLUME")
RANKING_DURATIONS = ("realtime", "1d", "1w", "1mo", "3mo", "6mo", "1y")
TREND_KINDS = ("investor-trading", "short-selling", "program-trades")
RATES = {"MARKET_DATA_CHART": 20, "MARKET_DATA": 15, "STOCK_ALL": 1, "STOCK": 5,
         "ORDER_INFO": 6, "MARKET_INFO": 3, "AUTH": 5,
         "ACCOUNT": 1, "ASSET": 3, "ORDER_HISTORY": 3, "MARKET_INDICATOR": 3,
         "ORDER": 1, "CONDITIONAL_ORDER": 1,        # writes: one a second, the slowest (not
         "CONDITIONAL_ORDER_HISTORY": 1,            # documented); see toss/orders.py
         "STOCK_TRADING_TREND": 8,                      # limit 10/s (X-RateLimit-Limit)
         "RANKING": 1,                    # limit not documented: the slowest, to be safe
         "SECTOR": 1}                     # same: not documented
MAX_ATTEMPTS = 5
CANDLE_COLS = ["timestamp", "open", "high", "low", "close", "volume"]


def _backoff(attempt: int) -> int:
    return 2 ** (attempt - 1)


@dataclass
class CandlePage:
    df: pd.DataFrame
    next_before: datetime | None


class TossClient:
    """Read-only Toss Open API client: market data, stock info, fees, FX, and account
    lookups (accounts, holdings, buying power, closed orders). It only sends GET requests;
    the account methods need `account_seq`."""

    def __init__(self, auth: TossAuth, http: httpx.Client, limiter: RateLimiter,
                 account_seq: int | None = None, max_attempts: int = MAX_ATTEMPTS,
                 max_retry_wait: float | None = None):
        """`max_attempts` calls per request at most. With `max_retry_wait`, a 429 asking for
        a longer (or unusable) wait is raised at once; without it the wait is honoured."""
        self._auth, self._http, self._limiter = auth, http, limiter
        self._account_seq = account_seq
        self._max_attempts, self._max_retry_wait = max_attempts, max_retry_wait

    @property
    def account_seq(self) -> int | None:
        return self._account_seq

    @account_seq.setter
    def account_seq(self, value: int | None) -> None:
        self._account_seq = value

    def _account_headers(self) -> dict:
        if self._account_seq is None:
            raise ValueError("this endpoint needs an account header: set TOSS_ACCOUNT_SEQ")
        return {"X-Tossinvest-Account": str(self._account_seq)}

    def _get(self, path: str, group: str, params: dict | None = None,
             headers: dict | None = None):
        """GET with retries: 429 waits Retry-After, 5xx and timeouts back off 1, 2, 4, 8 s
        (at most `max_attempts` calls); a 401 drops the cached token and retries once."""
        reauthed = False
        for attempt in range(1, self._max_attempts + 1):
            last = attempt == self._max_attempts
            self._limiter.acquire(group)
            token = self._auth.token()
            try:
                resp = self._http.get(
                    f"{BASE}{path}", params=params,
                    headers={"Authorization": f"Bearer {token}", **(headers or {})})
            except httpx.TimeoutException:
                if last:
                    raise
                time.sleep(_backoff(attempt))
                continue
            if resp.status_code == 429 and not last:
                try:
                    wait = float(resp.headers.get("Retry-After", 1))
                except ValueError:
                    wait = 1.0
                cap = self._max_retry_wait
                if cap is not None and not 0 <= wait <= cap:      # also inf and nan
                    raise parse_error(resp)
                time.sleep(int(wait) if wait == int(wait) else wait)
                continue
            if resp.status_code >= 500 and not last:
                time.sleep(_backoff(attempt))
                continue
            if resp.status_code == 401 and not reauthed and not last:
                reauthed = True
                self._auth.invalidate(token)
                continue
            if resp.status_code != 200:
                raise parse_error(resp)
            return resp.json()["result"]
        raise AssertionError("unreachable")

    def get_candles(self, symbol: str, interval: Literal["1m", "1d"],
                    before: datetime | None = None, count: int = 200,
                    adjusted: bool = True) -> CandlePage:
        params: dict = {"symbol": symbol, "interval": interval, "count": count,
                        "adjusted": "true" if adjusted else "false"}
        if before is not None:
            if before.tzinfo is None:
                raise ValueError("before must be timezone-aware")
            params["before"] = before.isoformat()  # httpx percent-encodes '+' as %2B
        res = self._get("/api/v1/candles", "MARKET_DATA_CHART", params)
        rows = [{"timestamp": c["timestamp"], "open": c["openPrice"], "high": c["highPrice"],
                 "low": c["lowPrice"], "close": c["closePrice"], "volume": c["volume"]}
                for c in res["candles"]]
        df = pd.DataFrame(rows, columns=CANDLE_COLS)
        if rows:
            df["timestamp"] = pd.to_datetime(df["timestamp"].map(datetime.fromisoformat))
            df[CANDLE_COLS[1:]] = df[CANDLE_COLS[1:]].astype(float)
            df = df.sort_values("timestamp").reset_index(drop=True)
        nb = res.get("nextBefore")
        return CandlePage(df, datetime.fromisoformat(nb) if nb else None)

    def list_stocks(self, market: str, status: str = "ACTIVE",
                    security_type: str | None = None) -> pd.DataFrame:
        params = {"market": market, "status": status}
        if security_type:
            params["securityType"] = security_type
        res = self._get("/api/v1/stocks/all", "STOCK_ALL", params)
        return pd.DataFrame(
            [{"symbol": s["symbol"], "name": s["name"], "security_type": s["securityType"],
              "is_common_share": s["isCommonShare"], "isin": s.get("isinCode")} for s in res],
            columns=["symbol", "name", "security_type", "is_common_share", "isin"])

    def get_stocks(self, symbols: list[str]) -> list[dict]:
        """Stock info (/api/v1/stocks) for `symbols`, 200 per call (the API maximum)."""
        out: list[dict] = []
        for i in range(0, len(symbols), STOCKS_PER_CALL):
            batch = symbols[i:i + STOCKS_PER_CALL]
            out.extend(self._get("/api/v1/stocks", "STOCK", {"symbols": ",".join(batch)}) or [])
        return out

    def get_commissions(self) -> list[dict]:
        return self._get("/api/v1/commissions", "ORDER_INFO", headers=self._account_headers())

    def get_exchange_rate(self) -> dict:
        return self._get("/api/v1/exchange-rate", "MARKET_INFO",
                         {"baseCurrency": "USD", "quoteCurrency": "KRW"})

    def get_accounts(self) -> list[dict]:
        return self._get("/api/v1/accounts", "ACCOUNT")

    def get_holdings(self) -> dict:
        return self._get("/api/v1/holdings", "ASSET", headers=self._account_headers())

    def get_buying_power(self, currency: str) -> str:
        """Cash-based buying power in `currency` ("KRW" or "USD"), as a decimal string."""
        res = self._get("/api/v1/buying-power", "ORDER_INFO", {"currency": currency},
                        headers=self._account_headers())
        return res["cashBuyingPower"]

    def get_prices(self, symbols: list[str]) -> list[dict]:
        """Current prices for `symbols`, 200 per call (the API maximum)."""
        out: list[dict] = []
        for i in range(0, len(symbols), PRICES_PER_CALL):
            batch = symbols[i:i + PRICES_PER_CALL]
            out.extend(self._get("/api/v1/prices", "MARKET_DATA", {"symbols": ",".join(batch)}))
        return out

    def list_closed_orders(self, day: date) -> list[dict]:
        """Closed orders placed on `day` (KST), ORDERS_PER_PAGE per call (the API maximum),
        following `nextCursor` for at most MAX_ORDER_PAGES pages."""
        headers = self._account_headers()
        params = {"status": "CLOSED", "from": day.isoformat(), "to": day.isoformat(),
                  "limit": ORDERS_PER_PAGE}
        out: list[dict] = []
        for _ in range(MAX_ORDER_PAGES):
            res = self._get("/api/v1/orders", "ORDER_HISTORY", params, headers=headers)
            out.extend(res["orders"])
            cursor = res.get("nextCursor")
            if not cursor:
                break
            params = {**params, "cursor": cursor}
        return out

    def get_warnings(self, symbol: str) -> list[dict]:
        """Active buy warnings for `symbol`. The symbol becomes part of the URL path, so
        anything outside the API's symbol characters is refused."""
        if not SYMBOL_RE.fullmatch(symbol) or symbol in (".", ".."):
            raise ValueError("invalid symbol")
        return self._get(f"/api/v1/stocks/{symbol}/warnings", "STOCK")

    def get_price_limits(self, symbol: str) -> dict:
        """Today's upper / lower price limits for `symbol` (decimal strings, null for US)."""
        if not SYMBOL_RE.fullmatch(symbol):
            raise ValueError("invalid symbol")
        return self._get("/api/v1/price-limits", "MARKET_DATA", {"symbol": symbol})

    def get_trading_trend(self, symbol: str, kind: str, until: str | None = None,
                          count: int = 100) -> dict:
        """One newest-first page of a daily series of a Korean stock: {records, nextUntil}.
        `kind` is investor-trading, short-selling or program-trades."""
        if not SYMBOL_RE.fullmatch(symbol) or kind not in TREND_KINDS:
            raise ValueError("unknown symbol or series")
        params = {"count": count} | ({"until": until} if until else {})
        return self._get(f"/api/v1/stocks/{symbol}/{kind}", "STOCK_TRADING_TREND", params)

    def get_rankings(self, kind: str, market: str = "KR", duration: str = "realtime",
                     count: int = 100) -> dict:
        """One ranking (/api/v1/rankings, read only, token only): {rankedAt, rankings}, at
        most 100 rows. `kind` e.g. MARKET_TRADING_VOLUME (see docs/toss/openapi.json)."""
        if (kind not in RANKING_KINDS or market not in ("KR", "US")
                or duration not in RANKING_DURATIONS or not 1 <= count <= 100):
            raise ValueError("unknown ranking")
        return self._get("/api/v1/rankings", "RANKING",
                         {"type": kind, "marketCountry": market, "duration": duration,
                          "count": count})

    def get_sectors(self) -> list[dict]:
        """Toss's whole sector tree (/api/v1/sectors): sectorId, name, depth 0-2,
        parentSectorId. Changes rarely: fetch once a day at most."""
        return self._get("/api/v1/sectors", "SECTOR")["sectors"]

    def get_sector_stocks(self, sector_id: str, market: str = "KR") -> list[dict]:
        """The common stocks of one sector, its sub-sectors included (symbol, name, ...)."""
        if not SECTOR_ID_RE.fullmatch(sector_id) or market not in ("KR", "US"):
            raise ValueError("invalid sector")
        return self._get(f"/api/v1/sectors/{sector_id}/stocks", "SECTOR",
                         {"marketCountry": market})["stocks"]

    def get_indicator_prices(self, symbols: list[str]) -> list[dict]:
        """Current values of market indicators (e.g. KOSPI, KOSDAQ), 200 per call."""
        out: list[dict] = []
        for i in range(0, len(symbols), PRICES_PER_CALL):
            batch = symbols[i:i + PRICES_PER_CALL]
            out.extend(self._get("/api/v1/market-indicators/prices", "MARKET_INDICATOR",
                                 {"symbols": ",".join(batch)}))
        return out


def make_client_from_env(token_path: Path, *, timeout: float = 30.0,
                         max_attempts: int = MAX_ATTEMPTS,
                         max_retry_wait: float | None = None) -> TossClient:
    """A client from TOSS_CLIENT_ID, TOSS_CLIENT_SECRET and the optional TOSS_ACCOUNT_SEQ.
    `timeout` (seconds) applies to every request, the token request included. Messages
    name variables, never their values."""
    from autotrade.config import env_path, repo_root

    load_dotenv(env_path("AUTOTRADE_DOTENV", repo_root() / ".env"), override=False)
    vals = {}
    for name in ("TOSS_CLIENT_ID", "TOSS_CLIENT_SECRET"):
        v = os.environ.get(name)
        if not v:
            raise RuntimeError(f"missing environment variable {name}")
        vals[name] = v
    seq = os.environ.get("TOSS_ACCOUNT_SEQ")
    try:
        account_seq = int(seq) if seq else None
    except ValueError:
        # `from None`: the original message would repeat the value
        raise ValueError("TOSS_ACCOUNT_SEQ 값이 숫자가 아닙니다. .env 파일을 확인해 주십시오"
                         ) from None
    http = httpx.Client(timeout=timeout)
    limiter = RateLimiter(RATES)
    auth = TossAuth(vals["TOSS_CLIENT_ID"], vals["TOSS_CLIENT_SECRET"], Path(token_path),
                    http, limiter)
    return TossClient(auth, http, limiter, account_seq, max_attempts, max_retry_wait)
