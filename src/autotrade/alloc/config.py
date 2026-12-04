from __future__ import annotations

import math
from dataclasses import dataclass

from autotrade.config import ConfigError, _config_root, _read


@dataclass(frozen=True)
class AllocConfig:
    market: str
    etfs: list[str]
    cash: str
    n_stocks: int
    adv_days: int
    target_vol: float
    asset_cap: float
    corr_span: int
    no_trade_band: float
    alphas: tuple[float, float]
    rolling_w: int
    halflife: int
    horizon: int
    # spec 6.5a: upper tolerance U of the rule-A check (> 1, or math.inf = no check);
    # None = not chosen yet (yaml null)
    upper_tol: float | None
    # defaults are the US study's, so a frozen US registration record keeps its meaning
    benchmark: str = "SPY"           # the buy-and-hold baseline and market-feature symbol
    bond: str = "IEF"                # the 40 of the 60/40 baseline
    dividends: bool = True           # False: price returns only (no dividend fetch)


def _upper_tol(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError(f"upper_tol must be a number > 1, inf or null, got {v!r}")
    u = float(v)
    if not u > 1:
        raise ValueError(f"upper_tol must be > 1 (or inf / null), got {v!r}")
    return math.inf if math.isinf(u) else u


def load_alloc_config(market: str) -> AllocConfig:
    d = _read(_config_root() / "alloc" / f"{market}.yaml")
    try:
        alphas = d["alphas"]
        if not isinstance(alphas, (list, tuple)) or len(alphas) != 2:
            raise ValueError(f"alphas must have exactly 2 values, got {alphas!r}")
        return AllocConfig(
            market=str(d["market"]), etfs=[str(s) for s in d["etfs"]], cash=str(d["cash"]),
            n_stocks=int(d["n_stocks"]), adv_days=int(d["adv_days"]),
            target_vol=float(d["target_vol"]), asset_cap=float(d["asset_cap"]),
            corr_span=int(d["corr_span"]), no_trade_band=float(d["no_trade_band"]),
            alphas=(float(alphas[0]), float(alphas[1])),
            rolling_w=int(d["rolling_w"]), halflife=int(d["halflife"]),
            horizon=int(d["horizon"]), upper_tol=_upper_tol(d["upper_tol"]),
            benchmark=str(d.get("benchmark", "SPY")), bond=str(d.get("bond", "IEF")),
            dividends=bool(d.get("dividends", True)))
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise ConfigError(f"invalid alloc config for {market}: {e!r}") from e
