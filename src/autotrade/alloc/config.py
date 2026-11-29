from __future__ import annotations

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
            horizon=int(d["horizon"]))
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise ConfigError(f"invalid alloc config for {market}: {e!r}") from e
