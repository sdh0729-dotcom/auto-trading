"""The paper portfolio review: sector weights, returns and concentration warnings.

Everything here is a pure calculation on what the paper page already knows (quantity, average
price, current price, cash); nothing reads the network. Sectors come from a cache file
`data/kr/sectors.json` ({"updated": ..., "sectors": {symbol: name}}) that is filled outside the
request path; a symbol without an entry is UNCLASSIFIED. The Toss prices stay inside the app.

Returns are price-only: (price - average price) / average price, where the ledger's average
price excludes fees and tax. The costs-included P/L the cards already show is summed
separately as `net_pnl`, so both numbers stay explainable."""
from __future__ import annotations

import json
import os
import threading
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path

from autotrade.data.store import data_root

UNCLASSIFIED = "기타"
# A sector holding more than 40% of the invested money means one theme decides the result;
# a single stock above 30% means one company does. Rule-of-thumb limits for a small paper
# account (at most 5-10 positions), not fitted to data. A limit is not a breach: only "over".
SECTOR_LIMIT = Decimal(40)
STOCK_LIMIT = Decimal(30)
STEP = Decimal("0.1")
HUNDRED = Decimal(100)

_lock = threading.Lock()
_cached: tuple[tuple, dict[str, str]] | None = None


# ---------------------------------------------------------------- sector cache file
def sectors_path() -> Path:
    return data_root() / "kr" / "sectors.json"


def load_sectors() -> dict[str, str]:
    """symbol -> sector name; {} when the file is missing or unreadable. Re-read only when
    the file changes."""
    global _cached
    path = sectors_path()
    try:
        stat = path.stat()
    except OSError:
        return {}
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    with _lock:
        if _cached is not None and _cached[0] == key:
            return _cached[1]
    try:
        raw = json.loads(path.read_text("utf-8")).get("sectors", {})
        found = {str(k): v.strip() for k, v in raw.items() if isinstance(v, str) and v.strip()}
    except (OSError, ValueError, AttributeError):
        return {}
    with _lock:
        _cached = (key, found)
    return found


def save_sectors(mapping: dict[str, str], updated: str | None = None) -> None:
    """Write the cache file whole (temp file + rename). Blank names are dropped."""
    from datetime import date

    path = sectors_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v.strip() for k, v in mapping.items() if v and v.strip()}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"updated": updated or date.today().isoformat(),
                               "sectors": clean}, ensure_ascii=False, indent=1), "utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- calculations
def round_weights(weights: list[Decimal]) -> list[Decimal]:
    """Percentages to one decimal that add up to exactly the rounded total (largest
    remainder), so a table never shows 99.9% or 100.1%."""
    if not weights:
        return []
    target = (sum(weights, Decimal(0))).quantize(STEP)
    floors = [w.quantize(STEP, rounding=ROUND_FLOOR) for w in weights]
    missing = int(((target - sum(floors, Decimal(0))) / STEP).to_integral_value())
    order = sorted(range(len(weights)), key=lambda i: weights[i] - floors[i], reverse=True)
    for i in order[:max(missing, 0)]:
        floors[i] += STEP
    return floors


def review(holdings: list[dict], cash: Decimal) -> dict | None:
    """holdings: dicts with symbol, quantity, avg_price, price, sector (or None), pnl (the
    costs-included P/L or None). None = a price is unknown, so nothing is shown (never 0)."""
    if any(x["price"] is None for x in holdings):
        return None
    lines = []
    for x in holdings:
        price, avg, qty = Decimal(x["price"]), Decimal(x["avg_price"]), x["quantity"]
        lines.append({"symbol": x["symbol"], "value": qty * price,
                      "cost": qty * avg, "sector": (x.get("sector") or "").strip() or UNCLASSIFIED,
                      "rate": (price - avg) / avg if avg else None,
                      "pnl": qty * (price - avg), "net": x.get("pnl")})
    held = sum((r["value"] for r in lines), Decimal(0))
    total = held + cash
    basis = sum((r["cost"] for r in lines), Decimal(0))
    total_pnl = sum((r["pnl"] for r in lines), Decimal(0))
    nets = [r["net"] for r in lines]

    grouped: dict[str, Decimal] = {}
    for r in lines:
        grouped[r["sector"]] = grouped.get(r["sector"], Decimal(0)) + r["value"]
    groups = sorted(grouped.items(), key=lambda kv: (-kv[1], kv[0]))

    def share(value: Decimal, whole: Decimal) -> Decimal:
        return value / whole * HUNDRED if whole else Decimal(0)

    held_w = round_weights([share(v, held) for _, v in groups])
    # the total basis rounds together with cash so the lines add up to 100 as well
    total_w = round_weights([share(v, total) for _, v in groups] + [share(cash, total)])
    sectors = [{"name": n, "value": v, "weight": held_w[i], "weight_total": total_w[i]}
               for i, (n, v) in enumerate(groups)]
    cash_weight = total_w[-1] if groups else (HUNDRED if total else Decimal(0))

    by_value = sorted(lines, key=lambda r: (-r["value"], r["symbol"]))
    stock_w = round_weights([share(r["value"], held) for r in by_value])
    rows = [{"symbol": r["symbol"], "value": r["value"], "rate": r["rate"], "pnl": r["pnl"],
             "sector": r["sector"], "weight": stock_w[i]} for i, r in enumerate(by_value)]
    max_stock = {"symbol": rows[0]["symbol"], "weight": rows[0]["weight"]} if rows else None

    warnings = []
    for s in sectors:
        if s["name"] != UNCLASSIFIED and s["weight"] > SECTOR_LIMIT:
            warnings.append(f"업종 쏠림: {s['name']} {s['weight']}% (기준 {SECTOR_LIMIT}% 초과)")
    if max_stock and max_stock["weight"] > STOCK_LIMIT:
        warnings.append(f"종목 쏠림: {max_stock['symbol']} {max_stock['weight']}% "
                        f"(기준 {STOCK_LIMIT}% 초과)")
    return {"rows": rows, "sectors": sectors, "held": held, "cash_weight": cash_weight,
            "total_pnl": total_pnl, "total_rate": total_pnl / basis if basis else None,
            "net_pnl": (sum(nets, Decimal(0)) if lines and all(n is not None for n in nets)
                        else None),
            "max_stock": max_stock, "warnings": warnings}
