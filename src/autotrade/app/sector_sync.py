"""Fill data/kr/sectors.json (symbol -> sector name) from Toss's own sector list.

Used only by the portfolio page's sector weights (own screen, own account: the Toss data
policy allows it; the file lives under data/ and is never committed or sent anywhere).

Toss puts one stock in several sectors. For one weight chart a stock needs exactly one, so
the top level (depth 0) is used and the first top-level sector in Toss's order (sectorId
ascending) wins. A top-level sector's stock list already contains its sub-sectors' stocks.
All or nothing: if any call fails or Toss answers nothing, the old file stays as it was."""
from __future__ import annotations

from autotrade.app import portfolio


def build_mapping(client) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for sector in client.get_sectors():
        if sector.get("depth") != 0:
            continue
        for stock in client.get_sector_stocks(sector["sectorId"], "KR"):
            mapping.setdefault(stock["symbol"], sector["name"])
    return mapping


def run(client) -> int:
    """Fetch and write the file; returns how many stocks got a sector."""
    mapping = build_mapping(client)
    if not mapping:
        raise ValueError("Toss returned no sector stocks; the file was not changed")
    portfolio.save_sectors(mapping)
    return len(mapping)
