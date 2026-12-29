"""The real account follows the AI paper accounts' fills.

It only reads an AI account's paper ledger (`data/bot/accounts/<name>/ledger.jsonl`) and asks the
live engine, through `request_buy` / `request_sell`, for the same buys and sells. Nothing here
sends an order by itself or touches an AI account. Every account is off until the user raises it;
a missing or broken settings file means everything is off."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

from autotrade.data.store import app_dir

MIRRORED = ("ai1", "ai4", "ai5")           # rule-based accounts only: Claude never reaches orders


@dataclass(frozen=True)
class Fill:
    account: str
    seq: int
    order_id: str
    symbol: str
    side: str                               # "BUY" or "SELL"
    qty: int
    price: int
    at: str


def _rows(path: Path):
    """The readable rows of an AI ledger; the first half-written or broken line ends the read."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            return
        if isinstance(row, dict):
            yield row


def read_fills(path: Path, after_seq: int = 0, account: str = "") -> list[Fill]:
    """The fills after `after_seq`, oldest first, each joined with its order's symbol and side."""
    orders: dict[str, tuple[str, str]] = {}
    out: list[Fill] = []
    for row in _rows(path):
        kind = row.get("type")
        if kind == "order_created":
            orders[row["order_id"]] = (str(row["symbol"]), str(row["side"]))
        elif kind == "order_fill" and row.get("order_id") in orders:
            seq = int(row["seq"])
            if seq <= after_seq:
                continue
            symbol, side = orders[row["order_id"]]
            out.append(Fill(account, seq, row["order_id"], symbol, side, int(row["quantity"]),
                            int(row["price"]), str(row.get("at", ""))))
    return out


def last_seq(path: Path) -> int:
    """The `seq` of the last readable row, 0 for a missing or empty ledger."""
    seq = 0
    for row in _rows(path):
        seq = max(seq, int(row.get("seq", 0)))
    return seq


def buy_amount(total: int, cash: int, per_order: int) -> int:
    """What one name may cost: a tenth of the account, never above the per-order cap or the cash."""
    return min(total // 10, per_order, cash)


def buy_quantity(cost: Callable[[int, int], int], price: int, amount: int, cash: int) -> int:
    """The most shares whose total cost (`cost(qty, price)`, commission included) stays within
    `amount`. When not even one share fits `amount` but the cash covers one, one share."""
    qty = amount // price if price > 0 else 0
    while qty and cost(qty, price) > amount:
        qty -= 1
    if qty == 0 and price > 0 and cost(1, price) <= cash:
        return 1
    return qty


# ---- the settings file -------------------------------------------------------------------

MODES = ("off", "watch", "live")           # watch: records what it would do, sends nothing
UNREADABLE = "따라하기 설정 파일(mirror.json)을 읽을 수 없어 모두 꺼 두었습니다"


@dataclass(frozen=True)
class Settings:
    modes: dict
    cursors: dict = field(default_factory=dict)      # account -> last AI ledger seq handled
    owners: dict = field(default_factory=dict)       # symbol -> the AI accounts holding it
    qty: dict = field(default_factory=dict)          # symbol -> shares this feature bought

    @classmethod
    def off(cls) -> "Settings":
        return cls(modes={a: "off" for a in MIRRORED})


def default_path() -> Path:
    return app_dir() / "mirror.json"


def _parse(body) -> Settings:
    if not isinstance(body, dict):
        raise ValueError("body")
    modes = {a: body["modes"].get(a, "off") for a in MIRRORED}
    if any(m not in MODES for m in modes.values()):
        raise ValueError("mode")
    cursors = {a: int(v) for a, v in body.get("cursors", {}).items() if a in MIRRORED}
    owners = {str(s): tuple(a for a in accs if a in MIRRORED)
              for s, accs in body.get("owners", {}).items()}
    qty = {str(s): int(v) for s, v in body.get("qty", {}).items()}
    if any(v < 0 for v in cursors.values()) or any(v < 0 for v in qty.values()):
        raise ValueError("negative")
    return Settings(modes, cursors, owners, qty)


def load(path: Path | str) -> tuple[Settings, str | None]:
    """(settings, why the file cannot be used). A missing file is everything off, no reason;
    anything unusable is everything off with a reason."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return Settings.off(), None
    except OSError:
        return Settings.off(), UNREADABLE
    try:
        return _parse(json.loads(text)), None
    except Exception:
        return Settings.off(), UNREADABLE


def save(path: Path | str, settings: Settings) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    body = {"modes": settings.modes, "cursors": settings.cursors,
            "owners": {s: list(a) for s, a in settings.owners.items()}, "qty": settings.qty}
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")  # 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def set_mode(settings: Settings, account: str, mode: str, tail: int) -> Settings:
    """The account in `mode`. Raising it (off -> watch -> live) starts it at the end of the AI
    ledger (`tail`): only what the AI does from now on is followed."""
    if account not in MIRRORED:
        raise ValueError(f"{account}는 따라 할 수 없는 계좌입니다")
    if mode not in MODES:
        raise ValueError(f"모르는 모드입니다: {mode}")
    cursors = dict(settings.cursors)
    if MODES.index(mode) > MODES.index(settings.modes.get(account, "off")):
        cursors[account] = tail
    return replace(settings, modes={**settings.modes, account: mode}, cursors=cursors)
