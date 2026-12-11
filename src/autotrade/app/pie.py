"""A pie chart from weights, as a CSS conic-gradient: no script, no library, no image.
Colors come from this module only; names are never put into the style."""
from __future__ import annotations

import math
from decimal import Decimal

PALETTE = ("#3182f6", "#f04452", "#10b981", "#f59e0b", "#8b5cf6", "#06b6d4", "#ec4899",
           "#84cc16")
OTHER = "기타"
OTHER_COLOR = "#b0b8c1"


def slices(weights: list[tuple[str, Decimal | float]]) -> list[dict]:
    """[{name, weight, color, start, end}] with start/end in degrees (0..360), in the order
    given. Weights that are not positive finite numbers are dropped; they are scaled to the
    whole circle, so any scale works. "기타" is grey. [] when nothing is left."""
    kept = []
    for name, weight in weights:
        try:
            w = float(weight)
        except (TypeError, ValueError):
            continue
        if math.isfinite(w) and w > 0:
            kept.append((str(name), w))
    total = sum(w for _, w in kept)
    if not total:
        return []
    out, angle, color_i = [], 0.0, 0
    for i, (name, w) in enumerate(kept):
        end = 360.0 if i == len(kept) - 1 else angle + 360.0 * w / total
        if name == OTHER:
            color = OTHER_COLOR
        else:
            color = PALETTE[color_i % len(PALETTE)]
            color_i += 1
        out.append({"name": name, "weight": w, "color": color,
                    "start": round(angle, 2), "end": round(end, 2)})
        angle = end
    return out


def conic(parts: list[dict]) -> str:
    """The `background` value for `slices(...)`: "conic-gradient(...)"; "" without parts."""
    if not parts:
        return ""
    return "conic-gradient(" + ", ".join(
        f"{p['color']} {p['start']}deg {p['end']}deg" for p in parts) + ")"
