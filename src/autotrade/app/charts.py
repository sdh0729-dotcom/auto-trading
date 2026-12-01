"""Small inline SVG charts: no script, no external file (the pages allow neither)."""
from __future__ import annotations

import math
from datetime import date

PAD = 4              # left and right of the line
TOP = 20             # above the line: the highest value
BOTTOM = 38          # below the line: the lowest value and the dates


def _label(value: float) -> str:
    return f"{value:,.0f}" if value.is_integer() else f"{value:,.2f}"


def line_svg(points: list[tuple[date, float]], width: int = 600, height: int = 180) -> str:
    """A line through `points` (sorted by date, evenly spaced) labelled with the first and
    last date and the lowest and highest value. Fewer than two usable points: "".

    The result is markup to be inserted as is; it is built from numbers and dates only."""
    usable = [(day, float(v)) for day, v in points if math.isfinite(v)]
    if len(usable) < 2:
        return ""
    values = [v for _, v in usable]
    low, high = min(values), max(values)
    step = (width - 2 * PAD) / (len(usable) - 1)
    span = height - TOP - BOTTOM

    def y(value: float) -> float:
        if high == low:                       # a flat series: through the middle
            return TOP + span / 2
        return TOP + span * (high - value) / (high - low)

    line = " ".join(f"{PAD + i * step:.1f},{y(v):.1f}" for i, v in enumerate(values))
    first, last = usable[0][0].isoformat(), usable[-1][0].isoformat()
    return (
        f'<svg class="chart" viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="{first}부터 {last}까지의 추이">'
        f'<text x="{PAD}" y="12">최고 {_label(high)}</text>'
        f'<polygon fill="currentColor" points="{PAD:.1f},{TOP + span:.1f} {line} '
        f'{width - PAD:.1f},{TOP + span:.1f}"/>'
        f'<polyline fill="none" stroke="currentColor" stroke-width="2" points="{line}"/>'
        f'<text x="{PAD}" y="{height - 22}">최저 {_label(low)}</text>'
        f'<text x="{PAD}" y="{height - 5}">{first}</text>'
        f'<text x="{width - PAD}" y="{height - 5}" text-anchor="end">{last}</text>'
        "</svg>")
