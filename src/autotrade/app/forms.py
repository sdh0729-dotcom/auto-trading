"""The fields of a form body (the body `web._guard` already read, checked and kept)."""
from __future__ import annotations

from urllib.parse import parse_qs

from fastapi import Request


async def request_fields(request: Request) -> dict[str, str]:
    parsed = parse_qs((await request.body()).decode("utf-8", "replace"))
    return {key: values[0] for key, values in parsed.items()}
