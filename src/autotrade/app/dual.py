"""One server, two apps: the paper app at `/`, the live app at `/live/`.

A request to `/live/...` is handed to the live app with the prefix removed (its routes and
redirects are written without it); every `Location` it answers with is given the prefix back.
The two apps share nothing but this door: separate login cookie, password, PIN, ledger,
settings, stop flag and engine (see `use_mode`)."""
from __future__ import annotations

PREFIX = "/live"


class DualApp:
    def __init__(self, paper, live):
        self.paper, self.live = paper, live

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.paper(scope, receive, send)           # lifespan, websocket (refused there)
            return
        path = scope["path"]
        if path != PREFIX and not path.startswith(PREFIX + "/"):
            await self.paper(scope, receive, send)
            return
        inner = path[len(PREFIX):] or "/"
        raw = scope.get("raw_path")
        scope = {**scope, "path": inner}
        if raw is not None:
            scope["raw_path"] = raw[len(PREFIX):] or b"/"

        async def prefixed(message):
            if message["type"] == "http.response.start":
                headers = []
                for name, value in message.get("headers", []):
                    if name.lower() == b"location" and value.startswith(b"/"):
                        value = PREFIX.encode() + value
                    headers.append((name, value))
                message = {**message, "headers": headers}
            await send(message)

        await self.live(scope, receive, prefixed)
