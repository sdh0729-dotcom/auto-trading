import asyncio

from autotrade.app.dual import DualApp


def run(app, path, raw=None):
    seen = {}

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(m):
        seen.setdefault("msgs", []).append(m)

    scope = {"type": "http", "path": path, "method": "GET", "headers": []}
    if raw is not None:
        scope["raw_path"] = raw
    asyncio.run(app(scope, receive, send))
    return seen["msgs"]


def make(label, location=None):
    async def app(scope, receive, send):
        headers = [(b"x-who", label.encode()), (b"x-path", scope["path"].encode())]
        if location:
            headers.append((b"location", location))
        await send({"type": "http.response.start", "status": 303 if location else 200,
                    "headers": headers})
        await send({"type": "http.response.body", "body": b""})
    return app


def headers(msgs):
    return dict(msgs[0]["headers"])


def test_plain_paths_go_to_paper_and_live_paths_lose_the_prefix():
    d = DualApp(make("paper"), make("live"))
    assert headers(run(d, "/api/orders"))[b"x-who"] == b"paper"
    h = headers(run(d, "/live/api/orders", raw=b"/live/api/orders"))
    assert h[b"x-who"] == b"live" and h[b"x-path"] == b"/api/orders"
    assert headers(run(d, "/live"))[b"x-path"] == b"/"
    assert headers(run(d, "/livestock"))[b"x-who"] == b"paper"      # not a prefix match


def test_live_redirects_keep_the_prefix_and_paper_ones_are_untouched():
    d = DualApp(make("paper", b"/login"), make("live", b"/login"))
    assert headers(run(d, "/live/app"))[b"location"] == b"/live/login"
    assert headers(run(d, "/app"))[b"location"] == b"/login"
