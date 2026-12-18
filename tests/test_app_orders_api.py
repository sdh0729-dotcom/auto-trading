"""The order and auto pages as JSON for the React app. Same handlers, same guard, same
one-time review token and limits; only the answer is data (a 303 becomes {"redirect": ...}).
Each test goes the whole way an order goes on the old pages."""
from __future__ import annotations

from urllib.parse import urlencode

from tests.test_app_paper_pages import (FORM, STOCK, env, meta, open_stop_unfilled,  # noqa: F401
                                        orders, Web)
from tests.test_app_ai import web  # noqa: F401


def get(w, path, **params):
    return w.http.get(path, params=params)


def post(w, path, fields=None, csrf=True):
    body = {**(fields or {}), **({"csrf": w.csrf} if csrf else {})}
    return w.http.post(path, content=urlencode(body), headers=FORM)


ORDER = {"kind": "order", "symbol": STOCK, "side": "BUY", "quantity": "2",
         "order_type": "MARKET", "price": ""}


def review(w, **fields):
    return post(w, "/api/orders/review", {**ORDER, **fields})


def test_every_endpoint_needs_a_login(env, web):
    web.http.cookies.clear()
    for path in ("/api/orders", "/api/auto", "/api/orders/result/x"):
        r = get(web, path)
        assert r.status_code == 401 and r.json() == {"ok": False}, path
    for path in ("/api/orders/review", "/api/orders/confirm", "/api/orders/cancel",
                 "/api/auto", "/api/auto/sell", "/api/auto/buy", "/api/paper/answer"):
        assert web.http.post(path, content="", headers=FORM).status_code in (401, 403), path


def test_every_post_needs_the_csrf_token(env, web):
    for path in ("/api/orders/review", "/api/orders/confirm", "/api/orders/cancel",
                 "/api/auto", "/api/auto/sell", "/api/auto/buy", "/api/paper/answer"):
        assert post(web, path, ORDER, csrf=False).status_code == 403, path
    assert not orders(env)


def test_picker_and_order_form_views(env, web):
    body = get(web, "/api/orders").json()
    assert body["view"] == "order.html" and body["picker"] is True and body["live"] is True
    body = get(web, "/api/orders", symbol=STOCK).json()
    assert body["picker"] is False and body["stock"]["name"] == "삼성전자"
    assert body["cash"] is not None and "market" in body and "csrf" not in body
    found = get(web, "/api/orders", q="삼성").json()
    assert [s["symbol"] for s in found["found"]] == [STOCK]


def test_review_confirm_result_goes_the_whole_way_and_sends_once(env, web):
    r = review(web)
    assert r.status_code == 200
    got = r.json()
    assert got["view"] == "order_confirm.html" and got["kind"] == "order"
    assert got["order"]["qty"] == 2 and got["estimate"]["total"] > 0 and got["token"]
    assert not orders(env)                                   # a review sends nothing
    token = got["token"]
    done = post(web, "/api/orders/confirm", {"token": token}).json()
    assert done["ok"] is True and done["redirect"].startswith("/orders/result/")
    handle = done["redirect"].rsplit("/", 1)[1]
    again = post(web, "/api/orders/confirm", {"token": token}).json()   # a double tap
    assert again["redirect"] == done["redirect"]
    assert len(orders(env, "BUY")) == 1 and env.state.held(STOCK) == 2
    result = get(web, f"/api/orders/result/{handle}").json()
    assert result["kind"] == "result" and result["ok"] is True and result["done"]["quantity"] == 2
    assert result["done_average"]


def test_a_bad_review_is_a_400_with_the_reason_and_what_was_entered(env, web):
    r = review(web, quantity="0")
    assert r.status_code == 400
    body = r.json()
    assert body["ok"] is False and body["error"] and body["entered"]["quantity"] == "0"
    assert not orders(env)


def test_confirm_of_an_unknown_token_sends_nothing(env, web):
    done = post(web, "/api/orders/confirm", {"token": "never-reviewed"}).json()
    result = get(web, done["redirect"].replace("/orders/", "/api/orders/", 1)).json()
    assert result["ok"] is False and not orders(env)


def test_cancelling_a_protective_sell_asks_first(env, web):
    open_stop_unfilled(env)
    [o] = env.state.open_orders("SELL")
    asked = post(web, "/api/orders/cancel", {"order_id": o.id}).json()
    assert asked["kind"] == "cancel" and asked["token"] and asked["cancelled"]["id"] == o.id
    assert env.state.orders[o.id].is_open                     # nothing yet
    done = post(web, "/api/orders/confirm", {"token": asked["token"]}).json()
    assert done["redirect"].startswith("/orders/result/")
    assert not env.state.orders[o.id].is_open


def test_auto_view_and_the_ratios_form(env, web):
    body = get(web, "/api/auto").json()
    assert body["view"] == "auto.html"
    assert {"autosell", "autobuy", "limits", "stop_percent", "take_percent"} <= set(body)
    saved = post(web, "/api/auto", {"stop": "4", "take": "9"}).json()
    assert saved["redirect"] == "/auto?saved=1"
    assert get(web, "/api/auto").json()["stop_percent"] == "4"
    bad = post(web, "/api/auto", {"stop": "99", "take": "9"})
    assert bad.status_code == 400 and bad.json()["error"]


def test_auto_sell_and_buy_refuse_without_their_runner(env, web):
    r = post(web, "/api/auto/sell", {"trail_percent": "5", "hold_days": "20"})
    assert r.status_code == 409 and r.json()["sell_error"]
    r = post(web, "/api/auto/buy", {"action": "save", "amount": "50000"})
    assert r.status_code == 409 and r.json()["buy_error"]
