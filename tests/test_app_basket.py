"""The watch basket. Fakes and a tmp data root only: no server, no network."""
from __future__ import annotations

import stat
from datetime import date
from urllib.parse import urlencode

import pytest

from autotrade.app import basket, security, stocks
from tests.test_app_stocks import Toss, bars, logged_in, meta

UNKNOWN = "확인 불가"
NOW = 1_800_000_000.0                       # the clock of `logged_in`: 2027-01-15 KST


@pytest.fixture(autouse=True)
def listed():
    stocks.clear_cache()
    meta({"005930": ("삼성전자", False),
          **{f"{i:06d}": (f"종목{i}", False) for i in range(1, 32)}})
    yield
    stocks.clear_cache()


def post(client, fields, csrf=True):
    fields = dict(fields)
    if csrf:
        fields["csrf"] = security.csrf_token(client.cookies["session"])
    return client.post("/basket", content=urlencode(fields),
                       headers={"content-type": "application/x-www-form-urlencoded",
                                "origin": "http://localhost"})


def test_add_remove_roundtrip():
    assert basket.load() == []
    assert basket.add("005930") is None and basket.add("005930") is None
    assert basket.load() == ["005930"]
    assert stat.S_IMODE(basket.path().stat().st_mode) == 0o600
    assert basket.remove("005930") is None
    assert basket.load() == []


def test_limit_and_unknown_symbol():
    for i in range(1, 31):
        assert basket.add(f"{i:06d}") is None
    assert "30" in basket.add("000031")
    assert basket.add("999999")
    assert len(basket.load()) == basket.MAX_ITEMS == 30


@pytest.mark.parametrize("content", ["{oops", '{"a": 1}', "[1, 2]"])
def test_broken_file_is_not_overwritten(content):
    basket.path().parent.mkdir(parents=True, exist_ok=True)
    basket.path().write_text(content, encoding="utf-8")
    assert basket.load() is None
    assert basket.add("005930") and basket.remove("005930")
    assert basket.path().read_text(encoding="utf-8") == content
    r = logged_in(Toss()).get("/basket")
    assert r.status_code == 200 and UNKNOWN in r.text


def test_page_shows_change_from_the_previous_close():
    bars("005930", [90.0, 100.0], start="2027-01-13")      # last one is yesterday
    basket.add("005930")
    text = logged_in(Toss(price="110")).get("/basket").text
    assert "삼성전자" in text and "110원" in text and "+10.00%" in text
    assert 'href="/orders?symbol=005930"' in text
    unknown = logged_in(Toss(price=None)).get("/basket").text
    assert UNKNOWN in unknown and "0.00%" not in unknown


def test_todays_stored_close_is_not_the_previous_close():
    bars("005930", [100.0, 110.0], start="2027-01-14")     # 14th and today, the 15th
    basket.add("005930")
    assert "+10.00%" in logged_in(Toss(price="110")).get("/basket").text


def test_post_adds_removes_and_needs_csrf():
    client = logged_in(Toss())
    assert post(client, {"symbol": "005930", "action": "add"}, csrf=False).status_code == 403
    assert not basket.path().exists()
    r = post(client, {"symbol": "005930", "action": "add"})
    assert r.status_code == 303 and r.headers["location"] == "/basket"
    assert 'value="remove"' in client.get("/stocks/005930").text
    assert post(client, {"symbol": "005930", "action": "remove"}).status_code == 303
    assert 'value="add"' in client.get("/stocks/005930").text
    bad = post(client, {"symbol": "999999", "action": "add"})
    assert bad.status_code == 400
    assert post(client, {"symbol": "005930", "action": "x"}).status_code == 400
