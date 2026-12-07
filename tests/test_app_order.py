"""The order screen: what a securities app shows before one decides, and an amount in won
turned into a quantity. The review and confirm steps are the old ones (test_app_paper_pages)."""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from autotrade.app import basket, charts, quote
from autotrade.app.paper.ledger import KST
from autotrade.toss.client import CandlePage

from tests.test_app_paper_pages import (Web, env, fresh_cache, meta, orders, DELISTED,  # noqa: F401
                                        ETF, PAPER_BADGE, STOCK)
from tests.test_paper_engine import DAY

COLS = ["timestamp", "open", "high", "low", "close", "volume"]


def daily(rows):
    return pd.DataFrame([{"timestamp": pd.Timestamp(day, tz=KST), "open": o, "high": h,
                          "low": low, "close": c, "volume": v}
                         for day, o, h, low, c, v in rows], columns=COLS)


def minutes(day, closes, start=(9, 1)):
    first = datetime(day.year, day.month, day.day, *start, tzinfo=KST)
    return pd.DataFrame([{"timestamp": pd.Timestamp(first + timedelta(minutes=i)),
                          "open": c, "high": c, "low": c, "close": c, "volume": 10}
                         for i, c in enumerate(closes)], columns=COLS)


ROWS = [(date(2026, 11, 30), 9900, 10300, 9800, 10100, 500),
        (date(2026, 12, 1), 10100, 10200, 9900, 10000, 800),
        (DAY, 10050, 10400, 9950, 10300, 300)]


# ---------------------------------------------------------------- the numbers
def test_the_quote_has_the_change_from_the_previous_close_and_today_so_far():
    got = quote.summarize(CandlePage(daily(ROWS), None),
                          CandlePage(minutes(DAY, [10050, 10200, 10300]), None),
                          {"timestamp": f"{DAY}T09:05:00+09:00", "upperLimitPrice": "13000",
                           "lowerLimitPrice": "7000"}, 10300, DAY)
    assert got["prev_close"] == 10000 and got["change"] == 300 and got["rate"] == pytest.approx(0.03)
    assert (got["open"], got["high"], got["low"], got["volume"]) == (10050, 10400, 9950, 300)
    assert (got["upper"], got["lower"]) == (13000, 7000)
    assert [v for _, v in got["daily"]] == [10100, 10000, 10300]
    assert [label for label, _ in got["minute"]] == ["09:01", "09:02", "09:03"]


def test_before_the_open_the_last_close_is_the_previous_one_and_nothing_is_made_up():
    got = quote.summarize(CandlePage(daily(ROWS[:2]), None), None, None, 10000, DAY)
    assert got["prev_close"] == 10000 and got["change"] == 0
    assert got["open"] is None and got["high"] is None and got["minute"] == []
    assert got["upper"] is None


def test_unknown_stays_unknown():
    got = quote.summarize(None, None, None, None, DAY)
    assert got["change"] is None and got["rate"] is None and got["prev_close"] is None
    assert got["daily"] == [] and got["minute"] == []


def test_the_largest_quantity_whose_total_fits_the_amount():
    def total(qty):
        return qty * 10_010 + round(qty * 10_010 * 0.00015)
    assert quote.quantity_for(total, 500_000) == 49
    assert total(49) <= 500_000 < total(50)
    assert quote.quantity_for(total, 10_000) == 0
    assert quote.quantity_for(total, 0) == 0


def test_a_series_chart_names_its_ends():
    svg = charts.series_svg([("09:01", 100.0), ("09:02", 120.0), ("09:03", 110.0)])
    assert "09:01" in svg and "09:03" in svg and "최고 120" in svg and "최저 100" in svg
    assert charts.series_svg([("09:01", 100.0)]) == ""


# ---------------------------------------------------------------- the pages
@pytest.fixture
def web(env):
    real = env.client.get_candles

    def candles(symbol, interval, before=None, count=200, adjusted=True):
        env.client.calls.append(("candles", symbol, interval))
        if "candles" in env.client.broken:
            raise RuntimeError("candles is down")
        if interval == "1d":
            return CandlePage(daily(ROWS), None)
        return CandlePage(minutes(DAY, [10050, 10200, 10300, 10250]), None)

    env.client.get_candles = candles
    env.client.real_candles = real
    env.at(9, 6)
    return Web(env.engine, env.client)


def test_without_a_stock_it_helps_to_find_one_by_name(env, web):
    basket.add(ETF)
    web.order(quantity="3")                         # something held
    text = web.get("/orders")
    for words in ("종목 이름 또는 코드", "보유 종목", "삼성전자", "관심 바구니", "KODEX 200"):
        assert words in text
    assert f'href="/orders?symbol={STOCK}&amp;side=SELL"' in text
    assert f'href="/orders?symbol={ETF}"' in text


def test_a_search_lists_stocks_that_can_be_ordered(web):
    found = web.get("/orders?q=%EC%82%BC%EC%84%B1")
    block = found.split('id="found"')[1].split("</section>")[0]
    assert f'/orders?symbol={STOCK}' in block and "삼성전자" in block
    assert "삼성옛날" not in block                        # delisted: no order
    assert "검색 결과가 없습니다" in web.get("/orders?q=zzzz")


def test_the_order_page_shows_what_one_decides_on(env, web):
    text = web.get(f"/orders?symbol={STOCK}")
    section = text.split('id="quote"')[1].split("</section>")[0]
    assert "삼성전자" in section and "10,000원" in section
    for words in ("전일 종가", "10,000원", "시가", "10,050원", "고가", "10,400원", "저가", "9,950원",
                  "상한가", "13,000원", "하한가", "7,000원", "거래량"):
        assert words in section
    assert "+0.00%" in section or "0.00%" in section
    assert text.count('<svg class="chart"') == 2 and "09:01" in text
    assert "예수금" in text and "100,000원" in text
    assert PAPER_BADGE in text


def test_the_change_is_shown_with_the_direction(env, web):
    env.client.price[STOCK] = 10_300
    section = web.get(f"/orders?symbol={STOCK}").split('id="quote"')[1].split("</section>")[0]
    assert "+300원" in section and "+3.00%" in section


def test_a_holding_is_shown_with_its_average_price(env, web):
    web.order(quantity="3")
    text = web.get(f"/orders?symbol={STOCK}")
    own = text.split('id="holding"')[1].split("</section>")[0]
    assert "3주" in own and "10,010원" in own


def test_amounts_become_quantities_in_the_page_even_without_script(env, web):
    text = web.get(f"/orders?symbol={STOCK}")
    hints = text.split('id="hints"')[1].split("</p>")[0]
    assert "10만 원 → 9주" in hints and "50만" not in hints       # only what the cash covers
    assert re.search(r'name="amount"', text)


def test_the_script_is_ours_only_and_the_form_tells_it_the_numbers(env, web):
    text = web.get(f"/orders?symbol={STOCK}")
    assert re.findall(r"<script[^>]*>", text) == ['<script src="/static/order.js" defer>']
    form = re.search(r'<form[^>]*id="orderform"[^>]*>', text).group(0)
    for attribute in ("data-price", "data-tick", "data-fee", "data-cash", "data-sellable"):
        assert attribute in form
    assert 'data-tick="10"' in form and 'data-price="10000"' in form


def test_an_amount_alone_is_enough_to_review_a_buy(env, web):
    r = web.review(quantity="", amount="50,010", order_type="LIMIT", price="10,000")
    assert r.status_code == 200
    assert "5주" in r.text and "50,000원" in r.text and "50,008원" in r.text
    assert not orders(env)


def test_the_amount_is_the_most_it_may_cost_commission_included(env, web):
    r = web.review(quantity="", amount="50,010", order_type="LIMIT", price="10,000")
    assert "5주" in r.text                              # 5 x 10,000 + 8 fee fits, not 6
    r = web.review(quantity="", amount="50,000", order_type="LIMIT", price="10,000")
    assert "4주" in r.text                              # 5 would cost 50,008
    r = web.review(quantity="", amount="10,000", order_type="LIMIT", price="10,000")
    assert r.status_code == 400 and "1주 값보다 작습니다" in r.text


def test_an_amount_for_a_market_buy_counts_the_slippage(env, web):
    r = web.review(quantity="", amount="50,000", order_type="MARKET", price="")
    assert "4주" in r.text                              # 10,010 each: 5 would cost 50,050


def test_a_quantity_wins_over_an_amount(env, web):
    r = web.review(quantity="2", amount="900,000", order_type="LIMIT", price="10,000")
    assert "2주" in r.text and "20,000원" in r.text


@pytest.mark.parametrize("amount", ["abc", "-5", "1e9", "0"])
def test_a_bad_amount_is_refused(env, web, amount):
    r = web.review(quantity="", amount=amount)
    assert r.status_code == 400 and not orders(env)


def test_selling_offers_the_whole_holding(env, web):
    web.order(quantity="3")
    text = web.get(f"/orders?symbol={STOCK}&side=SELL")
    assert "전량" in text and re.search(r'<form[^>]*id="orderform"[^>]*data-sellable="3"', text)


def test_when_candles_fail_the_price_is_still_there(env, web):
    env.client.broken.add("candles")
    text = web.get(f"/orders?symbol={STOCK}")
    assert "10,000원" in text and 'action="/orders/review"' in text
    assert "확인 불가" in text and '<svg class="chart"' not in text


def test_a_delisted_stock_cannot_be_ordered(web):
    text = web.get(f"/orders?symbol={DELISTED}")
    assert "상장폐지된 종목은 주문할 수 없습니다" in text and 'id="orderform"' not in text


def test_the_stock_page_goes_to_the_order_page(env, web):
    assert f'href="/orders?symbol={STOCK}"' in web.get(f"/stocks/{STOCK}")


def test_with_little_cash_the_hints_say_why(env, web):
    web.order(quantity="4")
    text = web.get(f"/orders?symbol={STOCK}")
    assert "예수금이 10만 원보다 적어" in text.split('id="hints"')[1].split("</p>")[0]


# ---------------------------------------------------------------- after the review
def test_an_amount_next_to_a_quantity_that_costs_more_is_refused(env, web):
    """What a script that filled the quantity from an old price would send."""
    r = web.review(quantity="5", amount="50,050", order_type="MARKET", price="")
    assert r.status_code == 400 and "금액을 넘" in r.text and not orders(env)
    r = web.review(quantity="4", amount="50,050", order_type="MARKET", price="")
    assert r.status_code == 200                          # 40,040 + fee: within the amount


def test_the_price_is_read_once_for_an_amount(env, web):
    """A price that moves while the order is worked out cannot make it dearer than asked."""
    real = env.client.get_prices
    seen = []

    def climbing(symbols):
        seen.append(1)
        env.client.price[STOCK] = 10_000 + 500 * (len(seen) - 1)
        return real(symbols)

    env.client.get_prices = climbing
    r = web.review(quantity="", amount="50,010", order_type="LIMIT", price="")
    assert r.status_code == 200 and len(seen) == 1
    assert "5주" in r.text and "50,008원" in r.text


def test_the_script_only_shows_an_estimate_and_leaves_the_quantity_to_the_server():
    from pathlib import Path
    js = Path("src/autotrade/app/static/order.js").read_text(encoding="utf-8")
    assert "qty.value = q" not in js and "qty.value = String(q)" not in js.replace(
        "sellable", "")


def test_a_refused_review_keeps_what_was_typed(env, web):
    r = web.review(quantity="", amount="10,000", order_type="LIMIT", price="10,000")
    assert r.status_code == 400
    assert re.search(r'name="amount"[^>]*value="10,000"', r.text)
    assert re.search(r'name="price"[^>]*value="10,000"', r.text)


def test_a_refused_review_does_not_ask_toss_again_for_the_whole_page(env, web):
    web.get(f"/orders?symbol={STOCK}")
    before = len([c for c in env.client.calls if c[0] == "candles"])
    web.review(quantity="", amount="abc")
    web.get(f"/orders?symbol={STOCK}")
    assert len([c for c in env.client.calls if c[0] == "candles"]) == before


def test_when_nothing_can_be_bought_with_the_hint_amounts_it_says_so(env, web):
    env.client.price[STOCK] = 500_000
    env.client.limits[STOCK] = (400_000, 700_000)
    hints = web.get(f"/orders?symbol={STOCK}").split('id="hints"')[1].split("</p>")[0]
    assert "1주도 살 수 없습니다" in hints


def test_the_script_knows_the_tick_of_every_price_band(env, web):
    form = re.search(r'<form[^>]*id="orderform"[^>]*>', web.get(f"/orders?symbol={STOCK}")).group(0)
    ticks = re.search(r'data-ticks="([^"]*)"', form).group(1)
    assert "2000:1" in ticks and "50000:50" in ticks and ticks.endswith(":1000")


def test_the_quantity_has_a_ceiling():
    assert quote.quantity_for(lambda n: n, 10 ** 9, cap=999_999) == 999_999
    assert quote.quantity_for(lambda n: n, 10 ** 9) == 999_999


def test_chart_labels_are_escaped():
    svg = charts.series_svg([("<b>", 1.0), ("a&b", 2.0)])
    assert "<b>" not in svg and "&lt;b&gt;" in svg and "a&amp;b" in svg
