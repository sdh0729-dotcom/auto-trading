import numpy as np
import pandas as pd
import pytest

from autotrade.alloc import dividends as dv


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADE_ALLOC_CACHE", str(tmp_path))
    dv.reset_missing()


def _close(vals, start="2024-01-02", freq="B"):
    idx = pd.date_range(start, periods=len(vals), freq=freq)
    return pd.DataFrame({"A": vals}, index=idx)


def test_total_return_adds_dividend_on_ex_date():
    close = _close([100.0, 100.0, 99.0])
    divs = {"A": pd.Series([1.0], index=[close.index[2]])}
    r = dv.total_log_returns(close, divs)
    assert np.isnan(r["A"].iloc[0])
    assert r["A"].iloc[1] == 0.0
    assert r["A"].iloc[2] == pytest.approx(np.log(100.0 / 100.0))


def test_ex_date_on_holiday_moves_forward():
    close = _close([100.0] * 4)  # Tue Wed Thu Fri
    close = close.drop(close.index[1])  # Wed is a holiday -> Tue, Thu, Fri
    divs = {"A": pd.Series([2.0], index=[pd.Timestamp("2024-01-03")])}
    r = dv.total_log_returns(close, divs)
    assert r["A"].iloc[1] == pytest.approx(np.log(102.0 / 100.0))
    assert r["A"].iloc[2] == 0.0


def test_ex_date_after_last_close_ignored_and_nan_propagates():
    close = _close([100.0, np.nan, 100.0, 100.0])
    divs = {"A": pd.Series([1.0], index=[pd.Timestamp("2030-01-01")])}
    r = dv.total_log_returns(close, divs)
    assert r["A"].iloc[1:3].isna().all()
    assert r["A"].iloc[3] == 0.0


def test_fetch_failure_is_empty_and_reported(monkeypatch):
    def boom(sym):
        raise RuntimeError("net down")

    monkeypatch.setattr(dv, "_fetch_dividends", boom)
    out = dv.load_dividends(["A"])
    assert out["A"].empty
    assert dv.missing_dividends() == ["A"]


def test_no_dividends_ever_is_not_missing(monkeypatch):
    monkeypatch.setattr(dv, "_fetch_dividends", lambda s: pd.Series(dtype=float))
    out = dv.load_dividends(["A"])
    assert out["A"].empty
    assert dv.missing_dividends() == []


def test_cache_reused_without_network(monkeypatch):
    s = pd.Series([0.5], index=pd.to_datetime(["2024-01-03"]))
    monkeypatch.setattr(dv, "_fetch_dividends", lambda sym: s)
    dv.load_dividends(["A"])

    def boom(sym):
        raise RuntimeError("no network")

    monkeypatch.setattr(dv, "_fetch_dividends", boom)
    out = dv.load_dividends(["A"])
    assert out["A"].iloc[0] == 0.5
    assert out["A"].index[0] == pd.Timestamp("2024-01-03")
    assert dv.missing_dividends() == []
    dv.load_dividends(["A"], refresh=True)
    assert dv.missing_dividends() == ["A"]
