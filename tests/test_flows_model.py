"""Walk-forward ranking model on small synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from autotrade.flows import model

DATES = pd.bdate_range("2020-01-01", periods=300)
SYMBOLS = [f"{i:06d}" for i in range(30)]


def planted(seed: int = 0):
    """The label follows column `a`; column `b` is noise."""
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([DATES, SYMBOLS], names=["date", "symbol"])
    X = pd.DataFrame({"a": rng.random(len(index)), "b": rng.random(len(index))}, index=index)
    y = (X["a"] + rng.normal(0, 0.1, len(index))).groupby(level="date").rank(pct=True)
    return X, y


def spy(monkeypatch):
    fits = []
    real = model._fit

    def fit(X, y):
        fits.append(X.index.get_level_values("date"))
        return real(X, y)
    monkeypatch.setattr(model, "_fit", fit)
    return fits


def test_purge_excludes_labels_reaching_prediction(monkeypatch):
    X, y = planted()
    fits = spy(monkeypatch)
    start = DATES[150]
    model.walk_forward(X, y, DATES, start.date(), DATES[-1].date(), horizon=5)
    for k, trained in enumerate(fits):
        first = DATES.get_loc(start) + k * model.RETRAIN_DAYS
        last = DATES.get_loc(trained.max())
        # the label of day `last` reads the open of last + 1 + 5, which must precede `first`
        assert last + 6 < first
        assert last == first - 7


def test_retrains_every_63_days(monkeypatch):
    X, y = planted()
    fits = spy(monkeypatch)
    scores = model.walk_forward(X, y, DATES, DATES[150].date(), DATES[-1].date(), horizon=5)
    assert len(fits) == int(np.ceil(150 / 63))
    assert scores.index.get_level_values("date").min() == DATES[150]
    assert scores.index.get_level_values("date").max() == DATES[-1]
    assert len(scores) == 150 * len(SYMBOLS)


def test_same_input_same_scores():
    X, y = planted()
    args = (DATES, DATES[200].date(), DATES[-1].date(), 5)
    pd.testing.assert_series_equal(model.walk_forward(X, y, *args),
                                   model.walk_forward(X, y, *args))


def test_learns_planted_signal():
    X, y = planted()
    scores = model.walk_forward(X, y, DATES, DATES[200].date(), DATES[-1].date(), horizon=5)
    assert scores.corr(X.loc[scores.index, "a"]) > 0.9
