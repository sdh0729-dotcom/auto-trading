"""LightGBM ranking model, retrained walking forward. The parameters are fixed in the plan
and are not tuned."""
from __future__ import annotations

from datetime import date

import lightgbm as lgb
import pandas as pd

RETRAIN_DAYS = 63
LGBM_PARAMS = {
    "objective": "regression", "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 15,
    "min_data_in_leaf": 500, "feature_fraction": 1.0, "seed": 0, "deterministic": True,
    "force_row_wise": True, "num_threads": 1, "verbosity": -1,
}


def _fit(X: pd.DataFrame, y: pd.Series) -> lgb.Booster:
    return lgb.train(dict(LGBM_PARAMS), lgb.Dataset(X.to_numpy(), label=y.to_numpy()))


def walk_forward(X: pd.DataFrame, y: pd.Series, dates: pd.DatetimeIndex, start: date,
                 end: date, horizon: int) -> pd.Series:
    """Scores of every X row dated in [start, end]. Every RETRAIN_DAYS trading days a model is
    fit on all labelled rows whose label (which reads the open `horizon` + 1 days later) is
    complete before the first day it predicts."""
    day = X.index.get_level_values("date")
    labelled = y.reindex(X.index)
    predicted = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    out = []
    for k in range(0, len(predicted), RETRAIN_DAYS):
        block = predicted[k:k + RETRAIN_DAYS]
        last = dates.get_loc(block[0]) - horizon - 2
        if last < 0:
            raise ValueError(f"no training data before {block[0].date()}")
        train = (day <= dates[last]) & labelled.notna().to_numpy()
        if not train.any():
            raise ValueError(f"no labelled rows before {block[0].date()}")
        booster = _fit(X[train], labelled[train])
        test = X[(day >= block[0]) & (day <= block[-1])]
        if len(test):
            out.append(pd.Series(booster.predict(test.to_numpy()), index=test.index))
    if not out:
        return pd.Series(dtype=float, name="score", index=X.index[:0])
    scores = pd.concat(out)
    scores.name = "score"
    return scores
