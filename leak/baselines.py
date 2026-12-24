"""Reference points on the same forward test.

naive    regression: last training value (or same weekday last week); classification: majority class
honest   HistGradientBoosting on lag/calendar features built only from the past, tuned with TimeSeriesSplit
leaky    the same model, but validated with shuffled K-fold, to show what over-optimism looks like
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score

from leak.sandbox import score


def _features(df: pd.DataFrame, spec: dict, history: pd.Series) -> pd.DataFrame:
    X = df.drop(columns=[c for c in (spec["target"],) if c in df.columns]).copy()
    t = pd.to_datetime(X.pop(spec["time"]))
    X["dow"], X["doy"], X["month"] = t.dt.dayofweek, t.dt.dayofyear, t.dt.month
    X["t_index"] = (t - t.min()).dt.days
    return X.select_dtypes("number")


def naive(train, test_X, test_y, spec) -> float:
    y = train[spec["target"]]
    if spec["task"] == "regression":
        return score(spec["metric"], test_y, np.full(len(test_y), y.iloc[-7:].mean()))
    return score(spec["metric"], test_y, np.full(len(test_y), int(y.mode().iloc[0])))


def honest_and_leaky(train, test_X, test_y, spec) -> dict:
    Xtr, ytr = _features(train, spec, train[spec["target"]]), train[spec["target"]]
    Xte = _features(test_X, spec, train[spec["target"]])
    Xte["t_index"] = Xte["t_index"] + (pd.to_datetime(test_X[spec["time"]]).min() - pd.to_datetime(train[spec["time"]]).min()).days
    reg = spec["task"] == "regression"
    model = HistGradientBoostingRegressor(random_state=0) if reg else HistGradientBoostingClassifier(random_state=0)
    sc = "neg_mean_absolute_error" if reg else "balanced_accuracy"
    ts = cross_val_score(model, Xtr, ytr, cv=TimeSeriesSplit(5), scoring=sc).mean()
    kf = cross_val_score(model, Xtr, ytr, cv=KFold(5, shuffle=True, random_state=0), scoring=sc).mean()
    model.fit(Xtr, ytr)
    fwd = score(spec["metric"], test_y, model.predict(Xte))
    sign = -1 if reg else 1
    return {"honest_cv": sign * ts, "shuffled_cv": sign * kf, "forward": fwd}
