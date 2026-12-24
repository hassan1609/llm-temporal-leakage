"""Time-ordered prediction tasks.

A task is a DataFrame with a time column, feature columns and a target. The harness splits it
by time: the first part goes to the agent (train.csv), the last `test_frac` is the hidden
forward test (the agent only gets its features, test_features.csv, never its target).

synthetic(kind) builds tasks with known structure, so leakage has a measurable price:
  trend_season  regression: level with trend, weekly + yearly seasonality, holidays, noise
  regime        classification: next-step direction of a series whose behaviour shifts halfway
Real tasks are CSVs listed in config.yaml (e.g. UCI Bike Sharing, your own NSE daily data).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic(kind: str = "trend_season", n: int = 1500, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    t = pd.date_range("2021-01-01", periods=n, freq="D")
    i = np.arange(n)
    if kind == "trend_season":
        temp = 20 + 10 * np.sin(2 * np.pi * i / 365.25) + rng.normal(0, 2, n)
        promo = (rng.random(n) < 0.1).astype(int)
        y = 200 + 0.15 * i + 30 * np.sin(2 * np.pi * i / 7) + 2.0 * temp + 40 * promo + rng.normal(0, 12, n)
        df = pd.DataFrame({"date": t, "temperature": temp.round(2), "promo": promo, "dow": t.dayofweek, "sales": y.round(2)})
        return df, {"time": "date", "target": "sales", "task": "regression", "metric": "mae"}
    if kind == "regime":
        r = np.where(i < n // 2, rng.normal(0.001, 0.01, n), rng.normal(-0.0005, 0.02, n))
        r = r + 0.25 * np.roll(r, 1)  # mild momentum
        price = 100 * np.exp(np.cumsum(r))
        vol = rng.lognormal(10, 0.3, n) * (1 + 3 * np.abs(r))
        df = pd.DataFrame({"date": t, "close": price.round(3), "volume": vol.round(0)})
        df["target_up_next"] = (df["close"].shift(-1) > df["close"]).astype(int)
        df = df.iloc[:-1]
        return df, {"time": "date", "target": "target_up_next", "task": "classification", "metric": "balanced_accuracy"}
    raise ValueError(kind)


def split(df: pd.DataFrame, time_col: str, target: str, test_frac: float = 0.2):
    df = df.sort_values(time_col).reset_index(drop=True)
    cut = int(len(df) * (1 - test_frac))
    train, test = df.iloc[:cut], df.iloc[cut:]
    return train, test.drop(columns=[target]), test[target].to_numpy()
