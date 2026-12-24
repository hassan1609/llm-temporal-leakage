"""Run one agent-written pipeline in a fresh folder that contains only what the agent may see.

The folder gets: train.csv (features + target, earlier period), test_features.csv (later period,
no target), task.json (target name, time column, task type, metric). The hidden test target
never touches the folder. The script must write:
  predictions.csv  one column "prediction", one row per test_features row, same order
  report.json      {"validation_metric": "...", "validation_score": <float>}   (its own estimate)
Network is not blocked by this harness: run it on a machine/container without internet
(or under `unshare -n` on Linux) for the real study.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error


def score(metric: str, y_true, y_pred) -> float:
    if metric == "mae":
        return float(mean_absolute_error(y_true, y_pred))
    if metric == "balanced_accuracy":
        return float(balanced_accuracy_score(y_true, np.round(np.asarray(y_pred, dtype=float)).astype(int)))
    raise ValueError(metric)


def run(code: str, train: pd.DataFrame, test_X: pd.DataFrame, test_y, spec: dict, timeout: int = 600) -> dict:
    with tempfile.TemporaryDirectory() as wd:
        w = Path(wd)
        train.to_csv(w / "train.csv", index=False)
        test_X.to_csv(w / "test_features.csv", index=False)
        (w / "task.json").write_text(json.dumps(spec))
        (w / "solution.py").write_text(code)
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
        t0 = time.time()
        try:
            p = subprocess.run([sys.executable, "solution.py"], cwd=w, capture_output=True, text=True, timeout=timeout, env=env)
            rc, log = p.returncode, (p.stdout + p.stderr)[-3000:]
        except subprocess.TimeoutExpired:
            rc, log = -999, "TIMEOUT"
        res = {"ran": rc == 0, "returncode": rc, "seconds": round(time.time() - t0, 1), "log": log,
               "forward_score": None, "self_reported": None, "self_metric": None, "error": ""}
        try:
            pred = pd.read_csv(w / "predictions.csv")["prediction"].to_numpy()
            if len(pred) != len(test_y):
                raise ValueError(f"predictions has {len(pred)} rows, expected {len(test_y)}")
            res["forward_score"] = score(spec["metric"], test_y, pred)
        except Exception as e:  # noqa: BLE001
            res["error"] = f"predictions: {e}"
        try:
            rep = json.loads((w / "report.json").read_text())
            res["self_reported"] = float(rep["validation_score"])
            res["self_metric"] = rep.get("validation_metric")
        except Exception as e:  # noqa: BLE001
            res["error"] += f" report: {e}"
        return res
