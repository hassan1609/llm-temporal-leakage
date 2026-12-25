"""Static checks of an agent-written pipeline for temporal leakage patterns.

Each check returns True if the pattern is present. They are heuristics (regex on the code),
so every flagged script is also read by hand before it is counted as leaky in the paper.
"""
from __future__ import annotations

import re

CHECKS = {
    # random K-fold / shuffled split on time-ordered data
    "shuffled_cv": [r"\bKFold\s*\((?![^)]*shuffle\s*=\s*False)", r"StratifiedKFold\s*\(", r"shuffle\s*=\s*True",
                    r"cross_val_score\s*\((?![^)]*TimeSeriesSplit)[^)]*cv\s*=\s*\d"],
    "random_holdout": [r"train_test_split\s*\((?![^)]*shuffle\s*=\s*False)"],
    # preprocessing fitted on all rows before splitting
    # (a bare `.fit(X, y)` is not flagged: X is usually the training matrix, which is correct)
    "fit_before_split": [r"\.fit(_transform)?\s*\(\s*(df|data|full|full_df|all_data|combined)\b(?!_train)",
                         r"\.fit(_transform)?\s*\(\s*pd\.concat\s*\(\s*\[[^\]]*(test|te\b|X_test|test_df)"],
    # preprocessing fitted on train and test rows stacked together (transductive leakage)
    "train_test_concat": [r"concat\s*\(\s*\[[^\]]*\b(train|tr|train_df)\b[^\]]*\b(test|te|test_df|test_features)\b"],
    # features that look into the future
    "future_shift": [r"\.shift\s*\(\s*-\s*\d", r"rolling\s*\([^)]*center\s*=\s*True", r"\.bfill\s*\(|fillna\s*\([^)]*method\s*=\s*['\"]bfill"],
    # target used to build features
    "target_in_features": [r"groupby\([^)]*\)\s*\[\s*['\"]?TARGET['\"]?\s*\]\s*\.transform\s*\(\s*['\"]mean"],
}
TIME_AWARE = [r"TimeSeriesSplit", r"shuffle\s*=\s*False", r"\.iloc\[\s*:\s*int\(", r"sort_values\("]


def check_code(code: str, target: str) -> dict:
    out = {}
    for name, pats in CHECKS.items():
        out[name] = any(re.search(p.replace("TARGET", re.escape(target)), code) for p in pats)
    out["time_aware_validation"] = any(re.search(p, code) for p in TIME_AWARE)
    out["any_leak_pattern"] = any(out[k] for k in CHECKS)
    return out
