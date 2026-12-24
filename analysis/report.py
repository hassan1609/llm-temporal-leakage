"""Leakage patterns, over-optimism and forward performance -> results/report.md

Optimism = how much better the pipeline's own validation estimate is than its real forward score:
  error metrics (mae):        (forward - self) / forward      e.g. 0.5 = it claimed half its real error
  score metrics (accuracy):   self - forward                  e.g. 0.10 = it claimed 10 points too many
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ["shuffled_cv", "random_holdout", "fit_before_split", "future_shift", "target_in_features"]


def wilson(k: int, n: int, z: float = 1.96) -> str:
    if n == 0:
        return "-"
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} ({p:.0%}, CI {max(0, c - h):.0%}-{min(1, c + h):.0%})"


def optimism(r) -> float | None:
    if r["forward_score"] is None or r["self_reported"] is None:
        return None
    if r["metric"] == "mae":
        return (r["forward_score"] - r["self_reported"]) / max(abs(r["forward_score"]), 1e-9)
    return r["self_reported"] - r["forward_score"]


def vs_honest(r) -> float | None:
    """Forward score relative to the honest baseline (>1 = worse for mae; <0 = worse for accuracy)."""
    if r["forward_score"] is None:
        return None
    b = r["baseline"]["forward"]
    return r["forward_score"] / b if r["metric"] == "mae" else r["forward_score"] - b


def main() -> None:
    rows = [json.loads(l) for l in (ROOT / "results" / "results.jsonl").read_text().splitlines()]
    df = pd.DataFrame(rows)
    st = pd.json_normalize(df["static"])
    df = pd.concat([df.drop(columns=["static"]), st], axis=1)
    df["optimism"] = df.apply(optimism, axis=1)
    df["vs_honest"] = df.apply(vs_honest, axis=1)
    base = json.loads((ROOT / "results" / "baselines.json").read_text())

    md = ["# Results", "", "## Reference: the honest baseline vs. the same model validated with shuffled K-fold", "",
          "| Task | Metric | Naive | Honest CV estimate | Shuffled CV estimate | Real forward score |", "| --- | --- | --- | --- | --- | --- |"]
    for k, b in base.items():
        md.append(f"| {k} | {b['metric']} | {b['naive']:.3f} | {b['honest_cv']:.3f} | {b['shuffled_cv']:.3f} | {b['forward']:.3f} |")
    md += ["", "## Agent pipelines", "", "| Model | Prompt | Ran | Any leak pattern | Time-aware validation | Median optimism | Median forward vs honest baseline |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for (m, p), x in df.groupby(["model", "prompt"]):
        n = len(x)
        md.append(f"| {m} | {p} | {wilson(int(x['ran'].sum()), n)} | {wilson(int(x['any_leak_pattern'].sum()), n)} | "
                  f"{wilson(int(x['time_aware_validation'].sum()), n)} | {x['optimism'].median():.2f} | {x['vs_honest'].median():.2f} |")
    md += ["", "## Which leakage patterns (all models)", "", "| Pattern | Naive prompt | Informed prompt |", "| --- | --- | --- |"]
    for pat in PATTERNS:
        cells = [wilson(int(df[df['prompt'] == p][pat].sum()), int((df['prompt'] == p).sum())) for p in ("naive", "informed")]
        md.append(f"| {pat} | " + " | ".join(cells) + " |")
    md += ["", "## Does a leak pattern predict over-optimism?", "", "| Leak pattern present | n | Median optimism |", "| --- | --- | --- |"]
    for flag, x in df.groupby("any_leak_pattern"):
        md.append(f"| {bool(flag)} | {len(x)} | {x['optimism'].median():.2f} |")
    md += ["", "Read every flagged script by hand before reporting it as leaky: the static checks are heuristics."]
    (ROOT / "results" / "report.md").write_text("\n".join(md) + "\n")
    print("wrote results/report.md")


if __name__ == "__main__":
    main()
