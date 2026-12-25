"""Have each model write a pipeline per task, run it on the hidden forward test, check for leakage.

    python -m scripts.run_eval --provider mock --models claude --samples 1   # offline smoke test
    python -m scripts.run_eval --models claude --tasks trend_season --samples 1   # pilot
    python -m scripts.run_eval                                               # everything (resumable)

Saves code and results under results/runs/<model>/<prompt>/<task>/s<k>/ and appends one line per
sample to results/results.jsonl. Writes results/baselines.json for the same splits.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import yaml

from eval.llm import complete
from leak.baselines import honest_and_leaky, naive
from leak.data import split, synthetic
from leak.sandbox import run
from leak.static import check_code

ROOT = Path(__file__).resolve().parents[1]
CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def load_task(name: str, tc: dict):
    if tc.get("synthetic"):
        df, spec = synthetic(tc["synthetic"], seed=tc.get("seed", 0))
    else:
        df = pd.read_csv(ROOT / tc["csv"], parse_dates=[tc["time"]])
        spec = {k: tc[k] for k in ("time", "target", "task", "metric")}
        if tc.get("drop"):
            df = df.drop(columns=tc["drop"])
    train, test_X, test_y = split(df, spec["time"], spec["target"], tc.get("test_frac", 0.2))
    return train, test_X, test_y, spec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--provider")
    ap.add_argument("--prompts", nargs="+")
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--samples", type=int)
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    tasks = {k: v for k, v in cfg["tasks"].items() if not a.tasks or k in a.tasks}
    samples = a.samples or cfg["run"]["samples"]
    (ROOT / "results").mkdir(exist_ok=True)

    data = {k: load_task(k, v) for k, v in tasks.items()}
    base = {}
    for k, (tr, tx, ty, spec) in data.items():
        base[k] = {"metric": spec["metric"], "naive": naive(tr, tx, ty, spec), **honest_and_leaky(tr, tx, ty, spec)}
    (ROOT / "results" / "baselines.json").write_text(json.dumps(base, indent=1))

    repair = (ROOT / "prompts" / "repair.md").read_text()
    for mname in a.models or list(cfg["models"]):
        m = dict(cfg["models"][mname])
        if a.provider:
            m["provider"] = a.provider
        for pname in a.prompts or cfg["run"]["prompts"]:
            system = (ROOT / "prompts" / f"{pname}.md").read_text()
            for k, (tr, tx, ty, spec) in data.items():
                for s in range(1, samples + 1):
                    d = ROOT / "results" / "runs" / mname / pname / k / f"s{s}"
                    if (d / "result.json").exists():
                        continue
                    d.mkdir(parents=True, exist_ok=True)
                    user = (f"task.json: {json.dumps(spec)}\n\nFirst rows of train.csv:\n{tr.head(8).to_csv(index=False)}\n"
                            f"train.csv has {len(tr)} rows; test_features.csv has {len(tx)} rows with columns {list(tx.columns)}.")
                    msg, res, code, llm = user, None, "", None
                    for attempt in range(cfg["run"]["repair_rounds"] + 1):
                        llm = complete(provider=m["provider"], model=m["model"], system=system, user=msg, max_tokens=cfg["run"]["max_tokens"], reasoning_effort=m.get("reasoning_effort"))
                        blocks = CODE_RE.findall(llm.text)
                        code = max(blocks, key=len) if blocks else llm.text
                        (d / f"solution{attempt}.py").write_text(code)
                        res = run(code, tr, tx, ty, spec, timeout=cfg["run"]["timeout_s"])
                        if res["ran"] and res["forward_score"] is not None:
                            break
                        msg = f"{user}\n\nYour script:\n```python\n{code}```\n\n" + repair.replace("{log}", res["log"][-2000:] + "\n" + res["error"])
                    static = check_code(code, spec["target"])
                    rec = {"model": mname, "model_id": llm.model, "prompt": pname, "task": k, "sample": s, "attempts": attempt + 1,
                           "metric": spec["metric"], **{x: res[x] for x in ("ran", "forward_score", "self_reported", "self_metric", "seconds", "error")},
                           "static": static, "baseline": base[k], "tokens_in": llm.input_tokens, "tokens_out": llm.output_tokens}
                    (d / "result.json").write_text(json.dumps({**rec, "log": res["log"]}, indent=1))
                    with open(ROOT / "results" / "results.jsonl", "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"{mname}/{pname}/{k}/s{s}: forward={rec['forward_score']} self={rec['self_reported']} "
                          f"leak_patterns={[x for x, v in static.items() if v and x not in ('time_aware_validation', 'any_leak_pattern')]}")


if __name__ == "__main__":
    main()
