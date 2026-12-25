"""Re-run the static leak checks over saved solutions (no model calls) and rewrite results.jsonl.

    python -m scripts.rescore_static

Use after changing leak/static.py; the run's scores and logs are left as they were.
"""
from __future__ import annotations

import json
from pathlib import Path

from leak.static import check_code

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = ROOT / "results" / "results.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    for r in rows:
        d = ROOT / "results" / "runs" / r["model"] / r["prompt"] / r["task"] / f"s{r['sample']}"
        sols = sorted(d.glob("solution*.py"))
        if sols:
            r["static"] = check_code(sols[-1].read_text(), r.get("target") or _target(r["task"]))
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"re-scored {len(rows)} rows")


def _target(task: str) -> str:
    import yaml
    from leak.data import synthetic
    tc = yaml.safe_load((ROOT / "config.yaml").read_text())["tasks"][task]
    return tc["target"] if "target" in tc else synthetic(tc["synthetic"], seed=tc.get("seed", 0))[1]["target"]


if __name__ == "__main__":
    main()
