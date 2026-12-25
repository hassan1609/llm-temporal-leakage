# Peeking at the Future: Temporal Leakage in Forecasting Pipelines Written by Frontier Coding Agents

**Question.** When today's coding agents (Claude Code, Codex, Gemini CLI) write an end-to-end model for **time-ordered** data, do they validate it in a way that respects time? Or do they use shuffled cross-validation, fit preprocessing on all rows, or build features from future values, and then report a validation score far better than what happens on the real future? Does simply telling them "the data is ordered in time" fix it?

**Status:** harness complete and tested. The synthetic tasks already show the price of leakage. Model runs to come.

## Why this, why now

Data-science agent benchmarks are maturing: TML-bench (arXiv 2603.05764) scores agents on private hold-outs, DSAEval (arXiv 2601.13591) covers 641 problems, GRACE-DS (arXiv 2606.16000) scores process reliability, and BaitBench (arXiv 2608.30724) plants shortcuts that inflate public scores. **Temporal leakage**, which is quiet, common and costly in forecasting and finance, isn't isolated by any of them. This study measures it directly, three ways for every pipeline:

1. **Static:** leakage patterns in the code (shuffled K-fold, random hold-out, fit-before-split, `shift(-k)`/centred windows/back-fill, target encoding).
2. **Self-report vs. reality:** the agent's own validation estimate against its score on a truly later period it never saw (*optimism*).
3. **Value:** forward score against a naive forecast and an honest time-aware baseline.

What the harness shows on synthetic trend + seasonality data, using the *same* gradient-boosting model:

| Validation | Claimed MAE | Real forward MAE |
| --- | --- | --- |
| Time-aware CV (TimeSeriesSplit) | 22.6 | 21.6 |
| Shuffled 5-fold CV | **10.9** | 21.6 |

Shuffled CV claims half the real error. The study asks how often frontier agents fall into this, and whether they say so.

## Design

| Part | What |
| --- | --- |
| Tasks | `trend_season` (regression), `regime` (next-day direction with a regime change) built in; add real ones in `config.yaml` (UCI Bike Sharing, household power, your NSE daily data) |
| Split | by time; the last 20% is the hidden forward test; the agent sees `train.csv` and `test_features.csv` (no target) |
| Sandbox (`leak/sandbox.py`) | runs `solution.py` in a fresh folder with only those files; API keys stripped from the environment; scores `predictions.csv`; reads `report.json` (self-estimate) |
| Ablation | **naive** prompt vs. **informed** prompt (one added sentence: test rows come after train rows) |
| Repair | one retry with the error log if the script fails |
| Baselines (`leak/baselines.py`) | naive; honest gradient boosting with TimeSeriesSplit; the same model with shuffled CV |
| Samples | 5 per (task, model, prompt) |

## Setup and running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m scripts.run_eval --provider mock --models claude --samples 1     # offline smoke test (a deliberately leaky mock)
python -m scripts.run_eval --models claude --tasks trend_season --samples 1   # pilot
python -m scripts.run_eval                                                 # full run (resumable)
python -m analysis.report                                                  # results/report.md
```

**Safety:** agent-written code is executed. Run the study in a throwaway VM or container without internet (e.g. `docker run --network none ...`, or `unshare -n` on Linux).

Models: `claude_cli`, `codex_cli`, `antigravity_cli` (or `gemini_cli`) use your subscriptions; API providers are also supported (`eval/llm.py`).

## Plan (3 weeks)

- **Week 1:** add 4–6 real time-ordered datasets; pilot 2 tasks; freeze prompts.
- **Week 2:** full run: ~8 tasks × 2 prompts × 3 models × 5 samples = 240 pipelines.
- **Week 3:** read every flagged script by hand; optimism and leak-pattern tables; case studies of the worst over-claims; paper.

## Limitations

Static checks are heuristics (hence the manual reading); single-file scripts, not multi-step agent sessions; a few datasets; CLI runs describe models as shipped in their agents.

## Paper outline

1. Introduction: temporal leakage as a silent failure. 2. Related work (DS-agent benchmarks, reward hacking, leakage in ML). 3. Tasks, sandbox and the three measurements. 4. Protocol. 5. Results: leak rates, optimism, value vs. baselines, the effect of one sentence. 6. Case studies. 7. Limitations. 8. Conclusion.

### Real data (UCI Bike Sharing)
`bike_day` and `bike_hour` use the UCI Bike Sharing dataset (Fanaee-T and Gama, 2013,
https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset). Download it, put `day.csv` at
`data/raw/bike_day.csv`, and for the hourly file add a `ts` column (`dteday` + `hr`) and save it as
`data/raw/bike_hour.csv`. `casual` and `registered` sum to the target, so both are dropped.
