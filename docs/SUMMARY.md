# bridgeplan in two minutes

## What it is

bridgeplan forecasts bridge condition ratings from the public FHWA National Bridge Inventory (NBI) and picks a budget-limited 10-year work plan. Forecasts are scored on later years than the ones they were fitted on, and the plan from a MILP solver is compared with simple rules (worst-first and a greedy ratio) on the same costs and benefits.

## Why it matters

Bridge owners have to choose which bridges to repair each year with a fixed budget. A deterioration model scored on a random split of bridges says little about future years, and the common worst-first rule ignores how fast a bridge declines, how much deck area is at stake and what the work costs. This repo puts both parts in one checked pipeline on real public data.

## What is in it

- `src/bridgeplan/fetch.py` and `nbi.py`: download of the pinned yearly NBI zips with sha256 checks and a layout gate, and the fixed-width record reader.
- `src/bridgeplan/panel.py`: one row per bridge and inspection, rebuilt per origin year so later corrections cannot leak into a model.
- `src/bridgeplan/markov.py`, `cohorts.py` and `baselines.py`: cohort Markov chains fitted by EM, next to persistence and per-gap empirical baselines.
- `src/bridgeplan/evaluate.py`, `metrics.py` and `multistep.py`: forward holdout windows, log loss, RPS and Brier with bootstrap intervals, and a three to five year check of the chance of poor condition.
- `src/bridgeplan/options.py`, `plan.py` and `ladder.py`: work options with costs and risk, the MILP with HiGHS, and the three baseline plans.
- `site/`: a static demo page built from the examples sample.

## How to run it

```
python -m venv .venv
.venv/bin/python -m pip install -c constraints.txt -e ".[dev]"
.venv/bin/python benchmarks/bench_plan.py --quick
.venv/bin/python scripts/reproduce_readme.py --check
```

These use the committed `examples/` sample only, so nothing is downloaded.

## What was checked

- CI runs ruff, `mypy --strict`, pytest on Python 3.11 to 3.14 with a 100 percent coverage gate, the regression checks on `examples/`, the README number check and a browser check of the demo page. A hosted CI run on 9 December 2026 had 1444 tests passed on Python 3.13 at 100 percent coverage.
- The README result tables come from one full run on the downloaded NBI files (44 minutes on one machine), stored in `src/bridgeplan/measured.json` and checked against the README in CI.
- In that run the cohort chain has a log loss of 0.4541 in the 2023 to 2025 window, against 0.5699 for persistence and 0.4584 for the per-gap baseline.

## Limits

- In the full run the MILP plan has the same value as the greedy ratio plan at every budget level, so the run does not show the solver ahead of the greedy rule.
- Condition ratings are visual inspector judgments, and work done on a bridge is only inferred from two fields.
- The full run was made once, on one machine and one Python version. Its comparison form was tested on small inputs only.
- Plan values are expected values under the fitted model for a national sample, not for any owner's network. Unit costs are state averages.
