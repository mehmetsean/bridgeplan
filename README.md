# bridgeplan

Planned: bridge deterioration forecasts and budget-limited work plans from public FHWA National Bridge Inventory data, to be measured on forward holdout years.

Status: early, with a static demo in `site/`. The plan for version 0.1 is in [docs/spec.md](docs/spec.md). The NBI reader (field table, record parser and layout gate), `bridgeplan fetch` and `bridgeplan build` exist. The fields, units and measured file sizes are in [docs/nbi_fields.md](docs/nbi_fields.md). The Markov models, the evaluation, the deck area and FHWA state unit costs, `assumptions.json` and the plan options (cost and benefit per bridge, action and year, with pruning and budgets) exist. The MILP and LP bound solvers and the three baselines (worst-first, worst-first-menu, greedy ratio) exist. The plan metrics (expected values for do nothing and each method) and the plan intervals (a bootstrap over bridges for a fixed plan, conditional on the fitted model) exist. The output files (metrics.csv, plan.csv, analysis.md, analysis.html and README.txt) and the `plan` command exist. The size ladder (pruning, reduced-cost fixing, a greedy start and a fix-and-solve step for runs that hit the time limit) exists. The benchmark script (`benchmarks/bench_plan.py`, with a quick form) exists; its measured numbers in [docs/benchmark.md](docs/benchmark.md) are a one-machine snapshot on the examples panel only, not the full NBI files; a new run of the script does not give them exactly, and the tests check only the structure and the arithmetic. The static demo (`site/`: forecast scores, the reliability chart, the pooled matrix and the plans for five budget levels, with its data file, `scripts/make_site_data.py` and a browser check) exists ([ADR 25](docs/adr/0025-static-demo-site.md)). Check: the full `pytest` suite.

Decision support only, not engineering, legal, tax, accounting, financial or assurance advice. Not a bridge inspection, safety assessment or load rating. No guarantee of compliance with any rule or of any result. Condition ratings are inspector judgments from visual inspections. Forecasts are statistical, are expected to be wrong for many single bridges, and rest on the assumptions shown. Do not use for route clearance. Not affiliated with or endorsed by FHWA or USDOT.

## Commands

`bridgeplan fetch --years 2000-2025 --out data/raw` downloads the pinned yearly NBI files into a folder inside the current folder, checks each sha256 and runs the layout gate. Exit codes: 0 every year passed, 1 a fetch error, 3 the gate dropped at least one year (listed in the output).

`bridgeplan build data/raw --sample 0.10 --out data/panel.npz` checks each zip against its pinned sha256, runs the layout gate, builds the panel and writes a compressed npz cache with its metadata (format version, years, input sha256, sample, code version). Exit codes: 0 done, 1 an error with the next step in the message, 3 the gate dropped at least one year (the rest are built). It refuses a symlinked or non-regular output path and never writes over an input.

`bridgeplan evaluate data/raw --sample 0.10 --out eval/` builds the panel from the zips (same checks as `build`), scores the four models on three forward-in-time windows with bootstrap intervals, runs the multi-step check and writes `eval/results.json`. It needs the files for 2000 to 2025. Exit codes: 0 done, 1 an error with the next step in the message, 3 the gate dropped at least one year.

`bridgeplan reproduce --quick` recomputes the regression block from the `examples/` sample and compares it with `src/bridgeplan/measured.json` (exit 0 same, 1 different). It needs a repo checkout and takes about 2 to 5 minutes, depending on the machine and Python version. Those numbers are regression values from a 0.25 percent sample, not results.

`bridgeplan plan --raw data/raw --sample 0.05 --budget-level 1.0 --seed 1 --out plan/` builds the panel from the zips (same checks as `build`), fits the models on that sample, picks a candidate 10-year work plan for the bridges in the last file with the MILP behind the size ladder ([ADR 24](docs/adr/0024-size-ladder.md)), compares it with the three baselines and writes `metrics.csv`, `plan.csv`, `analysis.md`, `analysis.html` and `README.txt` into `plan/`. It needs the files for 2000 to 2025. Exit codes: 0 done, 1 an error with the next step in the message, 3 the gate dropped at least one year. Plan values are expected values under the fitted model for a national sample, not for any owner's network. `calibration.csv` is not written by `plan`. A rerun replaces the four files and keeps an existing README.txt. The files are not written as one step: a failed run can leave some new and some old files, so run `plan` again. The same seed gives the same files, apart from the solver time line, only when the solver status is optimal; a time limit makes the objective, gap, nodes and plan depend on the machine. The output folder must not be a symbolic link; a symbolic link in a parent path is followed. A text cell that starts with an apostrophe is written as it is. See [ADR 23](docs/adr/0023-plan-outputs-and-command.md).

This is planned and not built yet: `bridgeplan reproduce` without `--quick` prints a "not built yet" message and exits with code 2.

Version 0.1 is planned to cover NBI files in the Coding Guide format for 2000 to 2025.

## Demo

`python -m http.server --directory site` serves the demo page at http://127.0.0.1:8000. It shows aggregates only, drawn from `site/data.json`, and loads nothing from other hosts. The numbers come from the `examples/` 0.25 percent sample and are regression values, not results for the whole country. `python scripts/make_site_data.py --check` recomputes `site/data.json` and compares it. The browser check is `node tools/browser-check/check.mjs <url>` after `npm ci` in that folder.

## Development

```
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

CI never downloads NBI files. CI is defined in `.github/workflows/ci.yml`.

Local checks: `ruff check .`, `ruff format --check .`, `mypy --strict src tests scripts benchmarks`, `pytest` with 100 percent line coverage on `src/bridgeplan`, `benchmarks` and `scripts/make_site_data.py` (the other files in `scripts/` are outside the coverage claim), `python scripts/make_examples.py --check`, `python scripts/make_measured.py --check`, `python scripts/make_site_data.py --check`, `python benchmarks/bench_plan.py --quick` and the browser check on `site/`.

## Third-party notices

Data sources and dependencies are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [DATA.md](DATA.md).

## License

All rights reserved. You may view the code and run it to evaluate it. Commercial use needs a paid license from Mehmet Tuzunkan: https://www.linkedin.com/in/mstuzunkan

Outside code contributions are not accepted. Bug reports by issue are welcome.
