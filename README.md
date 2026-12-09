# bridgeplan

[![ci](https://github.com/mehmetsean/bridgeplan/actions/workflows/ci.yml/badge.svg)](https://github.com/mehmetsean/bridgeplan/actions/workflows/ci.yml)

<!-- numbers:headline -->
In the 2023 to 2025 holdout window of the full run, on a 10 percent hash sample of bridges, the cohort Markov chain has a log loss of 0.4541, against 0.5699 for persistence and 0.4584 for the per-gap empirical matrices (lower is better; transitions with a work flag, 1.5 percent of the test transitions, are left out).
<!-- /numbers:headline -->

bridgeplan forecasts bridge condition ratings from the public FHWA National Bridge Inventory (NBI) and picks a budget-limited 10-year candidate work plan. It compares a MILP plan with worst-first and greedy rules on the same inputs; in the full run the MILP does not come out ahead of the greedy rule (section [Plans](#plans)). Check that the README matches the stored results with `python scripts/reproduce_readme.py --check` (no download, after the install in [Checks](#checks)). It is decision support only: see the [disclaimer](#disclaimer).

![Demo page: expected poor deck area share per plan year for each plan method, as a chart and a table](docs/screenshots/demo-desktop.png)

## Who it is for

- Analysts at county, city and small state-district road departments, and the planning consultants who prepare bridge programs for them.
- Data and decision science readers who want a tested example of panel data cleaning, forward-in-time evaluation and budget optimization on real public data.

## Why

A deterioration model scored on a random split of bridges shows fit on bridges like the training ones, not forecasts of later years; the FHWA document [Condition Rating Forecast of Bridge Components, Machine Learning Models](https://infobridge.fhwa.dot.gov/Content/Documents/Models/Condition_Rating_Forecast_of_Bridge_Components_Machine_Learning_Models.pdf) splits this way (quotes in [docs/spec.md](docs/spec.md)). Worst-first, taken here as an assumed practice rule, funds the lowest-rated bridges first and ignores how fast a bridge declines, how much deck area is at stake and what the work costs. bridgeplan puts both parts in one checked pipeline: forecasts measured on forward holdout years, and a budget-limited plan compared with baselines on the same costs and benefits. See [docs/spec.md](docs/spec.md), section Problem.

## Quickstart

From a clean clone, with no download. It needs Python 3.11 or later.

```
python -m venv .venv
.venv/bin/python -m pip install -c constraints.txt -e ".[dev]"
.venv/bin/python benchmarks/bench_plan.py --quick
.venv/bin/python -m http.server --directory site --bind 127.0.0.1 8000
```

`constraints.txt` pins numpy and highspy to the versions CI installs. The third command plans a small sample from `examples/` with the MILP and the three baselines and prints two blocks of results: one for that sample, then one for the small-owner case, which in this quick form holds the same bridges at a lower budget level. The last command serves the demo page at http://127.0.0.1:8000 until you stop it with Ctrl-C.

<!-- numbers:examples -->
`examples/` holds a 0.25 percent hash sample: 22,417 routine inspections of 2,272 bridges. Numbers made from it are regression values for the tests, not results.
<!-- /numbers:examples -->

## Results on the full NBI files

These numbers need the full download (`bridgeplan fetch`, then `bridgeplan reproduce --raw data/raw --write`). They come from one run, stored in the `full` block of `src/bridgeplan/measured.json`:

<!-- numbers:run -->
- Settings: evaluation on a 10 percent hash sample, plans on a 5 percent hash sample at budget levels 0.5, 1, 2, files for 2000 to 2025.
- Wall time: 44 minutes (68 seconds for the hash check and the layout gate, 1,055 for the panel builds, 55 for the evaluation and 1,454 for the plans).
- Peak memory: 0.97 GB.
- Disk: the 26 zips take 1.36 GB. The run reads them as streams and writes only measured.json.
- Machine: Darwin arm64, 10 cores, Python 3.13.13, numpy 2.5.5, highspy 1.16.0.
<!-- /numbers:run -->

The machine ran other jobs during the run, so the times are a record of that run, not a benchmark.

Check that the tables below match `measured.json` (no download): `python scripts/reproduce_readme.py --check`

Check `measured.json` itself against the NBI files (needs the download and the time above): `bridgeplan fetch --years 2000-2025 --out data/raw`, then `bridgeplan reproduce --raw data/raw`

### Forecasts

<!-- numbers:forecasts -->
Window 2023 to 2025, fitted on files up to 2022, on a 10 percent hash sample of bridges (877,488 inspections of 89,379 bridges). The window has 37,267 test transitions. 576 of them (1.5 percent) carry a work flag and are left out of the main rows.

| Model | Transitions | Log loss | RPS | Brier | Accuracy | Within one |
|---|---|---|---|---|---|---|
| Persistence | 36,691 | 0.5699 | 0.01413 | 0.2234 | 0.8775 | 0.9887 |
| Per-gap empirical | 36,691 | 0.4584 | 0.01374 | 0.2180 | 0.8772 | 0.9888 |
| Pooled chain | 36,691 | 0.4611 | 0.01382 | 0.2192 | 0.8772 | 0.9888 |
| Cohort chain | 36,691 | 0.4541 | 0.01372 | 0.2178 | 0.8772 | 0.9889 |

Cohort chain minus each baseline on the same transitions, with a 95 percent bootstrap interval over bridges (1,000 draws). Below zero is better for log loss and RPS, above zero is better for accuracy.

| Cohort chain minus | Log loss | RPS | Accuracy |
|---|---|---|---|
| Persistence | -0.1158 (-0.1259 to -0.1051) | -0.00041 (-0.00048 to -0.00035) | -0.0003 (-0.0005 to 0.0000) |
| Per-gap empirical | -0.0043 (-0.0058 to -0.0028) | -0.00002 (-0.00005 to 0.00002) | -0.0000 (-0.0003 to 0.0002) |

Log loss in every window:

| Window | Persistence | Per-gap empirical | Pooled chain | Cohort chain | Work flag share, percent |
|---|---|---|---|---|---|
| 2017 to 2019 | 0.7600 | 0.5558 | 0.5561 | 0.5464 | 2.2 |
| 2020 to 2022 | 0.6167 | 0.4811 | 0.4838 | 0.4757 | 1.9 |
| 2023 to 2025 | 0.5699 | 0.4584 | 0.4611 | 0.4541 | 1.5 |

Log loss in window 2023 to 2025 under each work flag rule:

| Transitions left out | Scored | Persistence | Per-gap empirical | Pooled chain | Cohort chain |
|---|---|---|---|---|---|
| Rise of 2 or more, or Item 27 or 106 changed (main rows) | 36,691 | 0.5699 | 0.4584 | 0.4611 | 0.4541 |
| Any rise, or Item 27 or 106 changed | 35,668 | 0.4559 | 0.3498 | 0.3527 | 0.3481 |
| Item 27 or 106 changed only | 36,952 | 0.6652 | 0.4928 | 0.5218 | 0.5142 |
| No transitions left out | 37,267 | 0.7013 | 0.5795 | 0.5559 | 0.5492 |
<!-- /numbers:forecasts -->

The intervals hold the fitted models fixed and resample bridges, so they do not include refit variance.

### Poor condition three to five years ahead

The plan uses the chance that a bridge is poor in each later year. This check compares that forecast with what happened at the first routine inspection three to five years after each origin, for bridges that were not poor at the start. "Found by forecast" is the share of bridges that became poor that sit in the top tenth by forecast; "found by rating" is the same for a ranking by current rating.

<!-- numbers:multistep -->
| Origin | Row | Bridges | Became poor | Mean forecast | Observed rate | Brier | AUC | Found by forecast | Found by rating |
|---|---|---|---|---|---|---|---|---|---|
| 2016 | No work between | 30,995 | 916 | 0.0401 | 0.0296 | 0.0272 | 0.837 | 0.455 | 0.394 |
| 2016 | All bridges | 31,980 | 941 | 0.0413 | 0.0294 | 0.0273 | 0.834 | 0.428 | 0.380 |
| 2019 | No work between | 30,604 | 816 | 0.0423 | 0.0267 | 0.0251 | 0.837 | 0.426 | 0.381 |
| 2019 | All bridges | 31,534 | 832 | 0.0436 | 0.0264 | 0.0251 | 0.833 | 0.419 | 0.366 |
<!-- /numbers:multistep -->

### Plans

<!-- numbers:plans -->
Plan sample: 5 percent of bridges by hash, 31,117 bridges still in the 2025 file, plan years 2026 to 2035, MILP time limit 300 seconds, relative gap 0.0001. The value of a plan is the expected poor deck area-years it avoids under the fitted model.

| Budget level | Yearly budget, USD | Solver status and step | Gap | Worst-first | Worst-first-menu | Greedy ratio |
|---|---|---|---|---|---|---|
| 0.5 | 190,653,149 | time_limit, fix_and_solve | 0.0173 | 0.6180 | 0.7161 | 1.0000 |
| 1 | 381,306,299 | time_limit, fix_and_solve | 0.0254 | 0.7566 | 0.8241 | 1.0000 |
| 2 | 762,612,598 | time_limit, fix_and_solve | 0.0358 | 0.7932 | 0.7764 | 1.0000 |

The three method columns give each baseline's value as a share of the MILP plan's value. The gap is the solver's relative gap between its plan and its upper bound. Expected share of deck area in poor condition in plan year 10:

| Budget level | No work | Worst-first | Worst-first-menu | Greedy ratio | MILP |
|---|---|---|---|---|---|
| 0.5 | 0.1531 | 0.1369 | 0.1331 | 0.1273 | 0.1273 |
| 1 | 0.1531 | 0.1210 | 0.1195 | 0.1145 | 0.1145 |
| 2 | 0.1531 | 0.1072 | 0.1095 | 0.0977 | 0.0977 |

The solver reports 0 branch nodes at every budget level, and the MILP plan has the same stored figures as the greedy start plan (the greedy ratio rule). The two plans are not compared option by option.
<!-- /numbers:plans -->

In the pinned run the greedy plan has the same value as the MILP plan at every budget level, so the run does not show the MILP ahead of the greedy rule. `pytest tests/test_measured_full.py --no-cov` fails when greedy and MILP differ in `measured.json`. The solver gap in the table shows how far a better plan could still be. The recorded solver time of a level can be above the time limit: the limit is shared by the solver steps, building each model is outside it, and it is not a hard guarantee (see [the size ladder](docs/adr/0024-size-ladder.md)).

Plan values are expected values under the fitted model, and the MILP maximizes that same value, so its lead over the baselines measures the optimization, not real-world outcomes. A status of `time_limit` means the solver stopped at its time limit: the plan is feasible, the gap bounds how far it can be from the optimum, and the plan can differ on another machine.

## How the evaluation avoids leakage

- Splits are by time. For an origin year, models are fitted and tuned only on inspections up to that year and tested on the three years after it. `evaluate.split_origin` raises when a training row has an outcome after the origin. Check: `pytest tests/test_evaluate.py --no-cov`
- Yearly files repeat and correct older inspections. For each origin the panel is rebuilt from the files up to that year, so a later correction cannot reach a model or the start side of a test row. Check: `pytest tests/test_per_origin.py --no-cov`
- The inspection gap given to a model at test time is the planned interval known at the start (the designated inspection frequency), not the realized gap, which is known only after the outcome.
- Transitions with a work flag are left out of the main rows. That rule looks at the outcome, so the README shows the share removed and the scores under two other rules and with nothing removed.
- Rewriting every value in the files after an origin changes no training output. Check: `pytest tests/test_evaluate.py -k rewriting --no-cov`

## Pipeline

```mermaid
flowchart LR
    zips[NBI yearly zips] --> fetch[fetch: hash check and layout gate]
    fetch --> panel[panel: one row per bridge and inspection]
    panel --> evaluate[evaluate: forward holdout windows]
    panel --> chains[cohort Markov chains]
    chains --> options[risk, costs and options]
    options --> plan[plan: MILP and three baselines]
    evaluate --> measured[measured.json]
    plan --> measured
    measured --> readme[README tables]
```

## Demo

`python -m http.server --directory site --bind 127.0.0.1 8000` serves the page at http://127.0.0.1:8000. It shows forecast scores, a reliability chart, the pooled transition matrix and the plans for five budget levels of the examples sample. It shows aggregates only, drawn from `site/data.json`, loads nothing from other hosts and runs no solver. Its numbers come from the `examples/` sample and are regression values, not results for the whole country. The page is not hosted anywhere yet.

In the committed demo data the MILP plan has the same values as the greedy ratio plan at every budget level, so the demo does not show the MILP ahead of the greedy rule. The demo solver is set to a wider target gap than the full run; the page shows the gap of each level. Check: `pytest tests/test_site.py --no-cov`

![Demo page on a phone: the intro and the start of the forecast table](docs/screenshots/demo-phone.png)

Check the data file: `python scripts/make_site_data.py --check` (it compares the highspy version too, so install with `-c constraints.txt` as in the Quickstart). Check the page in a browser: `npm ci --ignore-scripts` and `npx playwright install chromium` in `tools/browser-check`, then `node check.mjs http://127.0.0.1:8000/` while the server runs. It prints `RESULT: PASS` when it finds no console error, no request to another host, no cookie, no sideways overflow and no accessibility violation at a desktop and a phone size.

## Commands

- `bridgeplan fetch --years 2000-2025 --out data/raw` downloads the pinned yearly NBI files, checks each sha256 and runs the layout gate.
- `bridgeplan build data/raw --out data/panel.npz` builds the panel and writes a compressed cache.
- `bridgeplan evaluate data/raw --out eval/` scores the four models on three forward windows with bootstrap intervals, runs the multi-step check and writes `eval/results.json`.
- `bridgeplan plan --raw data/raw --out plan/` fits the models, picks a candidate work plan with the MILP behind the [size ladder](docs/adr/0024-size-ladder.md), compares it with the three baselines and writes `metrics.csv`, `plan.csv`, `analysis.md`, `analysis.html` and `README.txt`. Details are in the [plan outputs record](docs/adr/0023-plan-outputs-and-command.md).
- `bridgeplan reproduce --quick` recomputes the regression block from `examples/` and compares it with `measured.json`. It needs a repo checkout and takes a few minutes.
- `bridgeplan reproduce --raw data/raw` reruns the full run and compares it with the `full` block; with `--write` it stores the block instead. The [full run record](docs/adr/0026-full-run-and-readme-numbers.md) lists what is compared and how the MILP rows are checked.

Each command checks the zips against their pinned sha256 before it reads them. `bridgeplan <command> --help` lists the options and exit codes.

## Design docs

- [docs/spec.md](docs/spec.md): the problem, the data, the models, the evaluation design, the plan model and the limits.
- [docs/adr/README.md](docs/adr/README.md): the decision records, one per design choice, with the options that were turned down.
- [The full run and the README numbers](docs/adr/0026-full-run-and-readme-numbers.md), [forward-in-time splits](docs/adr/0006-forward-in-time-splits.md), [the yearly chain fitted by EM](docs/adr/0005-yearly-markov-chain-fitted-by-em.md) and [the MILP over option columns](docs/adr/0007-milp-over-option-columns.md).
- [docs/benchmark.md](docs/benchmark.md): the plan benchmark on the examples panel. [docs/nbi_fields.md](docs/nbi_fields.md): the fields read, with units and page numbers.

## Limits

- The Results tables need the full download and the run time and disk space shown above. The run was made once, on one machine. The comparison form of the full run (`bridgeplan reproduce --raw data/raw` without `--write`) is tested on small inputs only and was not run on the full files or on a second machine.
- Not measured: a plan sample above the one in the Plans table, the other two budget levels on the full files, and `benchmarks/bench_plan.py` on the full files (docs/benchmark.md covers the examples panel only). The full run was made on one Python version.
- The plans in the Results section that end with `time_limit` depend on the machine. The same seed gives the same plan files, apart from the solver time line, only when the solver status is optimal.
- Bridges in a state or territory with no FHWA unit cost (every territory except Puerto Rico) are left out of the plan. The forecasts and scores keep them.
- Plan values are expected values under the fitted model for a national sample of bridges, not for any owner's network. Unit costs are state averages and the tail length is an assumption.
- The chance of poor condition is checked three to five years ahead, and the plan uses it for the whole plan period and the tail years after it.
- CSV output: text cells that start with a formula character, also after leading spaces, get a leading apostrophe. A cell that starts with a zero-width character or a byte order mark before the `=` is not escaped.
- An output file that is a hard link is overwritten in place, so the other name of that file changes too. Symbolic links are refused, and the output folder must not be a symbolic link.
- The plan files are not written as one step: a failed run can leave some new and some old files, so run `plan` again. A rerun replaces the four files and keeps an existing README.txt.
- In `benchmarks/bench_plan.py`, `--quick` ignores `--samples` and always uses its own small sample.
- Not built in this version: a `--state` option for `plan`, gradient boosting, and files in the newer SNBI format. Also not built, planned (report module): `calibration.csv`; reliability tables and expected calibration error in the evaluation output; any-drop calibration; the list of small cohorts; EM start differences, iterations, convergence and zero-probability counts; action effect counts; panel drop counts in command output; dropped years in the analysis files. The demo data holds reliability bins for the poor-condition forecast three to five years ahead only.
- The data limits (visual ratings, work detection from two items, survivor bias in the multi-step check) are in [docs/spec.md](docs/spec.md), section Limits.

## Checks

CI is defined in `.github/workflows/ci.yml`. It never downloads NBI files. Runs of this workflow on GitHub's hosted machines are planned to start when the repository is public.

The checks below are the ones CI runs. For this version they were run on a local machine: the tests on Python 3.11 to 3.14 and the other checks on Python 3.13. To run them yourself, first create and activate a virtual environment (`python -m venv .venv`, then `. .venv/bin/activate`) and install with `python -m pip install -c constraints.txt -e ".[dev]"`.

- `ruff check .` and `ruff format --check .`
- `mypy --strict src tests scripts benchmarks`
- `pytest --cov=bridgeplan --cov=benchmarks --cov=scripts --cov-report=term-missing --cov-fail-under=100`: the gate covers `src/bridgeplan`, `benchmarks`, `scripts/make_site_data.py` and `scripts/reproduce_readme.py` (the other files in `scripts/` are outside the coverage claim)
- `python scripts/make_examples.py --check`
- `python scripts/make_measured.py --check`
- `bridgeplan reproduce --quick`
- `python benchmarks/bench_plan.py --quick`
- `python scripts/reproduce_readme.py --check`
- `python scripts/make_site_data.py --check` (with the highspy version from `constraints.txt`)
- `node check.mjs http://127.0.0.1:8000/`, the browser check on `site/`, run from the `tools/browser-check` folder while the demo server is running (setup in [Demo](#demo))

`scripts/reproduce_readme.py --check` rebuilds the number blocks of this README from files in this repo, mainly `src/bridgeplan/measured.json`, and fails when one differs. A number outside those blocks is only checked to be one of a short list of values taken from the code, pyproject.toml, the CI settings and a few fixed entries in the script. The full run numbers come from one run of `bridgeplan reproduce --raw data/raw --write` on the downloaded files. The same command without `--write`, which compares a new run with the stored numbers, was not run on the full files.

## Data and third-party notices

Data sources, the statements FHWA publishes with them and what bridgeplan changes are in [DATA.md](DATA.md). Dependencies and their licenses are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). How to report a security problem is in [SECURITY.md](SECURITY.md). Changes per version are in [CHANGELOG.md](CHANGELOG.md).

## Disclaimer

Decision support only, not engineering, legal, tax, accounting, financial or assurance advice. Not a bridge inspection, safety assessment or load rating. No guarantee of compliance with any rule or of any result. Condition ratings are inspector judgments from visual inspections. Forecasts are statistical, are expected to be wrong for many single bridges, and rest on the assumptions shown. Do not use for route clearance. Not affiliated with or endorsed by FHWA or USDOT.

## License

All rights reserved. You may view the code and run it to evaluate it. Commercial use needs a paid license from Mehmet Tuzunkan: https://www.linkedin.com/in/mstuzunkan

Outside code contributions are not accepted. Bug reports by issue are fine.
