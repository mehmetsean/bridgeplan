# bridgeplan

Planned: bridge deterioration forecasts and budget-limited work plans from public FHWA National Bridge Inventory data, to be measured on forward holdout years.

Status: early. The plan for version 0.1 is in [docs/spec.md](docs/spec.md). The NBI reader (field table, record parser and layout gate), `bridgeplan fetch` and `bridgeplan build` exist. The fields, units and measured file sizes are in [docs/nbi_fields.md](docs/nbi_fields.md). The Markov models, the evaluation, the deck area and FHWA state unit costs, `assumptions.json` and the plan options (cost and benefit per bridge, action and year, with pruning and budgets) exist. The MILP and LP bound solvers and the three baselines (worst-first, worst-first-menu, greedy ratio) exist. The plan metrics (expected values for do nothing and each method) and the plan intervals (a bootstrap over bridges for a fixed plan, conditional on the fitted model) exist. The output files (metrics.csv, plan.csv, analysis.md, analysis.html and README.txt) and the `plan` command exist. The rest of the size ladder does not. Check: `pytest tests/test_outputs.py tests/test_plan_run.py tests/test_cli_plan.py tests/test_options.py tests/test_plan_inputs.py tests/test_plan.py tests/test_plan_edges.py tests/test_baselines.py tests/test_plan_properties.py tests/test_metrics_plan.py tests/test_plan_intervals.py`.

Decision support only, not engineering, legal, tax, accounting or financial advice. Not a bridge inspection, safety assessment or load rating. No guarantee of compliance with any rule or of any result. Not affiliated with or endorsed by FHWA or USDOT.

## Commands

`bridgeplan fetch --years 2000-2025 --out data/raw` downloads the pinned yearly NBI files into a folder inside the current folder, checks each sha256 and runs the layout gate. Exit codes: 0 every year passed, 1 a fetch error, 3 the gate dropped at least one year (listed in the output).

`bridgeplan build data/raw --sample 0.10 --out data/panel.npz` checks each zip against its pinned sha256, runs the layout gate, builds the panel and writes a compressed npz cache with its metadata (format version, years, input sha256, sample, code version). Exit codes: 0 done, 1 an error with the next step in the message, 3 the gate dropped at least one year (the rest are built). It refuses a symlinked or non-regular output path and never writes over an input.

`bridgeplan evaluate data/raw --sample 0.10 --out eval/` builds the panel from the zips (same checks as `build`), scores the four models on three forward-in-time windows with bootstrap intervals, runs the multi-step check and writes `eval/results.json`. It needs the files for 2000 to 2025. Exit codes: 0 done, 1 an error with the next step in the message, 3 the gate dropped at least one year.

`bridgeplan reproduce --quick` recomputes the regression block from the `examples/` sample and compares it with `src/bridgeplan/measured.json` (exit 0 same, 1 different). It needs a repo checkout and takes about 2 to 5 minutes, depending on the machine and Python version. Those numbers are regression values from a 0.25 percent sample, not results.

`bridgeplan plan --raw data/raw --sample 0.05 --budget-level 1.0 --seed 1 --out plan/` builds the panel from the zips (same checks as `build`), fits the models on that sample, picks a candidate 10-year work plan for the bridges in the last file with the MILP, compares it with the three baselines and writes `metrics.csv`, `plan.csv`, `analysis.md`, `analysis.html` and `README.txt` into `plan/`. It needs the files for 2000 to 2025. Exit codes: 0 done, 1 an error with the next step in the message, 3 the gate dropped at least one year. Plan values are expected values under the fitted model for a national sample, not for any owner's network. `calibration.csv` is not written by `plan`. See [ADR 23](docs/adr/0023-plan-outputs-and-command.md).

This is planned and not built yet: `bridgeplan reproduce` without `--quick` prints a "not built yet" message and exits with code 2.

Version 0.1 is planned to cover NBI files in the Coding Guide format for 2000 to 2025.

## Development

```
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

CI never downloads NBI files.

## Third-party notices

Data sources and dependencies are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [DATA.md](DATA.md).

## License

All rights reserved. You may view the code and run it to evaluate it. Commercial use needs a paid license from Mehmet Tuzunkan: https://www.linkedin.com/in/mstuzunkan

Outside code contributions are not accepted. Bug reports by issue are welcome.
