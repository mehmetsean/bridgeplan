# Changelog

All notable changes are listed here. The format follows Keep a Changelog.

## 0.1.0 - Unreleased

### Added

- The full run: `bridgeplan reproduce --raw DIR` recomputes the `full` block of src/bridgeplan/measured.json from the 2000 to 2025 files (evaluation on a 10 percent sample, plans on a 5 percent sample at budget levels 0.5, 1 and 2) and compares it with the stored block, with the MILP checks listed in ADR 26; `--write` stores it. The block also records the inputs and the time, peak memory and versions of the run (ADR 26). Check: bridgeplan reproduce --raw data/raw
- `scripts/reproduce_readme.py`: `write` fills the number blocks of the README from measured.json through a temporary file, `--check` fails when a block differs, when a number outside the blocks is not one of the values pinned to the code (any run of digits counts, also next to a letter, except in inline link targets and in the names sha256, arm64, x86 and x86_64), or when a relative link points to no file. A number outside the blocks is not checked further. The CI `measured` job runs it. Check: python scripts/reproduce_readme.py --check
- README for the release, DATA.md with the FHWA statements as published, THIRD_PARTY_NOTICES.md with the build and development tools, SECURITY.md, issue templates and two demo screenshots in docs/screenshots/.
- Version 0.1.0 in pyproject.toml and `bridgeplan.__version__`.
- Static demo in site/ (forecast scores, reliability chart, pooled matrix and plans for five budget levels), `scripts/make_site_data.py` with `--check` for site/data.json, and a browser check in tools/browser-check run by a `browser` CI job (ADR 25). `PlanMetrics` now carries the poor share per plan year, and `multistep.scored` returns the forecasts and outcomes behind `check_origin`. Check: python scripts/make_site_data.py --check
- Package scaffold: pyproject.toml with numpy and highspy, src/bridgeplan with frozen data types and a command line stub that exits with code 2.
- CI workflow (ruff, mypy --strict, pytest with a coverage gate), CodeQL and Dependabot.
- Architecture decision records 1 to 9.
- NBI reader: field table, record parser and a layout gate for the Coding Guide files (src/bridgeplan/nbi.py), with the item positions, units and Coding Guide page numbers in docs/nbi_fields.md.
- `bridgeplan fetch`: pinned URLs and sha256 for the 2000 to 2025 yearly files (src/bridgeplan/sources.json), https and host checks, hash check and a zip guard (src/bridgeplan/fetch.py).
- Text of 23 CFR 490.409 (b), the (c) lead-in and (c)(1) in docs/nbi_fields.md, and an ADR for the fetch exit codes (0, 1, 3).
- scripts/nbi_profile.py prints the per-year size and record tables in docs/nbi_fields.md from the pinned zips.
- Measured zip and unzipped sizes and record lengths per year in docs/nbi_fields.md.
- Cohort chains (40 cohorts from material, culvert and age band) with the pooled chain as a Dirichlet prior of weight kappa, a kappa tuning function, a time-inhomogeneous forecast that moves bridges into the next age band, and `risk.pof` (ADR 15).
- Empirical action effects (`risk.action_effects`): rating after replacement (Item 27 change) and rehabilitation (Item 106 change) from training years, with counts and a fall back to 9 and 7 below 500 cases. Transitions and the bridge table now carry deck area, NHS and state (ADR 16).
- Evaluation core: forecast metrics and calibration (src/bridgeplan/metrics.py), rolling origins 2016, 2019 and 2022 with a time guard, Item 91 gap input, work-flag handling and one-step scores for the four models (src/bridgeplan/evaluate.py, ADR 17).
- Evaluation part 2: Poisson cluster bootstrap with paired differences and a states-as-clusters row, the multi-step PoF check for origins 2016 and 2019, work-flag sensitivity runs, `src/bridgeplan/measured.json` with a CI block from examples/ and `scripts/make_measured.py --check` (ADR 18).
- `bridgeplan evaluate` and `bridgeplan reproduce --quick` now run. Top-share capture counts ties in proportion.
- examples/: the 0.25 percent sample and its manifest.
- Per-origin start side: for each origin the start fields of a transition (rating, culvert, material, Items 27, 91 and 106, deck size) and the work flag come from the panel built with `max_file_year=origin`, joined to the latest panel on bridge and inspection month, in `evaluate`, the multi-step check and `bridgeplan evaluate` (ADR 19). The examples regression values in measured.json are unchanged, because examples/ has one version per inspection. Check: python scripts/make_measured.py --check.
- Plan inputs: deck area, the FHWA 2025 state unit costs (CSV with a sidecar for the source URL, date and page sha256), `assumptions.json` with a typed loader and writer, option costs and benefits per bridge, action and year, pruning step 1 and the budget helper (ADR 20). Check: pytest tests/test_plan_inputs.py tests/test_assumptions.py tests/test_options.py tests/test_options_regression.py.
- Plan solvers: MILP over option columns in highspy with status, dual bound, gap, nodes and time, the LP bound with its count of fractional bridges, worst-first, worst-first-menu and greedy ratio baselines, and checks for rehab ratio, budget level, assumptions version, start_view key order and month span (ADR 21). Check: pytest tests/test_plan.py tests/test_baselines.py tests/test_plan_properties.py tests/test_plan_checks.py.
- `bridgeplan plan` and the output files: the command builds the panel from the zips, fits the models, solves the MILP and the LP bound, runs the baselines and writes metrics.csv, plan.csv, analysis.md, analysis.html and README.txt (ADR 23). Text cells that start with a formula character, also after leading spaces, get a leading apostrophe (a cell that already starts with an apostrophe is written as it is), folders with symbolic links or non-regular files are refused before any work, and messages that echo user text are cut and escaped. `risk.action_effects` takes the fallback ratings from the assumptions. Check: pytest tests/test_outputs.py tests/test_plan_run.py tests/test_cli_plan.py.

### Changed

- constraints.txt pins numpy and highspy, and every CI pip install uses it. Check: pytest tests/test_release_docs.py --no-cov
- The README opens with one generated result line, and the plans block states the solver branch nodes. Check: python scripts/reproduce_readme.py --check
- The analysis files mark calibration.csv as planned, and the docs mark calibration.csv, reliability tables in the evaluation output and the cohort fit reports as planned (report module). Check: pytest tests/test_outputs.py --no-cov
- `bridgeplan reproduce` without `--quick` runs the full run. Before, it printed "not built yet" and exited with code 2. Exit code 2 is now a usage error: `--quick` with `--raw` or `--write`, or `--examples` without `--quick`.
- The plan leaves out bridges in a state or territory with no FHWA unit cost. Before, the first one stopped the plan with an error.
- `scripts/make_measured.py build` keeps the `full` block of an existing measured.json.
