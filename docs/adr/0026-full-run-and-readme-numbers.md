# 26. The full run and the README numbers

Status: Accepted

## Context

ADR 18 left two things for the release: the full block of `src/bridgeplan/measured.json`, which needs the NBI download, and a way to keep the README numbers tied to it. `bridgeplan reproduce` without `--quick` printed a "not built yet" message. The plan numbers from the full files were in no file at all.

## Options

- Keep full results in a file outside the package, written by `bridgeplan evaluate`. A reader then has two files to compare by hand, and the plans are in neither. Rejected.
- One `full` block in `measured.json`, next to the `ci` block, written and checked by `bridgeplan reproduce`. One file, one command. Chosen.
- Type the README numbers by hand and test a few of them. Numbers drift when the block is rebuilt. Rejected.
- Generate the README number blocks from `measured.json` with a script that also has a check mode. Chosen.
- In the check mode, compare the MILP plan value exactly. A run that stops at the time limit depends on the machine (ADR 23), so an exact check fails on another machine for no real reason. Rejected.
- In the check mode, require only that each run's plan value is at most the other run's dual bound. Both are valid for the same model, so a real difference in the model breaks it, and a different stopping point does not. But a broken result with an open bound, or a MILP row that does not match its own objective, passes. Rejected.
- In the check mode, use the bound test above plus checks on the new MILP result that hold on any machine, and compare the whole MILP row only when both runs found the same value. Chosen.
- Cut the plan panel out of the evaluation panel to save one pass over the zips. A smaller hash sample is a subset of a larger one (ADR 11). It is left out here: the full run builds the plan panel from the zips, the same way `bridgeplan plan` does.

## Decision

- `full_run.compute` builds the evaluation panel, one panel per origin and the plan panel from the verified zips, runs `measured.compute` with the full settings (EM until converged, the full kappa grid), fits the plan models once and plans each budget level with `plan_run.analyse`. The settings are constants in `full_run`: `FULL_SAMPLE`, `PLAN_SAMPLE` and `PLAN_LEVELS`. `tests/test_full_run.py` pins them.
- The block holds the sections of the `ci` block plus `inputs` (samples, years, the sha256 of each zip, the total zip bytes), `plan` (per budget level: the yearly budget, the solver status, step, objective, dual bound, gap and option counts, and per method the value with its plan interval, spend, treated bridges and poor deck area shares) and `run` (seconds per stage, peak memory, machine and versions). An open bound or gap is stored as null. The block holds aggregates only.
- `bridgeplan reproduce --raw DIR` needs every year from 2000 to 2025, checks each zip against its pin, runs the layout gate and stops when a year is dropped. Without `--write` it recomputes the block and compares it with the stored one: schema, settings, panel counts and baseline values within 1e-9, chain values within 1e-6, inputs exactly, plan values of the three baselines and do nothing within a relative 1e-6. For the MILP it compares the option counts, requires that each run's objective is at most the other run's dual bound, and reports a new open bound when the stored bound is not open. It also checks the new result on its own: the status is optimal with step milp_optimal or empty, or time_limit with step incumbent or fix_and_solve; the MILP value in the methods equals the objective within a relative 1e-6; the objective is at least the greedy ratio value; the MILP spend is at most the yearly budget times the plan years; the objective is at most its own bound; and the gap is the one `ladder.relative_gap` gives for that objective and bound (null when that is infinite). When the two objectives agree within a relative 1e-6, the MILP rows are compared like the baselines; otherwise the MILP row is not compared. The `run` record is not compared. With `--write` it stores the block and keeps the rest of the file. `--quick` together with `--raw` or `--write`, and `--examples` without `--quick`, are usage errors (exit 2). Exit codes: 0 same or written, 1 different or an error.
- The file is replaced through a temporary file next to it. A symbolic link as the target or as the temporary file is refused.
- `scripts/reproduce_readme.py write` fills the blocks between `<!-- numbers:NAME -->` and `<!-- /numbers:NAME -->` in the README from the `full` block and from `examples/manifest.json`. `--check` fails when a block differs, when a block name has no generator or a generator has no block, when a number outside the blocks is not one of the pins the script reads from the code, `pyproject.toml` and the CI workflow (plus the local demo address), and when a relative link points to no file. The CI `measured` job runs it. `tests/test_reproduce_readme.py` changes every number in the committed README in turn and requires a failure each time.
- This record holds no measured number. The settings, the wall time, the peak memory and the disk use of the run are in the README, in the block the script writes.
- The version is 0.1.0 in `pyproject.toml` and in `bridgeplan.__version__`; `tests/test_release_docs.py` checks that they agree and that the first CHANGELOG heading is that version.

## Consequences

- A change to the models, the evaluation or the plan code can change the `full` block. It is rebuilt with `bridgeplan reproduce --raw DIR --write`, which needs the download, and then `python scripts/reproduce_readme.py write`. CI cannot notice that the block is stale, because CI never downloads NBI files. The `ci` block and its check remain the guard that runs on every change.
- The README can only show numbers that are in `measured.json` or pinned to the code.

## Limits

- The full run was made once, on one machine that ran other jobs. Its times are a record, not a benchmark.
- The comparison form of the full run is covered by tests on small inputs (`tests/test_full_run.py`, `tests/test_cli_reproduce.py`). It was not run on the full files, so whether EM until converged repeats within 1e-6 on another machine or numpy version is not measured.
- Peak memory comes from `resource.getrusage`, so the full run needs macOS or Linux.
- Only the budget levels in `PLAN_LEVELS` are planned on the full files. The benchmark script was not run on the full files; docs/benchmark.md covers the examples panel only.
- A README sentence without a number is not checked by the script. A number outside the blocks is only checked to be one of the pins, not to be the right pin for its sentence. Any run of digits counts as a number, also next to a letter; only the digits in inline link targets and in the names sha256, arm64, x86 and x86_64 are skipped.
- Two runs that find the same objective with different MILP rows are reported as different. Two runs with different objectives can have any MILP shares, as long as the checks above pass.
- The first full run stopped in the plan step because the files hold bridges in a territory with no FHWA unit cost. `plan_run.portfolio` now leaves those bridges out when it is given the unit costs, and the number of bridges in the plan table is after that step.
