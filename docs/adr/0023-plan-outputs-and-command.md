# 23. Plan outputs and the plan command

Status: Accepted

## Context

ADR 20 to 22 built the plan inputs, the solvers, the baselines, the metrics and the intervals. This record covers the files a user gets and the command that runs the whole chain. The rest of the size ladder is not part of it.

## Options

- Input of `plan`: the npz cache from `build`. The cache records the sample it was built with, so `--sample` would have no effect on it. It also skips the hash and layout checks of the run. Rejected.
- Input of `plan`: the zips, with the same checks as `build` and `evaluate`, so the sample, the hashes and the layout gate are visible in one run. Chosen.
- Kappa: tune it on a validation year as `evaluate` does. It adds a second fit per kappa to every plan run. Rejected for now. A fixed kappa of 50, listed in the analysis, is used.
- Output text: one writer per format with its own wording. The three texts could drift apart. Rejected.
- Output text: one list of sections that the markdown and the html writers both render. Chosen.
- CSV escaping: escape every cell that starts with a formula character, numbers too. A negative number would become text. Rejected.
- CSV escaping: escape text cells only, and write numbers as numbers. Chosen.
- Writing files: write each file through a temporary name and rename. It adds a rename step and the cleanup of leftover temporary files for five small files. Rejected.
- Writing files: check the folder and all five targets first, then write. Chosen.

## Decision

- Module `plan_run`. `portfolio` takes the bridges that are in the last file year, at their latest inspection. Plan year 1 is the year after the last file year. `fit_models` fits the cohort chains and the action effects on every routine transition of the sample, so the model sees no holdout. `analyse` builds the options, prunes them, sets the budget from the poor bridges and the budget level, solves the MILP and the LP bound, runs the three baselines, and returns an `AnalysisResult` with metrics and intervals for do nothing and each method.
- The assumptions come from `assumptions.json`. `--sample` replaces `plan_sample` and `--seed` replaces `seed`. The seed drives the chain fit, the solver and the bootstrap. The settings and the budget level are checked before the zips are read.
- Module `outputs`. `write_analysis` writes metrics.csv, plan.csv, analysis.md, analysis.html and README.txt. README.txt is written only if it is missing. calibration.csv is not written; it is planned to come from `evaluate`.
- Module `safe_text`. `shown` cuts user text to 80 characters and escapes control, format, separator and unassigned characters. The folder errors of `find_zips`, the output errors of `outputs` and the OS errors in `plan` use it.
- The output folder must be a normal folder. A symbolic link or a non-regular file at any of the five names is refused, and the check runs before the zips are read, so a refused folder is left as it was.
- HTML text and attribute values go through `html.escape`; markdown cells escape backslash, backtick, asterisk, underscore, brackets, angle brackets, pipe, ampersand and tilde.
- Same seed, same files, only when the MILP status is optimal: every number is formatted from a float with `repr` or a fixed format, and apart from the solver time line in analysis.md and analysis.html the bytes are equal. A solver time limit makes the objective, gap, nodes and plan depend on the machine, so those runs can differ.
- Writes are not atomic. A failure part way can leave some new and some old files. The message says so and tells the user to run `plan` again. A rerun replaces metrics.csv, plan.csv, analysis.md and analysis.html and keeps an existing README.txt.
- A symbolic link as the output folder is refused. A symbolic link in a parent path is followed and not refused.
- CSV text cells are checked after leading white space is skipped. A text cell that starts with an apostrophe is written as it is. Python and numpy integers, bools and floats are written as numbers.

## Complexity

One run is the panel build, one cohort fit, `build_options` (O(n H) per action and year, ADR 20), one MILP and one LP (ADR 21), the metrics (ADR 22) and one bootstrap per method (O(B n), ADR 18). The writers are linear in the number of chosen rows.

## Limits

- One budget level per run. The list of levels in `assumptions.json` is for the benchmark.
- Kappa is fixed. The cohort fit is not tuned for the plan.
- The bridges are the sample, so numbers are for that sample and not for a state or an owner. A `--state` option is planned.
- If the solver stops at its time limit, the status, the gap and the dual bound say so in the analysis.

## Check

`pytest tests/test_outputs.py tests/test_plan_run.py tests/test_cli_plan.py`
