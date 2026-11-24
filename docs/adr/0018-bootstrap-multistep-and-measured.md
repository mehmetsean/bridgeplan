# 18. Bootstrap intervals, the multi-step check and measured.json

Status: Proposed

## Context

ADR 17 gave one-step scores as point values. This record adds the intervals, the multi-step check of the PoF, the work-flag sensitivity runs, the regression block in `src/bridgeplan/measured.json` and the commands `bridgeplan evaluate` and `bridgeplan reproduce --quick`.

## Options

- Resample bridges and refit every model in each draw. Right for refit variance, but 1,000 refits of 40 cohort chains per origin are far too slow. Rejected. The fitted models are held fixed, as the spec says.
- Multinomial bootstrap over bridges. Needs a count vector per draw. Poisson(1) weights per bridge are the usual large-sample stand-in, need no fixed total and make each draw one matrix product. Chosen.
- Per-row loss arrays for all draws. Memory grows with rows times draws. Rejected. Rows are summed once per bridge, so a draw costs O(C K) for C clusters and K columns.
- Fixed EM steps through a global switch. Hidden state. Rejected. `EmControl` is passed down from the caller; `tol=None` means no stopping rule.

## Decision

- `bootstrap.bootstrap_means`: Poisson weights per cluster, 1,000 draws, seed 2026, percentile 95 percent (2.5 and 97.5). The draw mean is the weighted sum over the weighted row count. A draw where every weight is 0 is skipped; if all are, an error asks for more clusters. All columns share the draws, so a paired difference uses the same weights as its two metrics. Cost is O(n K + B C K) and weights are made in chunks of at most 4 million cells.
- Intervals cover, per window, all six one-step metrics for each model on the main rows, and the paired differences (model minus baseline) against persistence and against the per-gap empirical baseline. A sensitivity row repeats the paired differences with states as clusters. Intervals do not include refit variance. Bridges are treated as independent, which the state-cluster row tests.
- Multi-step check (`multistep.check_origin`) for origins 2016 and 2019, with the tuned cohort chain of that origin. Start: the last inspection of a bridge in origin - 1 or origin, if the rating is above 4. Outcome: the first later inspection at least 30 months after the start; kept when the rounded years h are 3 to 5; poor means rating 4 or below. The forecast is PoF at h steps from the start (`risk.pof`). Rows: `no_work` (no work flag in any consecutive pair between start and outcome, rule `main`) and `all`. Per row: n, poor count, mean PoF, observed rate, Brier score, calibration in the large (mean PoF minus observed rate), AUC, and the share of poor outcomes in the top 10 percent by PoF and by current rating. AUC is empty with no poor or no good outcomes. Capture is empty with no poor outcomes. Bridges with no inspection 3 to 5 years later are counted in `n_no_outcome` and left out (survivor bias). Intervals for these rows are not made: AUC and capture are not means, and a rank-based bootstrap needs its own design.
- Top-share capture now counts tied scores at the cutoff in proportion (the expected value under a random tie break). Current rating has many ties, and an index-order tie break would depend on the panel order. For scores with no ties the value is unchanged.
- Work-flag sensitivity: `panel.transitions(panel, rule)` gives the flags for `main`, `any_rise` and `items_only`. For the two other rules the whole evaluation is rerun (fit and test, no intervals) so the training rows change with the rule. `panel.pair_work` is the single place for the flag rule, and the multi-step check uses it too.
- `measured.compute` returns one dict with `panel` (row, bridge and transition counts per rule), `baselines` (persistence and empirical: scores, counts, intervals), `chain` (pooled and cohort: kappa, scores, intervals, sensitivity rows, multi-step rows) and `settings`. Values are plain JSON.
- `src/bridgeplan/measured.json` holds `{"schema": 1, "ci": block}`. The CI block is built from examples/ with EM at a fixed 500 steps and kappa grid 0, 50 and 1000 (the full grid of 7 makes the run longer). `scripts/make_measured.py --check` first checks examples/ against its manifest, then recomputes and compares. Chain values and what is computed from them are checked within 1e-6, panel counts and baseline values within 1e-9, integers and text exactly. These are regression values from a 0.25 percent sample, not results. A run takes about two minutes, so CI has its own job (Python 3.13) with `make_measured.py --check` and `bridgeplan reproduce --quick`. The bootstrap draws come from numpy's generator, so a numpy release that changes its Poisson stream would need a reviewed rebuild of the file.
- `bridgeplan evaluate RAW [--sample 0.10] [--out eval/]` verifies and gates the zips like `build`, builds the panel, runs `measured.compute` with EM until converged and the 7-value kappa grid, writes `eval/results.json` (the same layout plus `inputs` with the years and sha256) and prints the headline window and the multi-step rows. Exit codes: 0 done, 1 error (with a next step), 3 the gate dropped a year. A panel with no inspections in 2025 is an error.
- `bridgeplan reproduce --quick` recomputes the CI block from `--examples` (default `examples`) and compares it with `measured.json`: exit 0 same, 1 different or unreadable. `reproduce` without `--quick` still exits 2, because the full README rebuild comes with the release PR.
- Only `cli` and `measured` import `evaluate`.

## Complexity

Bootstrap: O(n K + B C K) per call. Multi-step: O(n) for the start rows, one pass per step of the outcome search (at most the longest run of inspections after a start), O(n_s 5 S^2) for PoF. The EM cost is the one in ADR 14 and 15.

## Left out

- The full run block in `measured.json`. It needs the download. It is written by `bridgeplan evaluate` and is added to the file with the release.
- The per-origin start side. ADR 11 builds the start side from `build_panel(raw, sample, max_file_year=T0)` and joins it to the outcome side. `evaluate` and the multi-step check use the latest-file panel for both sides, so a later correction of an old inspection can reach a training row. The examples sample has one version per inspection and cannot test the join. This is the next evaluation PR.
- Intervals for the multi-step rows and for the by-rating and by-gap breakdowns.
- Reliability tables, expected calibration error and the any-drop calibration. `metrics` has the functions; the report does not use them yet.
- Refit variance, and cluster effects other than bridge and state.

## Limits

- Poisson weights are an approximation that is good for many clusters. With few clusters the interval is wider than a multinomial bootstrap would give.
- The examples numbers come from about 2,300 bridges. Intervals on them are wide, and a model order seen there says nothing about the full data.
- The multi-step outcome is conditional on when the next inspection happened. A bridge that is inspected again sooner after a drop is more likely to be in the check.
