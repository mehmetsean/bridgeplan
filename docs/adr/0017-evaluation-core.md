# 17. Evaluation core: rolling origins, time guard and one-step scoring

Status: Accepted

## Context

ADR 6 chose forward-in-time splits. This record covers the first part of the evaluation: the metrics, the split, the guard and the one-step scores. Bootstraps, the multi-step check and measured.json come in the next PR.

## Options

- Split by bridge at random. Rejected in ADR 6.
- Split by the start inspection year. A transition whose outcome falls after the origin could then train a model. Rejected.
- Split by the outcome year (`end_year`). Every row used for fitting has an outcome that was known at the origin. Chosen.
- Give models the realized gap at test time. The gap is only known after the outcome, and bridges that worsen can get shorter intervals, so it leaks. Chosen instead: the Item 91 gap, with a sensitivity row that uses the realized gap.

## Decision

- Origins are 2016, 2019 and 2022. For origin T0: train is `end_year <= T0`; the inner fit is `end_year <= T0 - 2`; tuning is `T0 - 1` to `T0`; test is `T0 + 1` to `T0 + 3`. kappa is tuned on inner fit and tuning, then the cohort chain is refit on train.
- `time_guard` raises `TimeGuardError` if any part has an outcome outside its window. `split_origin` calls it, so no caller can skip it. A test rewrites ratings and work flags after T0 and checks that training rows, fitted kappa and all test forecasts are the same.
- Item 91 gap: `gap_years` on the start inspection's frequency. Rows with a frequency of 0, under 6 or over 53 months have no gap. They are not scored and are counted (`n_item91_dropped`).
- Main scores use rows with an Item 91 gap and no work flag. Two sensitivity rows use the same rows: all rows including work-flagged ones (`with_work`), and the realized gap instead of Item 91 (`realized_gap`). The work share and the count of rows where the two gaps differ are returned.
- Rows that start at rating 0 and leave it are scored. Fitting drops them (ADR 14). Their probability is floored at 1e-6, so they cost a lot of log loss. Dropping them from scoring would hide that the chain says they cannot happen.
- Metrics are plain numpy functions: log loss, ranked probability score (squared cumulative differences divided by k - 1, so it is half the Brier score with 2 classes), multi-class Brier, MAE of the expected rating, accuracy, within-one accuracy, binary Brier, equal-count reliability bins, expected calibration error, AUC with ties counted half and top-share capture. Probabilities for log loss are clipped at 1e-15 so a zero stays finite.
- Breakdowns are by current rating and by Item 91 gap, on the main rows.
- `evaluate` imports the models and `metrics`. Nothing imports `evaluate`; a test checks it.

## Complexity

Splitting is O(m) for m transitions. Scoring is O(n k) per model for n test rows and k = 10 ratings. AUC sorts, so O(n log n). Fitting dominates and is the cost of ADR 14 and ADR 15.

## Limits

- The start side of a test transition comes from the transitions given. The per-origin panel dedup that keeps it at the version from files up to T0 belongs to the panel build; this module cannot check it.
- The window length of 3 years and the three origins are fixed. A window with no scorable rows is an error, not a silent skip.
- Intervals are not here yet, so differences between models are point values.
