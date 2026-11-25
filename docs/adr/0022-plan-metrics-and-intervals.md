# 22. Plan metrics and plan intervals

Status: Proposed

## Context

ADR 21 built the solver and the baselines. Each method returns a plan, a set of option rows. This record covers the numbers reported for a plan and the interval around them. The `plan` command and the output files are not part of it.

## Options

- Report only the plan objective. It hides spend and the poor share in the last year. Rejected.
- Rebuild the poor curves of a plan from the fitted model, one pass per action and year. Chosen.
- Store a curve per option row in the option table. It adds one curve per option row to the table. Rejected.
- Intervals: refit the chains on resampled bridges. It is planned for v0.2 (spec, Version plan). Rejected for v0.1.
- Intervals: a Poisson-weighted bootstrap over bridges of the per-bridge benefit sums, reusing `bootstrap.bootstrap_means`. Chosen.

## Decision

- Module `metrics_plan`. `compare_plans` returns one `PlanMetrics` for do nothing, then one per method given. Each method comes with its own option rows (`MethodPlan`), because the baselines and the MILP may use different menus.
- Avoided is the plan objective, the sum of the benefit of the chosen rows. Avoided per dollar is that sum over the total spend, and 0 when the spend is 0. Spend is per plan year. Treated counts bridges with a chosen row.
- The poor share per year is the deck-area-weighted mean of the poor probability. A treated bridge follows `options.poor_after` from its action year on and the do nothing curve before it. Year 10 is plan year 10. The mean is over every year of the horizon, plan years and tail years.
- Module `plan_intervals`. The per-bridge benefit sum of a fixed plan is 0 for an untreated bridge. The bootstrap gives each bridge a Poisson(1) weight, the defaults of `bootstrap_means` (ADR 18). The weighted mean is scaled by the number of bridges to a total, and by one over the spend for avoided per dollar. A draw with all weights 0 is skipped (`tests/test_bootstrap.py::test_empty_draws_are_skipped`).
- `options.check_plan` refuses a plan when the chosen list is not a 1-D array of whole numbers, a chosen row is out of range, the option rows fail `check_menu` (year outside 1 to 10, action not 0 or 1, negative or non-finite cost) or a chosen row names a bridge beyond the table or shares a bridge with another. The avoided total is recomputed from the benefit of the chosen rows and must match the plan objective, in both modules. A negative tail, or a table whose total deck area is not above 0 and finite, is refused.
- The plan and the fitted model stay fixed. The interval shows spread across the sampled bridges, not model error, and not the choice of plan.

## Complexity

`treated_curves` makes one `poor_after` call per action and year in the plan, at most 2 actions times 10 years, each O(n H) after the chain steps. The bootstrap is O(B n) (ADR 18).

## Limits

- With one bridge, or one treated bridge among equal ones, the interval is a point.

## Check

`pytest tests/test_metrics_plan.py tests/test_plan_intervals.py`
