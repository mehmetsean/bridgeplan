# 21. Plan solvers and baselines

Status: Accepted

## Context

ADR 7 chose a MILP over option columns and three baselines. ADR 20 built the options, pruning step 1 and the budgets. This record covers the solver module, the LP bound and the baselines. The rest of the size ladder and the `plan` command are not part of it. ADR 22 covers the plan metrics and intervals.

## Options

- `scipy.optimize.milp`. It adds scipy to the plan path (spec, Design). Rejected.
- Build the model with the highspy expression API (`addVariable`, `addConstr`). It adds one Python call per column and per row, which the column-wise matrix avoids. Rejected.
- Pass a column-wise sparse matrix with `Highs.passModel`, built from the option arrays. Chosen.

## Decision

- Module `plan` is the only one that imports highspy. `baselines` imports no solver.
- Model: one column per option row, one row per bridge that has options (sum of x at most 1) and one row per plan year (sum of cost times x at most that year's budget), maximize the sum of benefit times x. The MILP has integer columns with bounds 0 and 1. The LP has only x at least 0, because the bridge rows already give x at most 1.
- Settings come from `assumptions.json` through `SolveSettings.from_assumptions`: one thread, the seed, the time limit and the relative gap. `SolveSettings` rejects a time limit that is not above 0 and finite, a gap that is below 0 or not finite, and a seed that is not a Python int (a bool, a float or a numpy integer) or is outside 0 to 2147483647.
- `solve_milp` returns status, found, the plan, the dual bound, the gap, the node count and the seconds. Status is "optimal" only when HiGHS says optimal. Every other HiGHS model status has its own name ("time_limit", "infeasible", "unbounded", "unbounded_or_infeasible", "iteration_limit", "interrupted", "solution_limit", "memory_limit", "objective_bound", "objective_target", "model_empty", "error"), and a status without a name is "stopped". A test lists every member of the HiGHS enum. A run that hits the limit before it holds a plan has found False, an empty plan with objective 0, an infinite gap and whatever bound HiGHS reports. The objective is recomputed from the benefit of the chosen rows (`options.make_plan`), the same function the baselines use. A column counts as chosen above 0.5.
- `solve_lp` uses the simplex method and returns the bound, the solution, a flag for a valid basis and F, the number of bridges with a column strictly between 0 and 1 (tolerance 1e-6). F is at most T, the number of budget rows, for a basic solution (spec, Design, LP note), so the test asserts the valid basis flag next to the count.
- `likely_rating` gives the most likely rating per bridge and plan year under do nothing, from the same chain steps as `risk.pof`. A tie goes to the lower rating.
- `worst_first` follows the rule in the spec: each year, untreated bridges sorted by likely rating, then larger deck area first, then bridge number; 4 or less is replaced, 5 or 6 rehabilitated, 7 or more left alone; a bridge is funded when its cost fits the money left that year, and the walk goes on to the next bridge when it does not. Money does not carry over. It needs every bridge, action and year in the option set (the unpruned output of `build_options`) and raises an error otherwise, because its picks are scored even when pruning would drop them.
- `worst_first_menu` uses the same order and eligibility, but takes the option with the highest benefit over cost for that bridge and year in the menu it is given, ignoring options with benefit 0 or less.
- `greedy_ratio` sorts the menu by benefit over cost, highest first, ties by row, a zero cost counts as an infinite ratio, and takes a row when its bridge is untreated and its year has room. Options with benefit 0 or less are skipped.
- Inputs are checked by `options.check_menu`: finite non-negative budgets, equal array lengths, years from 1 to the number of budgets, finite benefits and non-negative finite costs. Budgets, costs and benefits above 1e15 in size are refused, and so are actions other than 0 or 1.
- A cost fits the money left when it exceeds it by at most 1e-9 of the larger of the two (`options.fits`). The baselines use it, and `options.plan_feasible` applies the same rule to a plan.

## Complexity

Model build is O(N) for N option rows. The LP and MILP costs depend on HiGHS and are not claimed here. Worst-first sorts n bridges per year, O(T n log n) with T years, plus one pass per year. Greedy ratio sorts N rows, O(N log N). The menu choice is one sort of N rows. No benchmark against a simple baseline is part of this record; benchmarks/bench_plan.py and docs/benchmark.md (ADR 24) hold one for the examples panel.

## Limits

- HiGHS accepts a row within its feasibility tolerance, so a plan can exceed a budget by a tiny amount. The baselines and `plan_feasible` allow a relative 1e-9.
- A large instance can reach the time limit before it holds a plan. The size ladder ([ADR 24](0024-size-ladder.md)) addresses this.
- A MILP stopped by the time limit reports the gap HiGHS gives. It is not called optimal.
- F at most T is a property of basic solutions. A solution that is not basic, such as an interior point result, can have more fractional bridges.
- The baselines and the MILP are scored with expected values under the fitted model, as the spec says, so a lead over them measures the optimization, not outcomes.

## Check

`pytest tests/test_plan.py tests/test_baselines.py tests/test_plan_properties.py tests/test_plan_checks.py`
