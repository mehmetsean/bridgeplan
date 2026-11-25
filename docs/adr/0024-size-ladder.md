# 24. Size ladder

Status: Accepted

## Context

ADR 21 solves the full pruned menu as one MILP. A large menu can reach the time limit with no plan better than nothing, and the dual bound of such a run is weak. The ladder keeps `solve_milp` as the exact reference and adds a path that always returns a feasible plan at least as good as the greedy plan.

## Options

- Solve the MILP only, as before. Exact, but no plan is guaranteed at the time limit. Kept as `solve_milp`, the reference.
- Start HiGHS from the greedy plan only. The model keeps every column.
- Reduced-cost fixing with the greedy value as the floor, then a MILP from the greedy start, then a fix-and-solve step when the time limit hits. More code, and the last step is a heuristic. Chosen.
- A custom branch and bound or a decomposition by year. Rejected: no measurement says it is needed.

## Decision

- Module `ladder`, function `solve_ladder(options, budgets, settings, options_before)`. It takes the pruned menu (step 1 is `options.prune`, run by the caller) and returns a `LadderResult`, which is a `SolveResult` plus the ladder facts. The plan rows index the menu it was given.
- Step 2. The greedy plan has value g. The LP is a maximization with only lower bounds, so every reduced cost d_j is 0 or below. For any feasible x, the objective is at most the LP bound plus the sum of d_j x_j, so a plan that uses option j is worth at most LP bound minus |d_j|. When that is below g by more than a tolerance (1e-7 times 1 plus the bound), the option cannot be in a plan that beats the greedy plan and is fixed to 0. Rows of the greedy plan are always kept. The reduced costs come from HiGHS `col_dual`. `tests/test_ladder.py` checks that the kept rows hold the optimum: against brute force on tiny menus, against `solve_milp` on random menus of 48 to 90 rows, and on a hand-built menu where a cut that is 30 percent of the way to the LP bound would drop the optimum (the hand-built menu fails with that stronger cut).
- Step 3. The kept rows go to the MILP with the greedy plan as the start (`setSolution`). It gets 70 percent of the time left after the LP. Status optimal there ends the ladder: step `milp_optimal`.
- Step 4. If step 3 is not optimal, every bridge the LP leaves whole (no column strictly between 0 and 1) keeps the LP choice and its cost leaves the budgets, except near ties: a bridge with an unchosen column whose reduced cost is within 1 percent of the LP bound minus the best plan value stays free. The free bridges are solved as a MILP with 90 percent of the time left. The result is step `fix_and_solve` and the status is the status of step 3, which is never optimal here. The heuristic flag is set only when the gap is above 0; a run that stopped at the time limit with the bound equal to the objective keeps the status `time_limit` and is not called a heuristic. The dual bound is never printed as negative zero.
- The final plan is the best of the greedy plan, the step 3 plan and the step 4 plan that passes `plan_feasible`. If the LP does not finish, no row is fixed, the step is `incumbent`, and the bound is infinite. The plan is feasible and at least as good as the greedy plan in every path; tests/test_ladder.py asserts both on exact, forced step 4 and used-up clock runs.
- Dual bound: the smaller of the LP bound and the MILP bound on the kept rows, never below the plan value. Fixing in step 2 removes only options that cannot reach the greedy value, so the optimum of the kept rows equals the optimum of the full menu and its bound is a bound for the full menu. Step 4 adds no bound of its own. The gap is (bound - objective) / objective, 0 when the bound is not above the objective, and infinite when the objective is 0 or below or the bound is infinite; the output files show an infinite value as "open".
- One thread and the seed from the settings. The time limit is shared by the LP and both MILPs through one helper, and a test with a fake clock checks the 0.7 and 0.9 shares. Building each model is outside the shares, so the total time can exceed the limit slightly. The limit is not a hard guarantee.
- `plan_run.analyse` calls the ladder in place of `solve_milp`. `AnalysisResult` holds the `LadderResult` in `milp` and no longer carries a separate `LpBound`. analysis.md and analysis.html show the option counts, the step and a heuristic note.

## Complexity

Greedy is O(N log N) for N rows. Step 2 and the split in step 4 are O(N) after the LP. The LP and MILP costs depend on HiGHS and are not claimed here.

## Limits

- Step 4 is a heuristic. Its gap is against an upper bound, so it can overstate the distance to the optimum.
- `benchmarks/bench_plan.py` runs the ladder next to the three baselines and prints the rows before and after pruning, the LP bound, the MILP status and the step. It does not run `solve_milp` as a second reference; the exact reference check is in tests/test_ladder.py on small menus. The results in docs/benchmark.md cover the examples panel only.
- F at most T, the number of budget rows, holds for a basic solution (ADR 21). Step 4 frees the fractional bridges plus the near ties, so a menu with many ties frees more.

## Check

`pytest tests/test_ladder.py`
