# 7. MILP over option columns in highspy with baselines and a size ladder

Status: Accepted

## Context

The plan picks at most one action per bridge under a budget for each year. Worst-first is the common practice rule. A greedy ratio rule may come close when single bridges are small next to the budget.

## Decision

Build one binary column per bridge, action and year. Maximize expected benefit with one row per bridge and one budget row per year, solved with highspy. Compare with worst-first, worst-first-menu and greedy ratio on the same inputs, and report the LP bound and the MILP status and gap. A size ladder of pruning, reduced-cost fixing, a greedy start and fix-and-solve will handle large samples, and the heuristic step will be reported as such.

## Consequences

The result is exact under the model when the status says optimal. Its lead over baselines measures the optimization, not real-world outcomes. Only the plan module imports highspy. Large samples may stop at the time limit, and the run will say so.
