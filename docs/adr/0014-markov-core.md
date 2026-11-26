# 14. Markov core: persistence, per-gap empirical and the pooled EM chain

Status: Accepted

## Context

ADR 5 chose a yearly chain fitted by EM across gaps. This record covers the first part of it: the Forecaster protocol, the two baselines and the pooled chain. Cohorts and probability of failure are in ADR 15, and action effects in ADR 16.

## Options

- One matrix per gap only. Simple, but it gives no yearly step for the plan and ignores that a 2-year step is two yearly steps.
- Fit the yearly matrix by direct optimization of the likelihood. It needs a generic optimizer and a constraint handler. EM keeps rows valid by construction. Chosen: EM.
- Start from one point. A 2-year matrix can have more than one yearly root, so one start can land on another root. Chosen: three starts.

## Decision

- `Forecaster.predict_proba(tr, gap)` returns one row of 10 probabilities per transition, from its start rating and the given gap. Every model floors at 1e-6 and renormalizes (`types.floor_rows`).
- Fitting rows: work flag False and gap 1 to 4. Everything else is left out.
- Persistence: 1 - e_g stays, e_g goes one step down or up in the training ratio of down moves to up moves (all to the one neighbor at 0 and 9). A gap with no training rows uses the overall changed share.
- Per-gap empirical: counts plus alpha = 0.1 on all 100 cells, row normalized. It has no yearly structure.
- Pooled chain: allowed cells are j <= i + 1, rating 0 is absorbing. Transitions that start at 0 and leave it are dropped and counted (`n_left_zero`). Observed transitions whose cell has zero probability under the structure (for example a 2-step rise in one year) get weight 0 in the E-step and are counted (`n_zero_prob`).
- E-step and M-step as in the spec: W_g = N_g / P^g, E_g = P * sum over r of (P^r)^T W_g (P^(g-1-r))^T, then add alpha on allowed cells and normalize rows.
- Objective: log-likelihood plus alpha times the sum of log P on allowed cells. The M-step is the EM update for this objective. tests/test_markov_properties.py checks that the objective does not fall between steps. The stop rule (relative gain below 1e-10, or 5,000 steps) and the choice of the best start use this objective. The model also keeps the plain log-likelihood.
- Starts: smoothed 1-year rows where 1-year data exists, else 0.95 stay and 0.05 down; uniform over allowed moves; a seeded random start. The 0.95/0.05 start gets 1e-6 on the other allowed cells, so the objective is finite at step 0. The model keeps the largest cell difference between the three final matrices (`start_diff`); reporting it is planned (report module).
- `MarkovModel` is a frozen dataclass in `types.py` and has its own `predict_proba`, using matrix powers of the yearly matrix.
- The model code uses only numpy and the standard library.
- Inputs: alpha must be above 0 and ratings must be 0 to 9, otherwise ValueError. Gaps above 4 or below 1 are clipped to 1..4 when forecasting.

## Complexity

Counting is O(m) for m transitions. One EM step is O(G^2 S^3) with G = 4 gaps and S = 10 states, so the cost of a fit does not depend on m. A fit is at most 3 x 5,000 steps.

## Limits

- EM finds a local maximum. The three starts and the kept difference show whether the result depends on the start; they do not prove a global maximum.
- Work-flagged rows are left out, so the chain describes deterioration without flagged work, not the effect of work.
- Tests check recovery on synthetic data from tests/fixtures/p_true.json. They say nothing about how well the chain forecasts real bridges. That is measured by the evaluation (ADR 17 and ADR 18).
