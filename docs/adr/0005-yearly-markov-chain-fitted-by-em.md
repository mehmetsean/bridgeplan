# 5. Yearly Markov chain fitted by EM across gaps

Status: Accepted

## Context

Inspections are 1 to 4 years apart, so a pair of inspections mixes real change with the length of the gap. The plan needs yearly steps. Using only biennial pairs would drop annual and 4-year gaps.

## Decision

Fit one yearly transition matrix per cohort by expectation maximization, where a g-year transition from i to j has likelihood (P^g)[i, j]. At most one step up a year, rating 0 absorbing, a small pseudo-count on every allowed cell. A pooled chain is the prior for cohort chains.

## Consequences

All routine inspection pairs are used and the same matrix serves one-step scoring and the 10-year plan. Each EM step does not grow with the number of transitions. A 2-year matrix can have more than one yearly root, so several starts run and the model keeps their difference; reporting it is planned (report module).
