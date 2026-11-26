# 15. Cohort chains, kappa tuning and probability of failure

Status: Proposed

## Context

ADR 14 fitted one pooled yearly chain. The spec asks for one chain per cohort, with the pooled chain as a prior, and for a probability of poor condition (PoF) that the plan can use. This record covers those parts. Empirical action effects came in ADR 16.

## Options

- One chain per cohort with no sharing. Cohorts with fewer than 100 transitions are listed in `CohortModel.small`, so thin cohorts are visible on every fitted model (listing them in an output: planned, report module), and their rows rest on few counts. Rejected as the only option, kept as kappa = 0.
- Hard pooling of small cohorts into larger ones. Needs merge rules and hides the choice. Rejected.
- A Dirichlet prior on each cohort row with the pooled row as its mean and weight kappa. One number controls the sharing, and the two ends are the cohort estimate and the pooled chain. Chosen.

## Decision

- Cohorts: 5 material groups from Item 43A (concrete 1 and 2, steel 3 and 4, prestressed 5 and 6, wood 7, other 0, 8, 9 and any code outside 0 to 9), bridge or culvert (Item 62 rated), and age bands 0 to 19, 20 to 39, 40 to 59 and 60+. That is 40 cohorts. `CohortSpec` holds the band edges and the small-cohort threshold (100). A bridge with year built 0 or below counts as age 0.
- Fitting: a transition uses the cohort at its start (start year minus year built). The M-step adds alpha + kappa x the pooled row to the expected counts of each allowed cell, then normalizes. The stop rule and the three starts are the same as for the pooled chain. The objective includes the prior, and a property test checks that it does not fall between steps.
- A cohort with no usable transitions gets the pooled matrix and a report with 0 iterations. Cohorts below `min_transitions` are listed in `CohortModel.small`. Each cohort has its own `MarkovModel` record (iterations, convergence, start difference, counts); no output file holds it yet.
- kappa = 0 gives the matrix `fit_chain` returns on that cohort's rows alone. A very large kappa gives the pooled matrix. Both are tested.
- kappa tuning: `tune_kappa(train, valid, spec, kappas)` fits the pooled chain once on train, fits the cohort chains for each kappa and scores the mean log loss on the validation rows (work flag off, gap 1 to 4, not leaving 0). Ties go to the smaller kappa. The grid is 0, 5, 20, 50, 200, 1000 and 5000. The function takes the two sets as given. The time split (T0 is the origin year, see docs/spec.md: fit through T0 - 2, validate on T0 - 1 and T0) belongs to the evaluate module, which does not exist yet.
- Forecast: step k of a forecast uses the cohort at age (start year + k) minus year built, so a bridge moves into the next age band while the forecast runs. `CohortModel.predict_proba` uses this for a gap of 1 to 4 years, and `CohortModel.propagate` gives the whole path.
- PoF: `risk.pof(model, bridges, years)` returns an (n, years) array. Column t - 1 is the probability of rating 0 to 4 after t yearly steps from the last inspection (t = 1 to years), so plan year 1 is the year after the last inspection. With `start_year`, plan year t is calendar year start_year + t - 1, the chain runs from the inspection year to the plan start, and a bridge inspected in or after start_year is refused. It takes either a pooled `MarkovModel` or a `CohortModel`. `BridgeTable` holds rating, culvert flag, material, year built and the year of the last inspection. Deck area, NHS and state were added in ADR 16.

## Complexity

Counting is O(C m). Here C is the number of cohorts (40), m the number of transitions, G the largest gap in years (4) and S the number of states (10). One fit is C x 3 starts x at most 5,000 steps of O(G^2 S^3). Tuning with K kappas (the grid size) costs K cohort fits. Propagation is O(Y n S^2) for Y forecast years and n bridges, with at most C matrix products per year.

## Not in this PR

Empirical action effects (first rating after a replacement or rehabilitation, with the fall-back to 9 and 7 below 500 cases) are left to the PR that adds the plan inputs. `Transitions` does not say why a row was flagged as work, so the cases where Item 27 (year built) or Item 106 (year reconstructed) changed cannot be told apart from the rest yet. Adding that field touches the panel code and the cache format, which is more than this PR should carry.

## Limits

- Tuning on validation log loss picks one kappa for all cohorts.
- The age band is exact on the start year; a bridge built mid-year is treated by calendar year only.
- Synthetic tests show the estimator behaves as designed. They say nothing about forecast skill on real bridges, which the evaluation PR measures.
