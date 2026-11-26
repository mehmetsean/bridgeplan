# 20. Plan options, unit costs and assumptions

Status: Accepted

## Context

The plan needs, for every bridge, action and year, a cost and a benefit, and a yearly budget. The inputs are deck area (ADR 16), the FHWA state unit costs, the tail length and a few other numbers that are choices, not data. This record covers those inputs and the first pruning step. The solver is not part of it.

## Options

- Keep unit costs in code as a dict. Hard to check against the source page. Rejected.
- Fetch the FHWA page at run time. Makes a run depend on a live page, so numbers can change between runs. Rejected.
- Commit a small CSV of the "cost used" values with a sidecar that records the URL, the retrieval date and the sha256 of the page. A test checks the CSV against the sidecar. Chosen.
- Spread the benefit of a replacement over a bridge's life with discounting. Needs a discount rate that nothing in the data supports. Rejected; the spec uses no discounting.

## Decision

- Deck area: `plan_inputs.deck_area` (the panel function, kept in one place) gives square meters from Items 49, 52 and 32, each coded in tenths of a meter, with Item 32 used for a culvert whose Item 52 is 0000. `sqft_of` multiplies by 10.7639.
- Unit costs: `src/bridgeplan/data/fhwa_unit_costs_2025.csv` has one row per state (50 states, DC and Puerto Rico) with the "Cost Used For 2025 Estimates" value from the NHS table and from the non-NHS table, in dollars per square foot. The first two digits of Item 1 give the row, and Item 104 equal to 1 picks the NHS column. A state code with no row is an error. FIPS codes 60, 66, 69 and 78 have no row. Check: `python -c "from bridgeplan.plan_inputs import load_unit_costs; print([f for f in ('60', '66', '69', '78') if f in load_unit_costs().names])"` prints `[]`. `docs/unit_costs.md` lists the source, the retrieval and the checks.
- `plan_inputs.latest_table(panel, before_year)` takes the latest inspection of each bridge before a year as a `BridgeTable`. `plan_run.portfolio` builds the plan portfolio with it.
- Assumptions: `assumptions.json` holds tail years H (10), rehabilitation ratio (0.68), plan sample (0.05), budget levels (0.25, 0.5, 1, 1.5, 2), time limit (300 s), gap (1e-4), seed, the minimum case count for an empirical action effect (500) and the two fall-back ratings (9 and 7). Each entry has a note. H has no source; it is a choice and is labeled so. The loader rejects bad JSON, duplicate keys, a wrong shape at any level, wrong types and out-of-range values, with one message per case. The writer produces the committed file byte for byte.
- Options: for bridge i, action a and plan year t, the work is done at the start of year t. The rating distribution right after the work is the empirical one from ADR 16, and it counts as the state of year t. Later years follow the chain from that distribution, one starting rating at a time, weighted by its probability. A replaced bridge gets year built equal to the work year, so a cohort model moves it to the youngest age band; a rehabilitated bridge keeps its year built. Risk is the sum over the 10 plan years and H tail years of PoF times deck area, with no discounting. Years before t are the same as do nothing, so the benefit is deck area times the sum from year t of the PoF gap.
- Cost is deck area in square feet times the state unit cost. Rehabilitation cost is the ratio times that.
- Pruning step 1 (`prune`): drop options with benefit at most 0, then in each bridge and year keep an option only when its benefit is above that of every option with lower or equal cost that sorts before it (cost first, then larger benefit first), so an exact tie keeps one.
- Budget: B0 is the replacement cost of every bridge whose last rating is 0 to 4, divided by 10 years. A level multiplies it, so `budgets(base, level)` is linear in both arguments.

## Complexity

Options: for each of 2 actions, 10 years and at most 10 starting ratings, one forecast of at most 10 + H steps at cost O(n S^2) per step, so O(20 R n (10 + H) S^2) with R the number of ratings with positive mass and S = 10. Memory is one (n, 10 + H, S) array per forecast. Pruning sorts the options, O(m log m) for m options. No benchmark of option building against a simple baseline is part of this record; benchmarks/bench_plan.py prints the build time ([ADR 24](0024-size-ladder.md)).

## Limits

- A bridge with zero deck area has zero cost and zero benefit, so pruning drops its options.
- State averages are not project costs, and the page gives one number per state and system. Five values equal the national figure in the page's Totals row: Delaware NHS, District of Columbia NHS and non-NHS, Hawaii non-NHS and Puerto Rico non-NHS (see `docs/unit_costs.md`). Check: compare the CSV rows for these with the Totals row (393 NHS, 410 non-NHS) on the source page.
- Benefit rests on the fitted chain and on the national action effects, so it is an expected value under the model.
- The work-year rating counts for the full year of the work. Work done late in a year would count less.
- The tail length changes how much a long-lived replacement is worth. Its effect is planned to be shown by a sensitivity run.
- Pruning step 1 only compares options of the same bridge and year. A replacement in year 1 and a rehabilitation in year 2 of one bridge stay as separate options, and the solver picks at most one per bridge.
