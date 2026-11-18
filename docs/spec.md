# bridgeplan spec (v0.1, with the v0.2 plan)

Repository, package, import and CLI name: bridgeplan. Uses only public data and public literature; nothing from any employer.

## Problem
A bridge owner with a fixed yearly budget has to choose which bridges to repair or replace, and when. A common rule is worst-first: fund the lowest-rated bridges first. It ignores how fast each bridge is likely to decline, how much deck area is at stake and what the work costs.
Markov chains on condition ratings are the classic deterioration model (for example Morcous, Lounis and Mirza, "Identification of Environmental Categories for Markovian Deterioration Models of Bridge Decks", Journal of Bridge Engineering 8(6), 353 to 361, 2003, DOI 10.1061/(ASCE)1084-0702(2003)8:6(353)). Newer work uses machine learning. The FHWA InfoBridge document "Condition Rating Forecast of Bridge Components, Machine Learning Models" by Heng Liu, Jean A. Nehme and Ping Lu (https://infobridge.fhwa.dot.gov/Content/Documents/Models/Condition_Rating_Forecast_of_Bridge_Components_Machine_Learning_Models.pdf, retrieved 2026-11-17) says in Section 4 "Procedure", Step 1, that "bridges with condition rating increases in history were not included in the modeling", and in Step 3 that the selected bridges are "randomly split into two subsets for model training and testing". A random split by bridge measures fit on bridges like the training ones, not forecasts of later years.
bridgeplan will build a bridge-by-inspection panel from the public FHWA National Bridge Inventory (NBI) yearly files, will score Markov chains against two simple baselines on forward-in-time holdout years, will turn the forecasts into risk, and will pick a budget-limited 10-year candidate work plan with a MILP in HiGHS, compared with worst-first and a greedy ratio rule on the same inputs. Every README number will be recomputed by a script in the repo.

## User and buyer
- Analysts at county, city and small state-district road departments, and the planning consultants who prepare bridge programs for them. Not state DOTs that already run a bridge management system.
- Data and decision science readers who want a tested example of panel data cleaning, forward-in-time evaluation, calibration and budget optimization on real public data.
- Money path: paid setup for a consultancy or owner (run on their NBI subset or inventory export on their own machine, set unit costs and budgets, deliver the analysis), a paid commercial license for firms that use it in paid work, and paid support.

## MVP (v0.1)
Python 3.11+. CLI: `bridgeplan fetch --years 2000-2025 --out data/raw`, `bridgeplan build data/raw --sample 0.10 --out data/panel.npz`, `bridgeplan evaluate data/raw --out eval/`, `bridgeplan plan data/panel.npz --budget-level 1.0 --plan-sample 0.05 --out plan/`, `bridgeplan reproduce` (the full run with the README settings) and `bridgeplan reproduce --quick` (examples/ only, no download, under a minute).

### Data
- Source: NBI files in the Coding Guide format for 2000 to 2025, one all-states zip per year (one file, or one member per state), read as fixed-width (layout checked in docs/nbi_fields.md). The FHWA ASCII page says "2025 was the last year data was submitted to FHWA in the Coding Guide's ASCII format" (https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm, retrieved 2026-11-17). Files in the SNBI format are a later version (SNBI publication, March 2022: https://www.fhwa.dot.gov/bridge/snbi/snbi_march_2022_publication.pdf ; FHWA implementation memo: https://www.fhwa.dot.gov/bridge/pubs/Memo-Implementation_Specifications_National_Bridge_Inventory_FINAL.pdf ; final rule, Federal Register 2022-05-06: https://www.govinfo.gov/content/pkg/FR-2022-05-06/html/2022-09512.htm). Years before 2000 stay out until their units and layout are checked.
- Size: measured on 2026-11-17 for every pinned year and listed in docs/nbi_fields.md. The 26 zips total 1.36 GB (48.5 to 55.1 MB each), one year unzipped is 264 to 312 MB, and the record length is 432 for 2000 to 2011, 433 for 2012 to 2015, 434 for 2016 and 445 for 2017 to 2025. For 2024 the 623,218 records of 445 characters equal the 623,218 highway bridges on the FHWA download page. build reads one zip at a time as a stream, never unzips to disk, and keeps only the fields below.
- Full-run targets, measured and printed in docs/benchmark.md: under 2 GB of disk including the zips, under 2 GB of RAM for the full population, build under 30 minutes for 26 years, evaluate under 10 minutes and one plan level under 10 minutes at the default samples, on a laptop.
- Layout gate (hard): for every year, record length, the position of every item read, and value checks on a sample of records (state codes, ratings 0 to 9 or N, valid MMYY dates, year built range, and a plausible median for Items 32, 49 and 52 so a factor of 10 slip fails). A year that fails is listed and dropped, and every report says so. Records whose length differs from the year's (about 13 to 14 percent in 2000 and 2003 to 2006) are not read, and the panel step counts them.
- Fields are read by position from the FHWA record format page (https://www.fhwa.dot.gov/bridge/nbi/format.cfm); code meanings come from the 1995 Coding Guide (FHWA-PD-96-001). docs/nbi_fields.md holds the page numbers, and the text of 23 CFR 490.409 (https://www.law.cornell.edu/cfr/text/23/490.409) with its retrieval date.

| Use | NBI items |
|---|---|
| Key and filter | 1 state, 8 structure number, 5A record type, 112 NBIS length |
| Condition | 58 deck, 59 superstructure, 60 substructure, 62 culvert (0 to 9, or N) |
| Timing and work | 90 date of last routine inspection (MMYY), 91 designated inspection frequency (months), 27 year built, 106 year reconstructed (0000 if never) |
| Area and cost | 49 structure length, 52 deck width (0000 for a culvert under fill, Coding Guide page 33), 32 approach roadway width, 104 NHS |
| Cohorts | 43A material, culvert or bridge (Item 62 rated or not), age from Item 27 |

### Panel and transitions
- State: the lowest applicable rating, per 23 CFR 490.409(b): the lowest of Items 58, 59 and 60 for a bridge, Item 62 for a culvert. Poor is 0 to 4, fair 5 or 6, good 7 to 9. Records with no applicable rating are dropped and counted.
- One row per bridge (state plus structure number) and routine inspection (Item 90). A two-digit year resolves to the latest year at or before the file year. Bridges are sampled by a stable hash of the key (default 10 percent, about 62,000 bridges; `--sample 1.0` for all).
- Dedup per origin: for an origin T0, only files from years up to T0 build training and tuning rows. An inspection repeated in several of those files is kept once and the latest of them wins, so a later correction cannot reach a model fitted at T0. Test outcomes use the latest file, but the start side of a test transition (the start inspection's ratings, Item 27 age, cohort and Item 91 gap) uses the version from files up to T0, so a later correction cannot reach the forecast input. A rating that changes between files while Item 90 stays the same (a correction, or a non-routine inspection, which does not update Item 90) is treated as a correction of that inspection and counted per year.
- Transitions: consecutive routine inspections of one bridge. Gap in years from months: 6 to 17 is 1, 18 to 29 is 2, 30 to 41 is 3, 42 to 53 is 4; other realized gaps are dropped and counted.
- Work flag: Item 27 or Item 106 changed, or the rating rose by 2 or more. Flagged transitions are left out of fitting and of the main scores. This selects on the outcome (a big rise is seen only afterwards), so the counts removed per split are printed, and two sensitivity rows rescore with the flag at any rise of 1 or more, and with no rise rule (Items 27 and 106 only).

### Forecasts
Each model gives a probability for all 10 ratings, with a 1e-6 floor before renormalizing. All implement one Forecaster protocol, so v0.2 boosting plugs in without changes elsewhere.
1. Persistence: 1 - e_g on the current rating, e_g split between one step down and one step up in the training ratio (all to the one neighbor at 0 and 9); e_g is the training share of changed transitions with gap g.
2. Per-gap empirical matrices: for each gap g, training counts from i to j plus the same pseudo-count as the chains, normalized by row. No yearly structure.
3. Pooled yearly chain: one 10 x 10 yearly matrix P fitted by EM, where a g-year transition from i to j has likelihood (P^g)[i, j].
4. Cohort chains: one P per cohort (5 material groups from 43A, bridge or culvert, age bands 0 to 19, 20 to 39, 40 to 59 and 60+, so 40 cohorts), with the pooled P as a Dirichlet prior of weight kappa tuned on validation years. The report lists cohorts with fewer than 100 transitions. A forecast moves a bridge into the next age band as it ages, so the forecast chain is time-inhomogeneous; in fitting, each transition uses its cohort at the start.

EM for a yearly chain:
- Allowed cells: P[i, j] = 0 for j > i + 1 (at most one step up a year); rating 0 is absorbing. Transitions that start at 0 and leave it are dropped and counted. W_g is 0 wherever P^g is 0, and any observed transition with zero probability under the fitted structure is counted and reported. A pseudo-count alpha = 0.1 goes on every allowed cell.
- E-step for gap g with count matrix N_g: W_g = N_g / P^g cell by cell (0 where N_g is 0), and the expected yearly counts are E_g = P * (sum over r = 0 to g - 1 of (P^r)^T W_g (P^(g-1-r))^T), where * is cell by cell. Each r costs two 10 x 10 products, so one EM step over gaps 1 to G costs O(G^2 S^3) whatever the number of transitions. M-step: row-normalize the sum of E_g plus alpha (plus kappa x the pooled row for a cohort).
- Starts: rows with 1-year data start at their smoothed 1-year counts; other rows except rating 0 (which stays absorbing) at 0.95 stay and 0.05 one step down. Two more starts (uniform over allowed moves; a seeded random start) run too, the best log-likelihood is kept, and the largest cell difference between starts is reported, because a 2-year matrix can have more than one yearly root.
- Stop when the log-likelihood gain falls below 1e-10 relative, or after 5,000 steps. Iterations and convergence are reported per cohort.

### Risk, costs and actions
- PoF(i, t) = probability that bridge i is poor in plan year t under its cohort chain, starting at its last inspection. Failure here means poor condition, not collapse, closure or posting. The plan steps by calendar year with the yearly P, so it needs no inspection gap.
- CoF(i) = deck area in square meters: (Item 49 / 10) x (Item 52 / 10), or (Item 49 / 10) x (Item 32 / 10) for a culvert with Item 52 coded 0000, as in 23 CFR 490.409(c)(1). Risk(i) = sum over the 10 plan years and H tail years of PoF(i, t) x CoF(i), in expected poor square-meter-years, without discounting. H is an assumption in assumptions.json.
- Cost = deck area in square feet x the state "cost used" from FHWA's Bridge Replacement Unit Costs 2025 page (https://www.fhwa.dot.gov/bridge/nbi/sd2025.cfm, USD per square foot, NHS or non-NHS by Item 104), where Items 49, 52 and 32 are coded in tenths of a meter with an assumed decimal point (1995 Coding Guide, https://www.fhwa.dot.gov/bridge/mtguide.pdf, Items 32, 49 and 52; docs/nbi_fields.md states this with the page numbers, and the layout gate checks a plausible range, so a factor of 10 slip fails), so deck area in square meters = (Item 49 / 10) x (Item 52 / 10, or Item 32 / 10 for a culvert), and deck area in square feet = deck area in square meters x 10.7639. Rehabilitation is 68 percent of it, the ratio FHWA uses on that page. Applying a state average to one bridge is an assumption, and outputs say so.
- Actions: rehabilitate or replace, at most one per bridge in the horizon. After replacement the rating follows the empirical first rating of bridges whose Item 27 changed; after rehabilitation, the empirical rating after an Item 106 change. Both come from training years with counts printed, and fall back to 9 and 7 below 500 cases.

### Plan
- Portfolio: bridges in the 2025 file whose hash falls in the plan sample (default 5 percent, about 31,000): a national sample, not any owner's network. `--state` limits it to one state.
- Options (i, a, t) have cost c and benefit b = Risk(i, do nothing) - Risk(i, a in year t). Budgets B_t are in constant dollars, at 0.25, 0.5, 1, 1.5 and 2 times B0, the cost of replacing every bridge whose last rating is poor, spread over 10 years.
- MILP (highspy): maximize the sum of b x; per bridge, the sum of x <= 1; per year, the sum of c x <= B_t; x binary. One thread, fixed seed, time limit 300 s, relative gap 1e-4. Status, objective, dual bound, gap, nodes and time are always reported; a run stopped by the time limit is never called optimal.
- Size ladder: (1) drop options with b <= 0, and options beaten in the same bridge and year by a cheaper one with at least the same benefit; (2) solve the LP and fix to 0 every option whose reduced cost exceeds the LP bound minus the greedy value; (3) start the MILP from the greedy plan (highspy setSolution); (4) if the time limit hits, fix every bridge the LP leaves integral, except near ties (reduced cost within 1 percent of the remaining gap, the LP bound minus the current best plan), and solve the rest: the at most T fractional bridges plus the near ties. Step 4 is reported as a heuristic with its gap to the LP bound.
- Worst-first, an assumed practice rule: each year, untreated bridges sorted by most likely rating under do nothing (lowest first, ties by deck area, then key); 4 or less gets replacement, 5 or 6 rehabilitation, 7 or more nothing; funded if it fits the money left that year. Picks are scored with the same benefit function, even ones dropped from the menu.
- Worst-first-menu: the same order, but the action is that bridge's best b / c option for the year. Next to worst-first, it shows how much of the gap comes from order and how much from action choice.
- Greedy ratio, same menu as the MILP: options by b / c, highest first; taken if the bridge is untreated and the year has room.
- LP bound: the relaxation with x >= 0 only, solved by simplex, and its count F of fractional bridges.
- Metrics for do nothing and each method: expected poor deck area-years avoided, avoided per dollar, spend per year, bridges treated, expected share of deck area poor in year 10 and averaged over the horizon. All are expected values under the fitted model, and the MILP maximizes that same function, so when it is solved to optimality it is never below the baselines by construction; the evidence is the size of the gap and how it holds across budget levels and sample sizes.
- Plan intervals: for each fixed plan, a Poisson-weighted bootstrap over bridges of the per-bridge benefit sums (1,000 draws). They are conditional on the fitted model: they show spread across the sampled bridges, not model error.

Outputs: metrics.csv, calibration.csv, plan.csv (bridge key, action, year, cost, benefit), analysis.md and analysis.html with every assumption, and README.txt with the notice and disclaimer. CSV cells starting with =, +, - or @ are escaped.

## Design
Constraints: public data only; nothing after an origin year may reach a model fitted at that origin; runs on a laptop; a short runtime dependency list; every output can be recomputed by a reader.
- Transition unit. Yearly file to yearly file mixes real changes with rows repeated between biennial inspections. Biennial pairs only would drop annual and 4-year gaps. Chosen: all routine inspection pairs and one yearly chain fitted by EM across gaps, which also gives the yearly steps the plan needs.
- Deterioration. A Markov chain has few parameters, forecasts many years by matrix powers and is easy to inspect, but sees bridge detail only through cohorts. Survival models of time in state handle age but need censoring work. Gradient boosting uses every field but forecasts one step unless iterated; it comes in v0.2 behind the Forecaster protocol, with a feature ablation. Chosen for v0.1: cohort chains drive the plan, scored against persistence and per-gap empirical matrices.
- Planning. Worst-first is the practice baseline. Greedy ratio should come close when single bridges are small next to the total. The MILP is exact under the model and accepts side constraints (carryover in v0.2). A model with several actions per bridge is larger and moves to v0.2.
- LP note. With x >= 0 only (x <= 1 follows from the bridge rows), the LP has n + T rows, so a basic solution has n + T basic variables counting slacks, and every positive variable is basic. Each bridge row has at least one positive variable (an x or its slack), and a fractional bridge has at least two. So n + F <= n + T, which gives F <= T. Dropping the fractional bridges leaves a feasible plan, so the integrality gap is at most the sum of the T largest per-bridge benefits. The LP bound is close only when single bridges are small next to the total.
- Solver. highspy is the official HiGHS binding (MIT), needs only numpy, reports the dual bound and gap, and takes a start solution. It is on the Pyodide package list (https://pyodide.org/en/stable/usage/packages-in-pyodide.html, checked 2026-11-17: highspy 1.13.1, numpy 2.4.6, scikit-learn 1.8.0), so v0.2 can run the same plan module in the browser. scipy.optimize.milp also wraps HiGHS but puts scipy in the plan path; OR-Tools CP-SAT needs integer coefficients; highs-js would need the model rebuilt in JavaScript as LP text.
- Files and ETL. Fixed-width files, because the FHWA format page (https://www.fhwa.dot.gov/bridge/nbi/format.cfm) defines one set of positions; the delimited files' headers were not checked across years. numpy arrays and a compressed .npz cache: pandas, polars or DuckDB would shorten the ETL but add install weight, and the work is a projection, one sort and a self-join on sorted keys.

Runtime dependencies: numpy (arrays, EM, forecasts, option tables; highspy needs it too) and highspy (LP and MILP). Nothing else: the standard library handles download, zip reading, hashing and CSV. scikit-learn comes in v0.2 as an optional extra for boosting.

Modules: types (frozen dataclasses), nbi (field table, record parser, layout gate), fetch (sources.json, download, hash check, zip guard), panel (dedup per origin, state, transitions, work flags, sampling, cache), markov (persistence, per-gap empirical, EM chains, forecasts), evaluate (the only module that splits by time and reads outcomes after an origin), risk (PoF, deck area, unit costs, action effects, assumptions), plan (options, size ladder, MILP, baselines, metrics; the only module that imports highspy), report, cli. plan never imports evaluate; nbi and panel import no model code.
```python
def fetch(years: Sequence[int], out: Path, sources: Sources | None = None) -> list[FetchedFile]: ...
def build_panel(raw: Mapping[int, Path], sample: float = 0.10, max_file_year: int | None = None) -> Panel: ...
def transitions(panel: Panel) -> Transitions: ...
class Forecaster(Protocol):
    def predict_proba(self, tr: Transitions, gap: IntArray) -> FloatArray: ...  # (m, 10), rows sum to 1
def fit_persistence(tr: Transitions) -> Forecaster: ...
def fit_empirical(tr: Transitions, alpha: float = 0.1) -> Forecaster: ...
def fit_chain(tr: Transitions, cohorts: CohortSpec | None = None, kappa: float = 0.0, alpha: float = 0.1) -> MarkovModel: ...
def evaluate(raw: Mapping[int, Path], plan: EvalPlan) -> EvalReport: ...
def pof(model: MarkovModel, bridges: BridgeTable, years: int) -> FloatArray: ...  # (n, years)
def build_options(bridges: BridgeTable, model: MarkovModel, a: Assumptions, horizon: int = 10) -> Options: ...
def solve_milp(opts: Options, budgets: Sequence[float], s: SolveSettings, start: PlanResult | None = None) -> PlanResult: ...
def worst_first(opts: Options, budgets: Sequence[float], menu_actions: bool = False) -> PlanResult: ...
def greedy_ratio(opts: Options, budgets: Sequence[float]) -> PlanResult: ...
def write_analysis(out: Path, result: AnalysisResult) -> None: ...
```

Complexity (R raw records, m transitions, S = 10 states, G = 4 gaps, C cohorts, I EM steps, n plan bridges, A = 2 actions, T = 10 years, H tail years, N = n A T options, B bootstrap draws):
- Parsing O(R); dedup and pairing by one sort, O(R log R), once per origin.
- EM: counting O(m); one step O(G^2 S^3) per cohort, so O(C I G^2 S^3) in total, independent of m.
- Forecasts and option benefits: O(n (T + H) S^2) for do nothing and O(N (T + H) S^2) for options, as batched matrix-vector products.
- MILP: N binaries before pruning, n + T rows, 2N nonzeros. At the 5 percent plan sample, about 31,000 x 2 x 10 = 620,000 binaries; at 10 percent, about 1.24 million. It is a multiple-choice knapsack with T budget rows, NP-hard in general.
- Worst-first O(T n log n); greedy O(N log N); bootstrap O(B n) on per-bridge sums.

## Evaluation design
- Rolling origins T0 = 2016, 2019 and 2022. Training and tuning rows come only from files up to T0. Fit on transitions whose later inspection is in or before T0; kappa is tuned on an inner split (fit through T0 - 2, validate on T0 - 1 and T0), then the model is refit through T0. Test on transitions whose later inspection falls in T0 + 1 to T0 + 3: windows 2017 to 2019, 2020 to 2022 and 2023 to 2025.
- Gap input: at test time every model gets the gap from Item 91, the designated frequency at the start inspection, mapped with the table above (under 6 months counts as 1 year, over 53 months counts as 4, and 0 or blank is dropped; each case is counted), because it is known at the start. The realized gap is known only after the outcome, and bridges that worsen can get shorter intervals. Fitting uses realized gaps, which are training data. A sensitivity row scores with realized gaps, and the report counts test rows where the two differ. The test set is the transitions with realized gaps 1 to 4; breakdowns by gap use the Item 91 gap, and the sensitivity row uses the realized gap.
- One-step metrics per model and window: log loss, ranked probability score (suited to ordered ratings), multi-class Brier score, mean absolute error of the expected rating, accuracy of the most likely rating and within-one accuracy. Calibration: reliability tables (10 equal-count bins) and expected calibration error for P(poor at next inspection) among bridges not poor at the start, and for P(any drop). Breakdowns by current rating and gap. Persistence will likely be hard to beat on accuracy because most ratings do not change between inspections; the probability scores are where models should differ. The README reports what is measured either way.
- README headline: the 2023 to 2025 window, with the statement that scores cover transitions without a work flag and the share removed. Every window and both work-flag sensitivity rows are shown.
- Multi-step check of the PoF that feeds the plan, for origins 2016 and 2019 (2022 runs past the data). Start: each bridge's last routine inspection in T0 - 1 or T0, if not poor. Outcome: its first routine inspection 3 to 5 years later; h is the rounded years between them, so this check is conditional on when that inspection happened. Predicted PoF at h against what happened: Brier score, calibration in the large, AUC, and the share of bridges that became poor found in the top 10 percent by PoF and by current rating. Two rows: no work flag between start and outcome, and all bridges, to bracket the work bias. Only bridges still in the file at the outcome count (survivor bias). The plan looks 10 years plus the tail ahead, past this validated 3 to 5 years.
- Intervals: cluster bootstrap over bridges (Poisson weights, 1,000 draws, fixed seed), percentile 95 percent, for each metric and for paired differences against persistence and against the per-gap empirical baseline. They hold the fitted models fixed, so refit variance is not in them, and they treat bridges as independent, so state and inspector effects are not in them either; a sensitivity row reruns the paired differences with states as clusters.
- src/bridgeplan/measured.json holds the full run and a CI block from examples/. scripts/make_measured.py --check recomputes the CI block in CI. The CI block runs EM for a fixed 500 steps with no stopping rule; chain values and everything computed from them are checked within 1e-6, and values that do not depend on EM (panel counts, baseline scores) within 1e-9. numpy and highspy are pinned for golden values; MILP results compare objective and status, not plan identity. The examples/ numbers are regression values, not results. The full run is rebuilt before each release; scripts/reproduce_readme.py regenerates every README number from it, and the README says which numbers need the full download, with its measured time and disk use.

## Benchmark
benchmarks/bench_plan.py: hash samples of 0.1, 1 and 5 percent of bridges (about 620 to 31,000), 10 years, 2 actions, budget levels 0.5, 1 and 2. The 10 percent sample (about 1.24 million binaries before pruning) is run and reported as best effort. Printed per run: options before and after pruning, build time, LP time, bound and F, MILP status, time, gap and the ladder step that finished; worst-first, worst-first-menu and greedy time and objective; each as a share of the MILP; year-10 poor deck area share. A small-owner case (200 bridges, level 0.5) shows replacements that are large next to a year's budget. Median of 3 runs below 5,000 bridges; machine, Python and library versions printed; results in docs/benchmark.md. CI runs a quick form on examples/ and asserts that the MILP is at least every baseline within the gap when it finishes, and that the dual bound is at least every baseline when the time limit hits.

## Non-goals
- Not an inspection, safety assessment, load rating or engineering assessment of any bridge.
- No element-level condition states, SNBI format files, transit or other asset data, traffic-based consequences, budget carryover, network effects between bridges, project bundling, closure scheduling or preservation actions for good bridges in v0.1.
- No server, accounts, upload or tracking. No code copied from research repositories.

## Version plan
- v0.2: gradient boosting behind the Forecaster protocol (scikit-learn HistGradientBoostingClassifier as an optional extra, early stopping on later validation years through X_val, a feature ablation, a model timing benchmark); a user cost consequence (ADT, Item 109 truck share, Item 19 detour km, assumed vehicle costs and days) and a `--poor-at` setting; budget carryover; plan intervals from 200 chain refits on resampled bridges; in-browser re-plan with Pyodide and highspy; a "your CSV" mode for any rated asset list (id, rating, age, cost, area or consequence) that never leaves the page, with a synthetic sample; chains per component; boosting-implied matrices driving the plan; Monte Carlo condition paths; several actions per bridge; NBI Items 94 and 96 cost estimates next to the unit cost method.
- v0.3: SNBI format files through the FHWA data crosswalk with a schema break flag; a continuous-time chain.

## Demo plan
- Static GitHub Pages site in site/, built from precomputed JSON by scripts/make_site_data.py. v0.1 runs no solver in the browser: the page shows the numbers the scripts reproduce and stays small.
- Forecasts page: metrics per model and window with intervals and the work-flag share; the reliability chart for P(poor) as hand-written inline SVG with the same numbers in a table; the pooled yearly matrix as a table with a value in every cell (color only as an extra).
- Plans page: pick one of the 5 budget levels; spend per year and expected poor deck area share over 10 years for do nothing, worst-first, worst-first-menu, greedy and MILP (SVG plus a table), poor deck area-years avoided per dollar with intervals, the solver status and gap, and the assumptions. A line under the chart says these are expected values under the model. Aggregates only: no list of named bridges in the demo or README, so nothing reads as a verdict on one bridge.
- The page loads no user data, makes no requests to other hosts (CSP connect-src 'self', checked by the browser test), sets no cookies and has no tracking. Design tokens from the synthbiz demo stylesheet. Keyboard use, a label on every control, status in text and not color alone, wide tables scroll in their own box. tools/browser-check/check.mjs must print RESULT: PASS at desktop and phone sizes.

## Test plan
- Unit: field slicing on hand-built records in the NBI layout (marked synthetic), N handling, MMYY resolution, Item 91 gap mapping, the culvert width rule (Item 52 coded 0000), the lowest-rating rule, dedup per origin, same-date rating changes, work flags, gap mapping, hash sampling stability, metrics against hand-computed values, unit cost lookup.
- Property (hypothesis):
  - EM: the objective is the log-likelihood on the aggregated counts plus the log prior, floor excluded; it never falls between steps beyond a relative 1e-12. Rows are non-negative, sum to 1 and keep the structural zeros. With only 1-year gaps EM returns the smoothed count estimate after one step. Data simulated from the matrix in tests/fixtures/p_true.json (at most one step up, rating 0 absorbing) with 30 percent 1-year, 60 percent 2-year and 10 percent 4-year gaps and 200,000 transitions recovers it within 0.01 per cell on rows with at least 1,000 draws and within 0.05 on rows with fewer. kappa = 0 gives the cohort estimate and a very large kappa the pooled one.
  - Forecasts: rows sum to 1. For a chain with no upward moves, PoF never falls over time, because the poor set {0, ..., 4} is down-closed and cannot be left.
  - Metrics: log loss and RPS are 0 for a perfect forecast; RPS is half the Brier score with 2 classes; bootstrap lower <= upper.
  - Plan, solved with relative and absolute gap 0: on random tiny instances (up to 6 bridges, 3 years, 2 actions) the MILP objective equals brute force, is at least every baseline and at most the LP bound; scaling every CoF by c > 0 scales the objective by c. Objectives are compared, not plans, except on an instance whose brute-force optimum beats the runner-up by a clear margin, where the plan must match. F <= T on a simplex LP solution. Every plan meets each budget with at most one action per bridge.
- Time guard: for every origin, no training or tuning row has an outcome after its cutoff, every test outcome is after T0, and rewriting values in files after T0 changes no training or tuning output and no start-side feature or forecast of a test transition.
- Boundaries: plan does not import evaluate; nbi and panel import no model code.
- Regression: golden metrics, MILP objective and status for examples/; every fixed bug adds a case.
- Input limits: a hash mismatch, zip member names with paths, a member over the 1 GB cap (above the about 280 MB unzipped year), short records, non-ASCII bytes, a year that fails the layout gate, too many options (default cap 5 million) and negative budgets each give a clear error.
- CI: ruff, mypy --strict, pytest on Python 3.11 and newer versions that have highspy wheels, at least 90 percent line coverage on src/bridgeplan, make_measured.py --check, `bridgeplan reproduce --quick`, and the browser test in its own job. CI never downloads NBI files.

## Data
- No raw NBI file is committed. src/bridgeplan/sources.json pins each year's file URL and sha256. fetch downloads only those URLs over HTTPS from www.fhwa.dot.gov (also for redirects), one at a time, and stops on a hash mismatch. FHWA may correct files during the year, so a mismatch is reported with the new hash, and the pin changes only in a reviewed PR with a CHANGELOG line. Zip members are streamed; member names with paths and members over the cap are refused; nothing downloaded is ever run.
- examples/: a 0.25 percent hash sample of bridges, routine inspections only, the fields the models use, under 3 MB, with the outputs made from it.
- src/bridgeplan/data/fhwa_unit_costs_2025.csv: the state "cost used" values from FHWA's Bridge Replacement Unit Costs 2025 page.
- DATA.md records, for each source: name, page and file URLs, retrieval date, sha256 and the page's update date; the statements exactly as published (the NBI pages say data may be corrected during the year and should not be used for route clearance; the 23 U.S.C. 409 notice on the NBI download page is copied word for word); and the plain fact that no license text was found on these pages. It makes no claim about the data's license status and lists what bridgeplan changes (field selection, sampling, dedup).

## PR sequence (v0.1)
One feature per PR, commits under about 800 lines except generated data.
1. spec: this file.
2. scaffold: LICENSE, stub README, pyproject (numpy, highspy), types, CLI stub, CI, Dependabot, CodeQL, .gitignore for data/ with override lines so CSV files in examples/ and src/bridgeplan/data/ are committed, ADRs (public data and no single state by default, years 2000 to 2025, lowest-rating state, EM yearly chain, time-based splits and per-origin dedup, MILP over option columns, precomputed v0.1 demo, aggregates only in public pages).
3. NBI reader and fetch: field table, layout gate, docs/nbi_fields.md, sources.json pins, zip guard, fixtures; `fetch`.
4. panel: dedup per origin, transitions, work flags, sampling, cache, the examples/ sample; `build`.
5. forecasts: persistence, per-gap empirical, pooled and cohort EM chains, PoF, empirical action effects.
6. evaluation: rolling origins, time guard, metrics, calibration, sensitivity rows, bootstraps, multi-step check, measured.json, make_measured.py; `evaluate`, `reproduce --quick`.
7. plan: deck area, unit cost table, assumptions.json, options, MILP, worst-first, worst-first-menu, greedy, LP bound, metrics, plan intervals; `plan`.
8. scale and benchmark: the size ladder (pruning, reduced-cost fixing, greedy start, fix-and-solve), benchmarks/bench_plan.py, docs/benchmark.md.
9. demo: site/, make_site_data.py, browser test, its ADR.
10. docs and release: README, DATA.md, THIRD_PARTY_NOTICES.md, SECURITY.md, CHANGELOG.md, issue templates, screenshots, reproduce_readme.py, `reproduce`; release v0.1.0.

## License
- All rights reserved. LICENSE is an exact copy of the project license template with the year the repo is created. README License section: "All rights reserved. You may view the code and run it to evaluate it. Commercial use needs a paid license from Mehmet Tuzunkan: https://www.linkedin.com/in/mstuzunkan". The same notice goes in README.txt in every output folder and in examples/, in the analysis files and in the demo footer. Those files also carry the FHWA source note; the notice covers bridgeplan's own work, not FHWA's data.
- Package metadata: license = "LicenseRef-Proprietary", license-files = ["LICENSE"], no OSI classifiers. Outside code contributions are not accepted; bug reports by issue are fine. No CONTRIBUTING.md.
- Third-party parts keep their own licenses, listed in THIRD_PARTY_NOTICES.md: numpy, highspy and HiGHS; pytest, hypothesis, ruff, mypy and Playwright as dev tools. Data sources and their terms as published are in DATA.md.

## Liability notes
- Every analysis file, every plan output folder and the demo footer say: "Decision support only, not engineering, legal, tax, accounting or financial advice. Not a bridge inspection, safety assessment or load rating. No guarantee of compliance with any rule or of any result. Condition ratings are inspector judgments from visual inspections. Forecasts are statistical, will be wrong for many single bridges, and rest on the assumptions shown. Do not use for route clearance."
- Output is called an analysis and a candidate work plan. Public pages show aggregates only. The CLI writes per-bridge rows only to the user's own output folder, next to the disclaimer.
- No affiliation with or endorsement from FHWA, USDOT or any state or local agency, and no claim that any agency uses bridgeplan. DATA.md quotes the 23 U.S.C. 409 notice from the FHWA download page; bridgeplan makes no statement about how it applies to anyone's use.
- Public data only, nothing from any employer. Unit costs and the tail length are labeled assumptions everywhere they appear.

## Limits
- Ratings are visual judgments; practice differs by state and inspector, and a new inspector can move a rating.
- The lowest rating is not exactly Markov. Age-band cohorts help but do not fix that.
- Work detection relies on Items 27 and 106. The Coding Guide leaves overlays, painting, emergency repairs and some retrofits out of Item 106, so some repairs stay in as unflagged rises. A renumbered bridge looks like a new bridge.
- The work flag selects on the outcome. Main scores cover transitions without it; the sensitivity rows show how much that choice moves them.
- The Item 91 gap is the planned interval, not the actual one. The multi-step check is conditional on when the outcome inspection happened.
- Intervals hold the fitted models fixed and treat bridges as independent; the state-cluster row is the only check on state effects.
- PoF is the chance of poor condition, not of collapse, closure or posting. It is checked 3 to 5 years ahead; the plan uses it 10 years and more ahead.
- Plan results are expected values under the fitted model, and the MILP is optimal for that same model when its status says so, so its lead over the baselines measures the optimization, not real-world outcomes.
- Unit costs are state averages for replacing poor bridges, and one project can cost far more or less. Rehabilitation at 68 percent is FHWA's estimating ratio, not a measured cost.
- One action per bridge in 10 years, no preservation work, effects after work are empirical averages, and benefits after the tail years are ignored.
- The multi-step check leaves out bridges no longer in the file. In its main row it also leaves out bridges with work, and owners tend to work on bridges about to become poor, so the observed poor rate there is biased low; the all-bridges row brackets it.
- The sample portfolio mixes owners from every state and is no owner's network; a real budget belongs to one owner.
- Results cover Coding Guide format data from 2000 to 2025 only.
