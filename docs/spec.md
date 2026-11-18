# bridgeplan spec (v0.1, with the v0.2 plan)

Repository, package, import and CLI name: bridgeplan (backlog item P1, working name capplan). Built only from public data and public literature; nothing from any employer.

## Problem
A bridge owner with a fixed yearly budget has to choose which bridges to repair or replace, and when. A common rule is worst-first: fund the lowest-rated bridges first. It ignores how fast each bridge is likely to decline, how much traffic depends on it and what the work costs. Markov chains on condition ratings are the classic deterioration model (for example Morcous, Lounis and Mirza, Journal of Bridge Engineering 8(6), 2003), and newer work uses machine learning, but published comparisons are hard to check. The FHWA InfoBridge summary "Condition Rating Forecast of Bridge Components, Machine Learning Models" (Liu, Nehme and Lu) splits bridges at random into training and test sets and leaves out every bridge whose rating ever went up, so its test numbers do not show how well future years are forecast.
bridgeplan builds a bridge-by-inspection panel from the public FHWA National Bridge Inventory (NBI) yearly files, scores Markov chains, gradient boosting and a persistence baseline on forward-in-time holdout years, turns the forecasts into risk, and picks a budget-limited 10-year candidate work plan with a MILP in HiGHS, compared with worst-first and a greedy ratio rule on the same inputs. Every README number will be recomputed by a script in the repo.

## User and buyer
- Analysts at county, city and small state-district road departments, and the planning consultants who prepare bridge programs for them. Not state DOTs that already run a bridge management system.
- Data and decision science readers who want a tested example of panel data cleaning, forward-in-time evaluation, calibration and budget optimization on real public data.
- Money path: paid setup for a consultancy or owner (run on their NBI subset or inventory export on their own machine, set unit costs, consequence weights and budgets, deliver the analysis), a paid commercial license for firms that use it in paid work, and paid support.

## MVP (v0.1)
Python 3.11+. CLI: `bridgeplan fetch --years 2000-2025 --out data/raw`, `bridgeplan build data/raw --sample 0.10 --out data/panel.npz`, `bridgeplan evaluate data/panel.npz --out eval/`, `bridgeplan plan data/panel.npz --budget-level 1.0 --out plan/`, `bridgeplan reproduce` (all of the above with the README settings).

Data. NBI Coding Guide years 2000 to 2025, one all-states fixed-width zip per year, as a single file or one member per state (about 52 MB; 623,218 highway bridges in 2024 per the FHWA download page). Earlier years stay out until PR 3 checks their units and layout. 2026 and later use the new SNBI format and come in a later version. Fields are read by position from the FHWA record format page; code meanings come from the 1995 Coding Guide (FHWA-PD-96-001) and are recorded with page numbers in docs/nbi_fields.md.

| Use | NBI items |
|---|---|
| Key and filter | 1 state, 8 structure number, 5A record type, 112 NBIS length |
| Condition | 58 deck, 59 superstructure, 60 substructure, 62 culvert (0 to 9, or N) |
| Timing and work | 90 date of last routine inspection (MMYY), 91 designated frequency, 27 year built, 106 year reconstructed (0000 if never) |
| Consequence and cost | 29 ADT, 30 ADT year, 109 truck percent of ADT, 19 detour km (000 ground bypass, 001 twin bridge, 199 means 199 km or more), 49 length, 52 deck width, 32 approach width, 104 NHS |
| Model features | 43A material, 43B design, 107 deck type, 108A wearing surface, 26 functional class, 22 owner, 113 scour critical |

- State: the lowest applicable rating, using the rule in 23 CFR 490.409: lowest of 58, 59 and 60 for bridges, 62 for culverts. Poor means 4 or less, good 7 or more. Records with no applicable rating are dropped and counted.
- Panel: one row per bridge (state plus structure number) and routine inspection. A two-digit inspection year resolves to the latest year at or before the file year. An inspection repeated in later files is kept once; if its ratings differ, the latest file wins and the conflict is counted. Bridges are sampled by a stable hash of the key (default 10 percent, about 62,000 bridges; `--sample 1.0` for all).
- Transitions: consecutive inspections of one bridge, gap rounded to whole years, 1 to 4 kept, others dropped and counted. A transition is flagged as work, and left out of fitting and scoring, when Item 27 or Item 106 changed or the rating rose by 2 or more. Rises of 1 stay in as rating noise. Counts per split are printed.

Deterioration models. Each gives a probability for every next rating 0 to 9, and all get the same 1e-6 floor before renormalizing.
1. Persistence baseline: 1 - e_g on the current rating, e_g split between one step down and one step up in the training ratio (all to the one neighbor at 0 and 9); e_g is the share of training transitions with gap g that changed.
2. Pooled yearly chain: one 10 x 10 yearly matrix P fitted by EM across gaps, where a g-year transition from i to j has likelihood (P^g)[i, j]. The E-step spreads each g-year count over the unseen yearly paths. Counts are aggregated first, so an EM step does not grow with the number of transitions. Rows with no data stay put and are flagged.
3. Cohort chain: one P per cohort (5 material groups from 43A, bridge or culvert, age bands 0 to 19, 20 to 39, 40 to 59 and 60+, so 40 cohorts), shrunk toward the pooled P with prior weight kappa tuned on validation years. The age band moves as a bridge ages, so forecasts follow age.
4. Gradient boosting: scikit-learn HistGradientBoostingClassifier with 10 classes. Features are known at the start inspection (ratings, previous change, age, years since reconstruction, the feature items above, log ADT, state code as a stand-in for climate), plus the gap to the next inspection, which every model uses. Early stopping uses the inner validation years through X_val, never a random split. An ablation with only the cohort fields, current rating and gap shows how much comes from the learner and how much from the extra fields.

Risk. PoF(i, t) is the probability that bridge i is poor in plan year t under the cohort chain, starting from its last inspection. "Failure" here means poor condition as defined above, not collapse, closure or posting; `--poor-at 3` gives a stricter event. CoF(i) has two modes. user_cost = ADT x detour km (floor L_min for codes 000 and 001) x cost per vehicle-km (car and truck mix from Item 109) x D, the assumed days per year of restricted use while poor. deck_area = Item 49 length x Item 52 width (Item 32 for culverts as 23 CFR 490.409 describes), which matches the deck-area-weighted measure in that rule. Risk(i) is the sum over the 10 plan years and H tail years of PoF(i, t) x CoF(i), with no discounting in v0.1. Vehicle costs, D, L_min and H are assumptions in assumptions.json, each with a source note, printed in every output. Multiplying every CoF by one constant only rescales benefits, so D changes the dollar figures but not which options win; the car to truck cost ratio and L_min do change rankings. The plan uses chains refit on every transition through 2025.

Actions and costs. Rehabilitate or replace, at most one action per bridge in the horizon. Cost = deck area x the state "cost used" from FHWA's Bridge Replacement Unit Costs 2025 page (USD per square foot, NHS or non-NHS by Item 104). Rehabilitation is 68 percent of it, the ratio FHWA uses on the same page. Applying a state average to one bridge is an assumption, and outputs say so. After replacement the rating follows the empirical first rating of bridges whose Item 27 changed; after rehabilitation, the empirical rating after an Item 106 change. Both come from training years with counts printed, and fall back to fixed ratings 9 and 7 below 500 cases.

Plan. The plan runs on the sampled bridges in the 2025 file: a national sample portfolio, not any owner's network (`--state` limits it to one state). Options (i, a, t) have cost c and benefit b = Risk(i, do nothing) - Risk(i, action a in year t); options with b <= 0 are dropped. Budgets B_t are in constant dollars, at levels 0.25, 0.5, 1, 1.5 and 2 times B0, the cost of replacing every bridge whose last rating is poor, spread over 10 years.
- MILP (highspy): maximize the sum of b x; per bridge, the sum of x over actions and years <= 1; per year, the sum of c x <= B_t; x binary. Optional carryover: a slack s_t >= 0 per year with spend_t + s_t = B_t + s_(t-1). Time limit 300 s, relative gap 1e-4, one thread, fixed seed. Reports status, objective, dual bound, gap, nodes and time.
- Worst-first, the practice baseline: each year, untreated bridges sorted by most likely rating under do nothing (lowest first, ties by CoF, then key); 4 or less gets replacement, 5 or 6 rehabilitation, 7 or more nothing; funded if it fits the money left that year. Its picks are scored with the same benefit function, including picks the MILP menu dropped.
- Greedy ratio, same option menu as the MILP: options by b / c, highest first; taken if the bridge is untreated and the year has room.
- LP relaxation bound, and the number of bridges with fractional values in it.
Plan metrics for do nothing and each method: risk reduced, risk reduced per dollar, spend per year, bridges treated, expected share of deck area in poor condition in year 10 and averaged over the horizon.

Outputs: metrics.csv, calibration.csv, plan.csv (bridge key, action, year, cost, benefit), analysis.md and analysis.html with every assumption, and README.txt with the notice and disclaimer. CSV cells starting with =, +, - or @ are escaped.

## Design
Constraints: public data only; nothing after an origin year may reach a model fitted at that origin; runs on a laptop; a short runtime dependency list; every output can be recomputed by a reader.
- Transition unit. Yearly file to yearly file mixes real changes with rows repeated between biennial inspections. Biennial inspection pairs only would drop annual and 4-year gaps. Chosen: all inspection pairs with one yearly chain fitted by EM across gaps, which also gives the yearly steps the plan needs. EM finds a local maximum and a 2-year matrix can have more than one yearly root, so EM starts from the 1-year count estimate.
- Deterioration. A Markov chain has few parameters, forecasts many years by matrix powers and is easy to inspect, but sees bridge detail only through cohorts. Survival models of time in state handle age but need censoring work (later). Gradient boosting uses every field but forecasts one step unless iterated. Chosen: the cohort chain drives the plan; gradient boosting is the challenger on one-step forecasts; driving the plan with it is v0.2.
- Planning. Worst-first is the practice baseline. Greedy ratio is fast and should come close when single projects are small next to a year's budget (see the LP note below). The MILP is exact under the model and takes side constraints such as carryover. A state-tracking model that allows several actions per bridge is larger and moves to v0.2. A basic optimal LP solution has at most T fractional bridges: there are n + T basic variables, every bridge needs one and every fractional bridge needs two. So the LP bound is close; the benchmark prints the count.
- Solver. highspy is the official HiGHS binding (MIT), needs only numpy, reports the dual bound and gap, and is on the Pyodide package list (checked 2026-11-17), so v0.2 can run the same plan module in the browser. scipy.optimize.milp also wraps HiGHS but puts scipy in the plan path; OR-Tools CP-SAT needs integer coefficients; highs-js would need the model rebuilt in JavaScript as LP text.
- Files and ETL. Fixed-width files, because the FHWA format page defines one set of positions; the delimited files' headers were not checked across years. numpy arrays and a compressed .npz cache: pandas, polars or DuckDB would shorten the ETL but add install weight, and the work is a projection, one sort and a self-join on sorted keys.

Runtime dependencies: numpy (arrays, EM, forecasts, option tables; highspy needs it too) and highspy (the MILP). Optional extra `ml`: scikit-learn, for gradient boosting only; it brings scipy, joblib and threadpoolctl. Download, zip reading, hashing and CSV use the standard library.

Modules: types (frozen dataclasses), nbi (field table, record parser, per-year checks), fetch (sources.json, download, hash check, zip guard), panel (dedup, state, transitions, work flags, sampling, cache), markov, gbm (the only module that imports scikit-learn), evaluate (the only module that splits by time and reads outcomes after an origin), risk (PoF, CoF, unit costs, assumptions), plan (options, MILP, baselines, metrics; the only module that imports highspy), report, cli. plan never imports gbm or evaluate; nbi and panel import no model code.
```python
def fetch(years: Sequence[int], out: Path, sources: Sources | None = None) -> list[FetchedFile]: ...
def build_panel(raw: Mapping[int, Path], sample: float = 0.10) -> Panel: ...
def transitions(panel: Panel, max_gap: int = 4) -> Transitions: ...
class Forecaster(Protocol):
    def predict_proba(self, tr: Transitions) -> FloatArray: ...  # shape (m, 10), rows sum to 1
def fit_markov(tr: Transitions, cohorts: CohortSpec | None = None, kappa: float = 0.0) -> MarkovModel: ...
def fit_gbm(train: Transitions, val: Transitions, params: GbmParams) -> GbmModel: ...
def evaluate(panel: Panel, plan: EvalPlan) -> EvalReport: ...
def pof(model: MarkovModel, bridges: BridgeTable, years: int, poor_at: int = 4) -> FloatArray: ...  # (n, years)
def consequence(bridges: BridgeTable, mode: Literal["user_cost", "deck_area"], a: Assumptions) -> FloatArray: ...
def build_options(bridges: BridgeTable, model: MarkovModel, a: Assumptions, horizon: int = 10) -> Options: ...
def solve_milp(opts: Options, budgets: Sequence[float], s: SolveSettings) -> PlanResult: ...
def worst_first(opts: Options, budgets: Sequence[float]) -> PlanResult: ...
def greedy_ratio(opts: Options, budgets: Sequence[float]) -> PlanResult: ...
def write_analysis(out: Path, result: AnalysisResult) -> None: ...
```

Complexity (R raw records, m transitions, S = 10 states, G = 4 gaps, C cohorts, I EM iterations, f features, K = 10 classes, J boosting iterations, L leaves, b bins, n plan bridges, A = 2 actions, T = 10 years, H tail years, N = n A T options, B bootstrap draws):
- Parsing O(R); dedup and pairing by one sort, O(R log R).
- EM: counting O(m); one iteration O(G^2 S^3) per cohort, so O(C I G^2 S^3) in total, independent of m.
- Gradient boosting: binning O(m f log b); training O(J K (m f + L f b)); prediction O(m J K depth).
- Forecasts and option benefits: O(n (T + H) S^2) for do nothing and O(N (T + H) S^2) for options, as batched matrix-vector products.
- MILP: N binaries (fewer after pruning), plus T continuous with carryover; n + T rows; 2N nonzeros (plus 2T). At the 10 percent sample, about 62,000 x 2 x 10 = 1.24 million binaries. It is a multiple-choice knapsack with T budget rows, NP-hard in general.
- Worst-first O(T n log n); greedy O(N log N); bootstrap O(B n) on per-bridge sums.

## Evaluation design
- Rolling origins T0 = 2016, 2019 and 2022. Fit on transitions whose later inspection is in or before T0. kappa, the boosting iterations and a small boosting grid are tuned on an inner split (fit through T0 - 2, validate on T0 - 1 and T0), then the model is refit through T0. Test on transitions whose later inspection falls in T0 + 1 to T0 + 3, giving windows 2017 to 2019, 2020 to 2022 and 2023 to 2025. A start rating before T0 is allowed; an outcome after T0 is not. The README headline uses 2023 to 2025; every window is shown.
- One-step metrics per model and window: log loss, ranked probability score (suited to ordered ratings), multi-class Brier score, mean absolute error of the expected rating, accuracy of the most likely rating, and within-one accuracy. Calibration: reliability tables (10 equal-count bins) and expected calibration error for P(poor at next inspection) among bridges not poor at the start, and for P(any drop). Breakdowns by current rating and gap. Persistence will likely be hard to beat on accuracy because most ratings do not change between inspections; the probability scores are where models should differ. The README reports what is measured either way.
- Multi-step check of the PoF that feeds the plan (chains and persistence), for origins 2016 and 2019 only, since 2022 + 4 is past the data: bridges not poor at their last inspection in T0 - 1 or T0 and with no work flag through T0 + 4. Predicted P(poor at the last inspection in T0 + 3 to T0 + 4) against what happened: Brier score, calibration in the large, AUC, and the share of bridges that became poor found in the top 10 percent by PoF and by current rating.
- Intervals: cluster bootstrap over bridges (Poisson weights, 1,000 draws, fixed seed), percentile 95 percent, for each metric and for paired differences against persistence and against the pooled chain.
- Plan intervals: 200 refits of the cohort chain on bridges resampled from the training data. Each fixed plan's risk reduced and year-10 poor deck area share are recomputed under every refit, giving intervals for each method and for MILP minus greedy and MILP minus worst-first.
- src/bridgeplan/measured.json holds the full run and a CI block computed on examples/. scripts/make_measured.py --check recomputes the CI block in CI: within 1e-9 for chain and plan values, within 1e-6 for boosting run on one thread. The full run is rebuilt before each release, and scripts/reproduce_readme.py regenerates every README number from a local full run.

## Benchmark
benchmarks/bench_plan.py: hash samples of 0.1, 1, 5 and 10 percent of bridges (about 620 to 62,000), 10 years, 2 actions, budget levels 0.5, 1 and 2. It prints option count, build time, MILP status, time, gap, LP bound and fractional bridges; worst-first and greedy time and objective; MILP to greedy and MILP to worst-first ratios; year-10 poor deck area share. A small-owner case (200 bridges, level 0.5) shows what happens when single replacements are large next to a year's budget. Median of 3 runs below 5,000 bridges; machine, Python and library versions printed; results in docs/benchmark.md. benchmarks/bench_models.py: fit and predict time per model on the largest training window, and EM iterations. CI runs a quick form on examples/ with no time limits and asserts MILP >= max(greedy, worst-first) within the gap tolerance.

## Non-goals
- Not an inspection, safety assessment, load rating or engineering assessment of any bridge.
- No element-level condition states, SNBI years, transit or other asset data, network effects between bridges, project bundling, closure scheduling or preservation actions for good bridges in v0.1.
- No server, accounts, upload or tracking. No code copied from research repositories.

## Version plan
- v0.2: in-browser re-plan with Pyodide and highspy on the sample, with a budget slider; a "your CSV" mode for any rated asset list (id, rating, age, cost, consequence) that never leaves the page, with a synthetic sample (synthbiz asset tables if they exist by then); chains per component (deck, superstructure, substructure, culvert); boosting-implied transition matrices driving the plan; Monte Carlo condition paths for risk distributions; several actions per bridge with a state-tracking MILP; NBI Items 94 and 96 cost estimates compared with the unit cost method.
- v0.3: SNBI years through the FHWA data crosswalk with a schema break flag; a continuous-time chain.

## Demo plan
- Static GitHub Pages site in site/, built from precomputed JSON by scripts/make_site_data.py. v0.1 runs no solver in the browser: the page shows the numbers the scripts reproduce and stays small.
- Forecasts page: metrics per model and window with intervals; the reliability chart for P(poor) as hand-written inline SVG with the same numbers in a table; the pooled yearly matrix as a table with a value in every cell (color only as an extra).
- Plans page: pick one of the 5 budget levels; spend per year and expected poor deck area share over 10 years for do nothing, worst-first, greedy and MILP (SVG plus a table), risk reduced per dollar with intervals, and the assumptions. Aggregates only: no list of named bridges in the demo or README, so nothing reads as a verdict on one bridge.
- The page loads no user data, makes no requests to other hosts (CSP connect-src 'self', checked by the browser test), sets no cookies and has no tracking. Design tokens from the synthbiz demo stylesheet. Keyboard use, a label on every control, status in text and not color alone, wide tables scroll in their own box. tools/browser-check/check.mjs must print RESULT: PASS at desktop and phone sizes.

## Test plan
- Unit: field slicing on hand-built records in the NBI layout (marked synthetic), N handling, MMYY resolution, Item 19 codes 000, 001 and 199, the culvert width fallback, the lowest-rating rule, dedup and conflicts, work flags, gap rounding, hash sampling stability, metrics against hand-computed values, unit cost lookup.
- Property (hypothesis): the EM objective never decreases; fitted rows are non-negative and sum to 1; with only 1-year gaps EM equals the count estimate; data simulated from a known P with mixed gaps recovers P within a tolerance set by the sample size; kappa = 0 gives the cohort estimate and a very large kappa the pooled one; forecast rows sum to 1; with no upward moves PoF never falls over time; log loss and RPS are 0 for a perfect forecast and RPS is half the Brier score with 2 classes; on random tiny instances (up to 6 bridges, 3 years, 2 actions) the MILP equals brute force, is at least greedy and worst-first, and is at most the LP bound; fractional bridges in a basic LP solution are at most T; every plan meets each budget with at most one action per bridge; with carryover, spend through any year never exceeds budget through that year; scaling every CoF by c > 0 scales the objective by c and keeps the plan when the optimum is unique; bootstrap lower <= upper.
- Time guard: for every origin, no training or tuning row has an outcome after its cutoff, and every test outcome is after T0.
- Boundaries: plan imports neither gbm, evaluate nor scikit-learn; fetch, build and plan run without the ml extra.
- Regression: golden metrics and plan for examples/; every fixed bug adds a case.
- Input limits: a hash mismatch, zip members with paths or over the size cap, short records, non-ASCII bytes, a year that fails the field checks, too many options (default cap 5 million) and negative budgets each give a clear error.
- CI: ruff, mypy --strict, pytest on Python 3.11 and newer versions that have highspy and scikit-learn wheels, at least 90 percent line coverage on src/bridgeplan, make_measured.py --check, and the browser test in its own job. CI never downloads NBI files.

## Data
- No raw NBI file is committed. src/bridgeplan/sources.json pins each year's file URL and sha256. fetch downloads only those URLs over HTTPS, one at a time, and stops on a hash mismatch. FHWA may correct files during the year, so a mismatch is reported with the new hash, and the pin changes only in a reviewed PR with a CHANGELOG line. Zip members are read in memory; member names with paths and oversized members are refused; nothing downloaded is ever run.
- examples/: a 0.25 percent hash sample of bridges, routine inspections only, the fields the models use, under 3 MB, with the outputs made from it.
- src/bridgeplan/data/fhwa_unit_costs_2025.csv: the state "cost used" values from FHWA's Bridge Replacement Unit Costs 2025 page.
- DATA.md records, for each source: name, page and file URLs, retrieval date, sha256 and the page's update date; the statements exactly as published (the NBI pages say data may be corrected during the year and should not be used for route clearance; the 23 U.S.C. 409 notice on the NBI download page is copied word for word); and the plain fact that no license text was found on these pages. It makes no claim about the data's license status and lists what bridgeplan changes (field selection, sampling, dedup).

## PR sequence (v0.1)
One feature per PR, commits under about 800 lines except generated data.
1. spec: this file.
2. scaffold: LICENSE, stub README, pyproject (numpy, highspy, extra ml), types, CLI stub, CI, Dependabot, CodeQL, .gitignore for data/ with override lines so CSV files in examples/ and src/bridgeplan/data/ are committed, ADRs (public data and no single state by default, years 2000 to 2025, lowest-rating state, EM yearly chain, time-based splits, MILP over option columns, precomputed v0.1 demo, aggregates only in public pages).
3. NBI reader and fetch: field table, docs/nbi_fields.md, per-year checks, sources.json pins, zip guard, fixtures; `fetch`.
4. panel: dedup, transitions, work flags, sampling, cache, the examples/ sample; `build`.
5. Markov models: persistence, pooled EM chain, cohort chain, forecasts, empirical action effects.
6. evaluation: rolling origins, time guard, metrics, calibration, bootstrap, multi-step check, measured.json, make_measured.py; `evaluate`.
7. gradient boosting: features, forward early stopping, ablation, model benchmark.
8. risk: PoF, CoF modes, unit cost table, assumptions.json.
9. plan: options, MILP, baselines, LP bound, carryover, plan metrics, plan intervals, plan benchmark, docs/benchmark.md; `plan`. May split into 9a (solver and baselines) and 9b (intervals and benchmark).
10. demo: site/, make_site_data.py, browser test, its ADR.
11. docs and release: README, DATA.md, THIRD_PARTY_NOTICES.md, SECURITY.md, CHANGELOG.md, issue templates, screenshots, reproduce_readme.py, `reproduce`; release v0.1.0.

## License
- All rights reserved. LICENSE is an exact copy of the project license template with the year the repo is created. README License section: "All rights reserved. You may view the code and run it to evaluate it. Commercial use needs a paid license from Mehmet Tuzunkan: https://www.linkedin.com/in/mstuzunkan". The same notice goes in README.txt in every output folder and in examples/, in the analysis files and in the demo footer. Those files also carry the FHWA source note; the notice covers bridgeplan's own work, not FHWA's data.
- Package metadata: license = "LicenseRef-Proprietary", license-files = ["LICENSE"], no OSI classifiers. Outside code contributions are not accepted; bug reports by issue are fine. No CONTRIBUTING.md.
- Third-party parts keep their own licenses, listed in THIRD_PARTY_NOTICES.md: numpy, highspy and HiGHS, scikit-learn and the packages it brings; pytest, hypothesis, ruff, mypy and Playwright as dev tools. Data sources and their terms as published are in DATA.md.

## Liability notes
- Every analysis file, every plan output folder and the demo footer say: "Decision support only, not engineering, legal or financial advice. Not a bridge inspection, safety assessment or load rating. No guarantee of compliance with any rule or of any result. Condition ratings are inspector judgments from visual inspections. Forecasts are statistical, will be wrong for many single bridges, and rest on the assumptions shown. Do not use for route clearance."
- Output is called an analysis and a candidate work plan. Public pages show aggregates only. The CLI writes per-bridge rows only to the user's own output folder, next to the disclaimer.
- No affiliation with or endorsement from FHWA, USDOT or any state or local agency, and no claim that any agency uses bridgeplan. DATA.md quotes the 23 U.S.C. 409 notice from the FHWA download page; bridgeplan makes no statement about how it applies to anyone's use.
- Public data only, nothing from any employer. Unit costs and consequence values are labeled assumptions everywhere they appear.

## Limits
- Ratings are visual judgments; practice differs by state and inspector, and a new inspector can move a rating.
- The lowest rating is not exactly Markov. Age-band cohorts help but do not fix that.
- Work detection relies on Items 27 and 106. The Coding Guide leaves overlays, painting, emergency repairs and some retrofits out of Item 106, so some repairs stay in as unflagged rises. A renumbered bridge looks like a new bridge.
- Inspection timing is treated as unrelated to the outcome; only routine inspection dates are used.
- PoF is the chance of poor condition, not of collapse, closure or posting. ADT can be years old (Item 30); detour lengths are whole km and stop at 199.
- Unit costs are state averages for replacing poor bridges, and one project can cost far more or less. Rehabilitation at 68 percent is FHWA's estimating ratio, not a measured cost.
- One action per bridge in 10 years, no preservation work, effects after work are empirical averages, and benefits after the tail years are ignored.
- The multi-step check leaves out bridges with work. Owners tend to work on bridges about to become poor, so the observed poor rate in that check is biased low.
- The sample portfolio mixes owners from every state and is no owner's network; a real budget belongs to one owner.
- Results cover Coding Guide data from 2000 to 2025 only.
