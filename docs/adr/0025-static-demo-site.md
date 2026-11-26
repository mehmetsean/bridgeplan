# 25. Static demo site

Status: Accepted

## Context

ADR 8 chose a precomputed demo for v0.1 and ADR 9 limits public pages to aggregates. The demo has to show the forecast scores, the reliability of the poor-condition forecast, the pooled matrix and the plans for the five budget levels, load nothing from other hosts and stay checkable by a reader who runs one script.

## Options

- Run the models and the solver in the browser with Pyodide and highspy. A visitor could change inputs, but the page is large, loads a runtime and needs far more testing. Rejected for v0.1 and planned for v0.2 (ADR 8).
- A page built by a framework with a build step. It adds a dependency tree and a build to maintain for two sections of tables and charts. Rejected.
- Plain HTML, one stylesheet and one script that reads one JSON file, drawn with hand-written SVG. No build step and no runtime dependency. Chosen.
- Charts from a charting library. It adds a third-party script to the page. Rejected: the two chart types needed are a line chart and a scatter plot.

## Decision

- `scripts/make_site_data.py` writes `site/data.json` from committed inputs only: `src/bridgeplan/measured.json` for the forecast scores and a run of the package on `examples/`. The run fits the pooled and cohort chains, bins the multi-step P(poor) forecasts of origins 2016 and 2019 into 10 groups of equal size, and plans each of the five budget levels for the five methods through `plan_run.analyse`.
- The plan step uses fixed EM steps (500) and a MILP gap of 2 percent with a limit of 120 seconds. A run of the default gap of 0.0001 on the examples panel is documented in docs/benchmark.md to stop at the time limit, and the objective of such a run depends on the machine. With a gap of 2 percent every level finished with status optimal inside the gap on the machine that made the file. The gap is shown on the page. A plan inside the gap can equal the greedy plan, and the page says so.
- `--check` recomputes the data and compares it with the committed file: floats within 1e-6 (relative above 1), text, counts and booleans exact. The file records the highspy version, because a different solver version can return another plan inside the gap; constraints.txt pins that version. A mismatch exits 1 with the paths that differ. One difference is tolerated: the 120 second limit depends on machine speed, so a slower machine can end a level with status time_limit where the file records optimal. For such a level `--check` requires the new objective within 2 percent of the recorded one and not above the recorded dual bound, and a finite new dual bound at least the recorded objective. It then prints a note on stderr and skips the status, gap, ladder step, heuristic flag, objective, dual bound and MILP row of that level; the option counts are still compared. Any other status change fails, and so does a run where every level ends at the time limit. Anything else that differs still fails.
- The file holds aggregates only. `tests/test_make_site_data.py` and `tests/test_site.py` scan the file and the page for the structure numbers of `examples/panel_sample.csv`.
- `PlanMetrics` gained the poor share for each plan year, and `multistep.scored` was split out of `check_origin`, so the script reads the numbers from the same code the package uses.
- The page is `index.html`, `style.css` and `app.js`. The Content-Security-Policy is a meta tag with `default-src 'none'`, `connect-src 'self'`, `img-src 'self' data:`, `style-src 'self'` and `script-src 'self'`. The script writes text with `textContent` and builds SVG with `createElementNS`; it has no inline style, no cookie and no storage. Charts are drawn from the data, and the same numbers are in tables. Lines differ by dash pattern as well as color.
- `tools/browser-check/check.mjs` takes a URL and uses Playwright and axe-core at the sizes 1366 by 900 and 390 by 844. It prints console errors, requests to other hosts, cookie count, horizontal overflow, axe violations, whether each select changes its chart for every option and shows the expected text from `data.json`, and whether Tab reaches every select and scroll box, then `RESULT: PASS` or `RESULT: FAIL`. The CI `browser` job serves `site/` with `python -m http.server` on a free local port.

## Consequences

- The demo numbers are regression values for the 0.25 percent sample. The page and the file say so. They do not describe the whole country.
- A change to the models, the options, the solver version or the unit costs can change `site/data.json`. The `--check` step fails until the file is rebuilt with `python scripts/make_site_data.py build` and the diff is reviewed.
- Visitors cannot change inputs. In-browser re-planning is planned for v0.2.
- `scripts/make_site_data.py` is inside the 100 percent coverage gate; the other files in `scripts/` are not.
- The browser check needs Node and a Chromium install. They are development tools only; the page and the package do not use them.

## Check

`python scripts/make_site_data.py --check`, then `pytest tests/test_make_site_data.py tests/test_site.py`, then serve `site/` and run `node tools/browser-check/check.mjs <url>` after `npm ci` in that folder.
