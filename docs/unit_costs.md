# FHWA unit costs

File: `src/bridgeplan/data/fhwa_unit_costs_2025.csv`, with the record of the source in `src/bridgeplan/data/fhwa_unit_costs_2025.json`.

## Source

- Page: "Bridge Replacement Unit Costs 2025" (the page title), https://www.fhwa.dot.gov/bridge/nbi/sd2025.cfm
- Retrieved: 2026-11-24 with curl. The page says "Updated: 06/26/2026".
- sha256 of the page as retrieved: 6001cc4383fdb5352ba4653a80f57e2f47ec5b5d7fadb532219025f96c5515a3 (55,693 bytes). FHWA may change the page, so a later download can differ. The hash is a record only: nothing in the repo or in CI downloads the page or compares against it.
- Columns used: "Cost Used For 2025 Estimates" in the NHS table and in the non-NHS table, in dollars per square foot. The page says the value is the average of the current and the previous two years of submitted unit costs. Rehabilitation cost on the page is 68 percent of replacement cost.
- No license text was found on the page. bridgeplan makes no claim about its license status. The values are FHWA's; the CSV only copies 2 columns.

## What the CSV holds

52 rows: 50 states, District of Columbia and Puerto Rico, in FIPS order. The `fips` column is the first two digits of NBI Item 1. The state name is as the page spells it, with "Of" written as "of".

## Parser script

- `python scripts/make_unit_costs.py check PAGE.html [--csv PATH]` compares the CSV with a saved copy of the page.
- `python scripts/make_unit_costs.py build PAGE.html [--out PATH]` writes the CSV from a saved copy.
- The script needs exactly 52 rows (50 states, District of Columbia, Puerto Rico) in each table.

## Checks

- Checked in CI: `scripts/make_unit_costs.py` turns a saved page into the CSV, and `tests/test_make_unit_costs.py` runs it on a small hand-made page in the same table layout (`tests/fixtures/unit_costs_page.html`, synthetic values) and compares the result with the expected CSV text and with 3 rows of the committed CSV. It also rejects an unknown state, an empty cell, a missing Totals row, tables that list different states, and a cost whose product with the area is more than 3 percent from the page's total cost.
- Not checked in CI: the other 49 rows against the real page. The page is not stored in the repo. To check all 52 rows, save the page and run `python scripts/make_unit_costs.py check PAGE.html`.
- `tests/test_plan_inputs.py` checks that the sidecar's csv_sha256 matches the CSV, that the sidecar row count matches, and a few values by hand (Alabama 246 and 215, Alaska 678 and 857, Puerto Rico 229 and 410).
- Check by hand: `shasum -a 256 src/bridgeplan/data/fhwa_unit_costs_2025.csv`.

## Rows equal to the national figure

On the page, the Totals row shows 393 for NHS and 410 for non-NHS. Delaware (NHS), District of Columbia (both), Hawaii (non-NHS) and Puerto Rico (non-NHS) carry the same numbers in their own rows. No reason is given on the page for these values. Treat those rows as national figures, not state reports.

## Not covered

FIPS codes 60, 66, 69 and 78 have no row. `unit_cost` raises an error for them. Check: `python -c "from bridgeplan.plan_inputs import load_unit_costs; print([f for f in ('60', '66', '69', '78') if f in load_unit_costs().names])"` prints `[]`.
