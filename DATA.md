# Data

bridgeplan uses public FHWA data only. The all rights reserved notice in LICENSE covers bridgeplan's own code and text. It does not cover the FHWA data described here. No license text was found on the FHWA pages named below, and this file makes no claim about the license status of the data.

## FHWA National Bridge Inventory (NBI)

- Name: National Bridge Inventory ASCII files, the all-states zip of each year in the no-delimiter (fixed-width) format.
- Index page: https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm (retrieved 2026-11-17, the page said "Updated: 09/02/2026").
- Yearly pages: https://www.fhwa.dot.gov/bridge/nbi/ascii2000.cfm to https://www.fhwa.dot.gov/bridge/nbi/ascii2025.cfm (retrieved 2026-11-17). The update date printed on each page is in the table below.
- File URLs and sha256: one entry per year in `src/bridgeplan/sources.json`, with the zip size, the unzipped size, the record length and the number of members (pins retrieved 2026-11-17). Check: `bridgeplan fetch` downloads each file and stops when a sha256 differs from its pin.
- Record format page: https://www.fhwa.dot.gov/bridge/nbi/format.cfm (retrieved 2026-11-17). Field positions and units are in [docs/nbi_fields.md](docs/nbi_fields.md).
- The zips are not part of this repo. Years used: 2000 to 2025.

Update date printed on each yearly page when it was retrieved:

| Years | Page said |
|---|---|
| 2000 to 2004, 2006, 2008 | Updated: 08/12/2020 |
| 2005 | Updated: 08/19/2020 |
| 2007, 2009 | Updated: 08/17/2020 |
| 2010 to 2017 | Updated: 03/14/2019 |
| 2018 | Updated: 04/22/2019 |
| 2019 | Updated: 03/30/2020 |
| 2020 | Updated: 03/10/2021 |
| 2021 | Updated: 10/26/2021 |
| 2022 | Updated: 06/28/2022 |
| 2023 | Updated: 06/27/2023 |
| 2024 | Updated: 06/27/2024 |
| 2025 | Updated: 06/20/2025 |

These dates were read once from the pages and are a record only. Nothing in the repo downloads the pages or compares against them.

### Statements on the FHWA pages, as published

From the index page:

> Each dataset is submitted in the spring, and may be corrected or updated throughout the year.

> NBI data should not be used for route clearance purposes. In general, bridges are inspected every 24 months, so clearance data displayed may not be current.

Each download link on the yearly pages goes through the page "NBI ASCII Files: Disclaimer" (https://www.fhwa.dot.gov/bridge/nbi/disclaim.cfm, retrieved 2026-11-17, the page said "Updated: 06/18/2025"). Its text, word for word:

> Title 23 - United States Code
> Section 409 - Discovery and Admission as Evidence of Certain Reports and Surveys
>
> Notwithstanding any other provision of law, reports, surveys, schedules, lists, or data compiled or collected for the purpose of identifying, evaluating, or planning the safety enhancement of potential accident sites, hazardous roadway conditions, or railway-highway crossings, pursuant to Sections 130, 144, and 148 of this title or for the purpose of developing any highway safety construction improvement project which may be implemented utilizing Federal-Aid highway funds shall not be subject to discovery or admitted into evidence in a federal or state court proceeding or considered for other purposes in any action for damages arising from any occurrence at a location mentioned or addressed in such reports, surveys, schedules, lists, or data.

bridgeplan makes no statement about how this notice applies to anyone's use of the data.

### What bridgeplan changes

- Field selection: it reads the items listed in docs/nbi_fields.md by position and ignores the rest of each record.
- Filtering: it keeps records with Item 5A equal to 1 that are long enough to hold those items, and drops records that fail a field check or have no applicable rating. Counts of each drop per year: `python scripts/panel_counts.py data/raw 2000-2025 0.1`.
- Sampling: a bridge (state code and structure number) is kept when its blake2b hash is below the sample rate (`panel.in_sample`), so the same bridges are kept in every year.
- Dedup: one row per bridge and routine inspection month. When an inspection is repeated in several yearly files the latest file wins, per origin year in the evaluation ([ADR 11](docs/adr/0011-panel-dedup-and-transition-rules.md), [ADR 19](docs/adr/0019-per-origin-start-side.md)).
- Derived values: the lowest applicable rating ([ADR 4](docs/adr/0004-lowest-applicable-rating.md)), the gap between inspections in years, the work flag and deck area.

## FHWA bridge replacement unit costs 2025

- Page: https://www.fhwa.dot.gov/bridge/nbi/sd2025.cfm, retrieved 2026-11-24. The page said "Updated: 06/26/2026".
- File: `src/bridgeplan/data/fhwa_unit_costs_2025.csv` (the "Cost Used For 2025 Estimates" values, NHS and non-NHS, 52 rows), with the source record in `src/bridgeplan/data/fhwa_unit_costs_2025.json` (URL, retrieval date, page sha256 and CSV sha256).
- The all rights reserved notice of this repo does not cover the FHWA values. No license text was found on the page, and this file makes no claim about its license status.
- What bridgeplan changes: it copies 2 columns for 52 rows and adds the FIPS code of each state.
- Details, the page sha256 and the checks: [docs/unit_costs.md](docs/unit_costs.md).

## examples/

- What: a 0.25 percent sample of bridges from the NBI files above, routine inspections only, in `examples/panel_sample.csv`, with `README.txt` and `manifest.json`. These are real public NBI records, not synthetic data.
- Sample rule: a bridge (state code and structure number) is kept when its blake2b hash is below 0.0025 of the hash range (`panel.in_sample`), so the same bridges are kept in every year.
- Fields: state, structure, year, month, rating (lowest applicable rating, ADR 4), culvert flag, year built, year reconstructed, inspection frequency in months, material, length, deck width, approach width, NHS code and the year of the file the row came from.
- Changes bridgeplan made: field selection, hash sampling, one row per bridge and inspection month (later file wins), rows with no usable rating dropped.
- Size: `manifest.json` has the bytes, sha256 and row count of each file and the url and sha256 of each source zip used. The total is capped at 3 MB, checked by `build` and `--check`.
- Used by: `src/bridgeplan/measured.json` (the `ci` block) and `site/data.json` hold aggregates computed from this sample (no bridge ids). They are regression values for the sample, not results for the whole country. Checks: `python scripts/make_measured.py --check` and `python scripts/make_site_data.py --check`.
- Make it: `bridgeplan fetch`, then `python scripts/make_examples.py build data/raw`. Check it: `python scripts/make_examples.py --check` (no download needed).

## Numbers made from the full files

- `src/bridgeplan/measured.json` (the `full` block) holds aggregates from a run on the 26 yearly files: scores, counts, plan totals, the sha256 of each input zip and a record of the run. It holds no bridge ids. Check: `bridgeplan reproduce --raw data/raw` after `bridgeplan fetch`.
- The README tables are made from that block. Check: `python scripts/reproduce_readme.py --check`.
