# Data

This file is a short version. The full record (page update dates, the notice from the FHWA download page word for word) is completed in the docs PR before release 0.1.0.

## FHWA National Bridge Inventory (NBI)

- Page: https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm
- Files: one zip per year, URL and sha256 pinned in src/bridgeplan/sources.json (years 2000 to 2025, pins retrieved 2026-11-17).
- No license text was found on these pages. This file makes no claim about the license status of the data.
- FHWA says the data may be corrected during the year and should not be used for route clearance.
- The zips are not part of this repo. Get them with `bridgeplan fetch`, which checks each sha256 pin.

## FHWA bridge replacement unit costs 2025

- Page: https://www.fhwa.dot.gov/bridge/nbi/sd2025.cfm, retrieved 2026-11-24.
- File: `src/bridgeplan/data/fhwa_unit_costs_2025.csv` (the "Cost Used For 2025 Estimates" values, NHS and non-NHS, 52 rows), with the source record in `src/bridgeplan/data/fhwa_unit_costs_2025.json`.
- The all rights reserved notice of this repo does not cover the FHWA values. No license text was found on the page, and this file makes no claim about its license status.
- Details, the page sha256 and the checks: [docs/unit_costs.md](docs/unit_costs.md).

## examples/

- What: a 0.25 percent sample of bridges, routine inspections only, in `examples/panel_sample.csv`, with `README.txt` and `manifest.json`.
- Sample rule: a bridge (state code and structure number) is kept when its blake2b hash is below 0.0025 of the hash range (`panel.in_sample`), so the same bridges are kept in every year.
- Fields: state, structure, year, month, rating (lowest applicable rating, ADR 4), culvert flag, year built, year reconstructed, inspection frequency in months, material, length, deck width, approach width, NHS code and the year of the file the row came from.
- Changes bridgeplan made: field selection, hash sampling, one row per bridge and inspection month (later file wins), rows with no usable rating dropped. Counts of each drop are in ADR 11.
- Size cap: 3 MB in total, checked by `build` and `--check`. The real total is not measured yet. `manifest.json` has the sha256 and row count of each file and the url and sha256 of each source zip used.
- Used by: `site/data.json` holds aggregates computed from this sample and from `src/bridgeplan/measured.json` (no bridge ids). They are regression values for the sample, not results for the whole country. Check: `python scripts/make_site_data.py --check`.
- Make it: `bridgeplan fetch`, then `python scripts/make_examples.py build data/raw`. Check it: `python scripts/make_examples.py --check` (no download needed).
