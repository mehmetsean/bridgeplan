# 19. Per-origin start side in the evaluation

Status: Proposed

## Context

ADR 11 builds a per-origin view with `build_panel(raw, sample, max_file_year=T0)`, so a later file cannot change anything built at T0. ADR 18 left the evaluation on the latest-file panel for both sides of a transition. A later file that corrects an old inspection could then change the start rating, the work flag or the start-side fields of a training row.

## Options

- Run the whole evaluation on the panel built for each origin. The test rows need outcomes up to T0 + 3, which that panel does not have. Rejected.
- Rebuild the transitions from two panels by hand in `evaluate`. Puts file logic in the model code. Rejected.
- Keep one latest panel and one early panel per origin, join them on (bridge key, inspection month) and read the start fields from the early side. Chosen, as ADR 11 says.

## Decision

- `panel.start_view(latest, early, origin)` returns a `StartView`: a copy of the latest panel in which every row that the early panel has takes the early values, and a mask `usable`. A row is usable when the early panel has it or its inspection date is after the origin.
- `panel.transitions(latest, rule, view)` reads the start side (rating, culvert, material, year built, Item 91 frequency, deck size, NHS) and the start side of the work flag from the view. The end rating and the end side of the work flag stay with the latest panel, as in ADR 11.
- A pair whose start inspection is dated up to the origin but is not in the early panel is dropped and counted as `start_unseen` in the year of the end inspection. Such a start is not known at the origin. A pair that starts after the origin keeps the latest values, because no fit row can start there (a fit row ends at or before the origin), and a test forecast starts at that inspection.
- `start_view` needs the latest panel sorted by bridge number and inspection month with each pair once, which `build_panel` gives, because it joins by one binary search over the key `bridge * 65536 + year * 12 + month`. It checks this and raises a `ValueError` for an unsorted or repeated key, and for a year * 12 + month below 0 or above 65535 in either panel, since a larger value would spill into the next bridge. Check: `pytest tests/test_per_origin.py`.
- An early row that the latest panel does not have is an error. A later file never removes a valid earlier version (ADR 11), so this means the two panels were built from different files or samples.
- `multistep.check_origin` takes the same view. The start is the last usable inspection up to the origin, with the early rating. The PoF input, the work flag between start and outcome use the view, and the outcome search uses the latest panel.
- `measured.compute(data, settings, early)` takes the early panel of each origin. `bridgeplan evaluate` builds them with `columnar.build_panel(zips, sample, origin)`, one pass per origin. Without `early` (the examples run), the early panel is the rows dated up to the origin (`panel.restrict_dates`). That is exact when each inspection has one version, as in examples/, and it is what the examples cannot say otherwise, because the examples keep only the last file of an inspection.

## Complexity

The join is O(M log M) for M panel rows (one binary search per early row) plus O(B) for the bridge keys. Memory is a copy of the latest panel columns per origin, and the early panel itself. The extra reads are one `build_panel` per origin, as ADR 11 says.

## Limits

- A fit or tuning row still takes its end rating from the latest panel, as ADR 11 says, so a later file that corrects the end inspection, or reports an end inspection dated up to the origin for the first time, can still reach it. Using the early panel for those ends is planned as a follow-up and would also be the stricter reading of the time guard in the spec.
- On real files the early panel is built from files, so the count of `start_unseen` rows is only known after a full run. The examples run cannot show it.
- The tests use hand-built panels and small zip files in which a later file corrects an old inspection. They do not run on the real FHWA files.
