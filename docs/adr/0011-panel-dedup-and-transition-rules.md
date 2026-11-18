# 11. Panel dedup and transition rules

Status: Accepted

## Context

The spec fixes the panel (one row per bridge and routine inspection), dedup per origin, gap buckets and work flags. It leaves some details open: how a per-origin view is built, which version of a repeated inspection is counted as a correction, how a culvert is told from a bridge, and where sampling happens.

## Decision

- Per-origin view. `build_panel(raw, sample, max_file_year=T0)` never opens a file after T0. Rows are deduplicated with one dict keyed by (state, structure, inspection month); a later file replaces an earlier one. So a later correction cannot reach anything built at T0, by construction. For a test transition, PR 6 builds the outcome side from `build_panel(raw, sample)` (latest file) and the start side from `build_panel(raw, sample, max_file_year=T0)`, and joins the two with `Panel.lookup()` on (bridge key, inspection month).
- Counts per year, as reasons. In the file that is read: records, not_highway (Item 5A other than 1, checked first), too_short (under 374 characters), not_sampled, one reason per failed field check, no_rating, duplicate_in_file (the same inspection twice in one file; the later record wins). After a merge: superseded, counted in the year of the replaced file, and correction, counted in the year of the replacing file when the lowest rating differs. Information only: read (rows that passed) and off_length_read (read rows whose length is not the year's length). Transition counts are per year of the end inspection: pairs, gap_dropped, gap_ok, from_zero_leaving, work_flagged.
- Sampling is after the Item 5A and length filters and before the field checks, so the per-year counts describe the sample. The hash is blake2b with an 8 byte digest of "state|structure", a bridge is kept when the digest is below rate times 2^64. A smaller rate keeps a subset of a larger rate, and 1.0 keeps all.
- Culvert. A record with a numeric Item 62 is a culvert and its state is Item 62. Otherwise the state is the lowest numeric value among Items 58, 59 and 60, and an N is not applicable. All N gives no_rating.
- Two-digit year. The latest year at or before the file year with those last two digits. A date in the file year that is later than the file's own data (a typo) resolves to the previous century and then falls out of the gap rule.
- Gap. 6 to 17 months is 1 year, up to 53 months is 4, others are dropped and counted. Pairs are consecutive rows of one bridge in the deduplicated panel.
- Work flag. Item 27 or Item 106 changed between the two inspections, or the rating rose by 2 or more (`main`). Sensitivity rules: `any_rise` (rise of 1 or more) and `items_only`. Flagged transitions stay in the arrays with `work` set, so the consumer picks the mask. Transitions that start at rating 0 and end above it stay too; `Transitions.leaves_zero` marks them and they are counted, and the EM step drops them.
- Start-side fields of a transition (culvert, material, Item 27, Item 91) come from the start inspection row.

## Complexity

Reading is O(R) for R records, dedup is O(M) for M kept rows, the final sort is O(M log M) and transitions are O(M) with array operations. Memory is O(M), so about 600,000 bridges times 26 years at `--sample 1.0` is the large case; the default 10 percent sample is small.

## Consequences

Per-origin dedup is correct by construction and needs one read of the files up to T0, once per origin. Counts can be printed per year for any run (`scripts/panel_counts.py`). A rating correction that arrives together with a new inspection date is not seen as a correction, because Item 90 differs.
