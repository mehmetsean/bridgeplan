# 11. Panel dedup and transition rules

Status: Accepted

## Context

The spec fixes the panel (one row per bridge and routine inspection), dedup per origin, gap buckets and work flags. It leaves some details open: how a per-origin view is built, which version of a repeated inspection is counted as a correction, how a culvert is told from a bridge, and where sampling happens.

## Decision

- Per-origin view. `build_panel(raw, sample, max_file_year=T0)` never opens a file after T0. Rows are deduplicated with one dict keyed by (state, structure, inspection month); a later file replaces an earlier one. So a later correction cannot reach anything built at T0. `tests/test_panel_properties.py` checks this with a hypothesis property (`test_later_file_never_changes_earlier_origin`). For a test transition, the evaluation takes the outcome side from `build_panel(raw, sample)` (latest file) and the start side from `build_panel(raw, sample, max_file_year=T0)`, and joins the two with `panel.start_view` on (bridge key, inspection month) ([ADR 19](0019-per-origin-start-side.md)).
- Counts per year, as reasons. In the file that is read: records, not_highway (Item 5A other than 1, checked first), too_short (under 374 characters), not_sampled, one reason per failed field check, no_rating, duplicate_in_file (the same inspection twice in one file; the later record wins). A record of a later file that fails a check or has no rating is dropped, and the earlier valid version of that inspection stays as the latest, because it is the best information for it; this is counted in the later file's year as later_version_dropped (only when the record has a valid Item 90 and an earlier version exists). After a merge: superseded, counted in the year of the replaced file, and correction, counted in the year of the replacing file when the lowest rating differs. Information only: read (rows that passed), off_length_read (read rows whose length is not the year's length) and blank_rating (blank rating fields in read rows, see Culvert). Identities that hold per year, and are tested: records equals not_highway plus too_short plus not_sampled plus every invalid reason plus no_rating plus read; read minus duplicate_in_file minus superseded equals the rows of that file left in the panel; pairs equals gap_dropped plus gap_ok. Transition counts are per year of the end inspection: pairs, gap_dropped, gap_ok, from_zero_leaving, work_flagged.
- Sampling is after the Item 5A and length filters and before the field checks, so the per-year counts describe the sample. The hash is blake2b with an 8 byte digest of "state|structure", a bridge is kept when the digest is below rate times 2^64. A smaller rate keeps a subset of a larger rate, and 1.0 keeps all.
- Culvert. A record with a numeric Item 62 is a culvert and its state is Item 62. Otherwise the state is the lowest numeric value among Items 58, 59 and 60. A blank rating field means not applicable, the same as N, because the files leave the unused fields blank (`python scripts/panel_counts.py DIR 2005 0.1` prints blank_rating=414 for 2005). The panel therefore accepts 0 to 9, N or blank in Items 58, 59, 60 and 62; the layout gate in nbi.py is unchanged and all 26 years pass it (see docs/nbi_fields.md). All not applicable gives no_rating. Blank fields in read rows are counted per year as blank_rating.
- Two-digit year. The latest year at or before the file year with those last two digits. A date in the file year resolves to the file year. Only a later year, such as 0125 in the 2024 file, resolves to the previous century (1925). That row is kept as read, and its pair is dropped as a gap. `test_future_two_digit_year_is_kept_and_its_pair_dropped` pins this.
- Gap. 6 to 17 months is 1 year, up to 53 months is 4, others are dropped and counted. Pairs are consecutive rows of one bridge in the deduplicated panel.
- Work flag. Item 27 or Item 106 changed between the two inspections, or the rating rose by 2 or more (`main`). Sensitivity rules: `any_rise` (rise of 1 or more) and `items_only`. Flagged transitions stay in the arrays with `work` set, so the consumer picks the mask. Transitions that start at rating 0 and end above it stay too; `Transitions.leaves_zero` marks them and they are counted. The EM step drops them ([ADR 14](0014-markov-core.md)).
- Start-side fields of a transition (culvert, material, Item 27, Item 91) come from the start inspection row.

## Complexity

Reading is O(R) for R records, dedup is O(M) for M kept rows, the final sort is O(M log M) and transitions are O(M) with array operations. Memory is O(M). Measured with tracemalloc through `scripts/panel_memory.py` (tracemalloc slows the build, so these are memory figures, not timings), with DIR holding the pinned zips:

- `python scripts/panel_memory.py DIR 2024 1.0 rows` gives rows=623192, kept_bytes_per_row=305, peak_bytes_per_row=713.
- `python scripts/panel_memory.py DIR 2000-2025 0.1 rows` gives rows=877488, kept_bytes_per_row=132, peak_bytes_per_row=567 (all 26 pinned years).

Estimate, not a measurement: 26 years at sample 0.1 is 877,488 rows (measured above). Assuming rows scale linearly with the sample, sample 1.0 is 8,774,880 rows (10 times as many). Times 713 peak bytes per row (the larger of the two measured peaks, not a proven upper bound), that is about 6.3 GB. By this estimate, the 2 GB RAM target in docs/spec.md is not met by `build_panel(raw, 1.0)`. The columnar build (ADR 0012) does this: typed columns, one stable argsort for dedup and bridge keys interned to integer ids.

The 2024 file has 623,218 highway bridges (docs/nbi_fields.md).

## Consequences

Per-origin dedup is tested by `test_later_file_never_changes_earlier_origin` and needs one read of the files up to T0, once per origin. Counts can be printed per year for any run (`scripts/panel_counts.py`). A rating correction that arrives together with a new inspection date is not seen as a correction, because Item 90 differs.
