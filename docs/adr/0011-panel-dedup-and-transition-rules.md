# 11. Panel dedup and transition rules

Status: Accepted

## Context

The spec fixes the panel (one row per bridge and routine inspection), dedup per origin, gap buckets and work flags. It leaves some details open: how a per-origin view is built, which version of a repeated inspection is counted as a correction, how a culvert is told from a bridge, and where sampling happens.

## Decision

- Per-origin view. `build_panel(raw, sample, max_file_year=T0)` never opens a file after T0. Rows are deduplicated with one dict keyed by (state, structure, inspection month); a later file replaces an earlier one. So a later correction cannot reach anything built at T0. `tests/test_panel_properties.py` checks this with a hypothesis property (`test_later_file_never_changes_earlier_origin`). For a test transition, PR 6 builds the outcome side from `build_panel(raw, sample)` (latest file) and the start side from `build_panel(raw, sample, max_file_year=T0)`, and joins the two with `Panel.lookup()` on (bridge key, inspection month).
- Counts per year, as reasons. In the file that is read: records, not_highway (Item 5A other than 1, checked first), too_short (under 374 characters), not_sampled, one reason per failed field check, no_rating, duplicate_in_file (the same inspection twice in one file; the later record wins). A record of a later file that fails a check or has no rating is dropped, and the earlier valid version of that inspection stays as the latest, because it is the best information for it; this is counted in the later file's year as later_version_dropped (only when the record has a valid Item 90 and an earlier version exists). After a merge: superseded, counted in the year of the replaced file, and correction, counted in the year of the replacing file when the lowest rating differs. Information only: read (rows that passed), off_length_read (read rows whose length is not the year's length) and blank_rating (blank rating fields in read rows, see Culvert). Identities that hold per year, and are tested: records equals not_highway plus too_short plus not_sampled plus every invalid reason plus no_rating plus read; read minus duplicate_in_file minus superseded equals the rows of that file left in the panel; pairs equals gap_dropped plus gap_ok. Transition counts are per year of the end inspection: pairs, gap_dropped, gap_ok, from_zero_leaving, work_flagged.
- Sampling is after the Item 5A and length filters and before the field checks, so the per-year counts describe the sample. The hash is blake2b with an 8 byte digest of "state|structure", a bridge is kept when the digest is below rate times 2^64. A smaller rate keeps a subset of a larger rate, and 1.0 keeps all.
- Culvert. A record with a numeric Item 62 is a culvert and its state is Item 62. Otherwise the state is the lowest numeric value among Items 58, 59 and 60. A blank rating field means not applicable, the same as N, because the files leave the unused fields blank (in the 2005 file, culverts with blank Items 58 to 60 and bridges with a blank Item 62). The panel therefore accepts 0 to 9, N or blank in Items 58, 59, 60 and 62; the layout gate in nbi.py is unchanged and still passes every year. All not applicable gives no_rating. Blank fields in read rows are counted per year as blank_rating.
- Two-digit year. The latest year at or before the file year with those last two digits. A date in the file year resolves to the file year. Only a later year, such as 0125 in the 2024 file, resolves to the previous century (1925). That row is kept as read, and its pair is dropped as a gap. `test_future_two_digit_year_is_kept_and_its_pair_dropped` pins this.
- Gap. 6 to 17 months is 1 year, up to 53 months is 4, others are dropped and counted. Pairs are consecutive rows of one bridge in the deduplicated panel.
- Work flag. Item 27 or Item 106 changed between the two inspections, or the rating rose by 2 or more (`main`). Sensitivity rules: `any_rise` (rise of 1 or more) and `items_only`. Flagged transitions stay in the arrays with `work` set, so the consumer picks the mask. Transitions that start at rating 0 and end above it stay too; `Transitions.leaves_zero` marks them and they are counted. The EM step, which comes in a later PR, drops them.
- Start-side fields of a transition (culvert, material, Item 27, Item 91) come from the start inspection row.

## Complexity

Reading is O(R) for R records, dedup is O(M) for M kept rows, the final sort is O(M log M) and transitions are O(M) with array operations. Memory is O(M). Measured with tracemalloc on the 2024 file at sample 0.1 (62,443 rows): a peak of 712 bytes per row, down from 984 before the merge dict was freed before the arrays were built and the extra copies at the sort were removed, and 308 bytes per row kept after the build. The 2023 and 2024 files together give 94,009 rows, so about 470,000 distinct inspections per year at sample 1.0 and about 12 million rows for 26 years (an estimate). At 712 bytes per row that is about 8.5 GB peak, so the spec target of 2 GB is not met by `build_panel(raw, 1.0)`. The columnar build comes in PR 4b with the npz cache: per-year numpy columns, one lexsort for dedup and bridge keys interned to integer ids. Rerun the measurement with this command, where DIR holds 2024.zip:

```
python -c "import sys, tracemalloc; from pathlib import Path; from bridgeplan import panel; tracemalloc.start(); p = panel.build_panel({2024: Path(sys.argv[1]) / '2024.zip'}, 0.1); c, k = tracemalloc.get_traced_memory(); print(len(p), round(c / len(p)), round(k / len(p)))" DIR
```

The 2024 file has 623,218 highway bridges (docs/nbi_fields.md).

## Consequences

Per-origin dedup is correct by construction and needs one read of the files up to T0, once per origin. Counts can be printed per year for any run (`scripts/panel_counts.py`). A rating correction that arrives together with a new inspection date is not seen as a correction, because Item 90 differs.
