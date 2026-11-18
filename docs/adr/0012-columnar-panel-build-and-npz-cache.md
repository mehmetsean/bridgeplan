# 12. Columnar panel build and the npz cache

Status: Accepted

## Context

ADR 0011 measured the row based build at 713 peak bytes per row for 2024 at sample 1.0 and estimated about 6.3 GB for 26 years at sample 1.0, against the spec target of under 2 GB of RAM for the full population. The spec also asks for a compressed npz cache and the `build` command.

## Options

- Keep the dict of row tuples and trim it. Each kept row stays a Python object (a few hundred bytes), so the gap to 2 GB does not close.
- pandas, polars or DuckDB. They would shorten the code but add install weight, which the spec's "Files and ETL" section rules out.
- Typed numpy columns and one sort. No new dependency, and memory is about the column widths. Chosen.

## Decision

- Two builds. `panel.build_panel` (rows) stays as the reference implementation. `columnar.build_panel` is the build that `bridgeplan build` and the scripts use. Both read records through `panel.scan_year`, so the per-record rules and the read-stage counts (records, not_highway, too_short, not_sampled, invalid checks, no_rating, read, blank_rating, off_length_read) are the same code. Only the dedup differs. The row build is kept because a test can then prove the equality on every change.
- Reading. Valid rows go into one `array.array` per column in small types (29 bytes per row in all: 4 for the bridge id, 4 for the month index, 1 to 4 for the other fields and the valid flag). Bridge keys (state, structure) are interned to integer ids. A record that fails a check but has a valid Item 90 is stored too, with `valid` 0, so later_version_dropped can be counted.
- Dedup. One stable argsort over `rank(bridge key) * 65536 + month index`, where the rank follows the sorted keys. Inside one (bridge, month) group the file order and then the line order are kept, and the last valid entry wins. Neighbouring valid entries in a group give duplicate_in_file (same file), superseded (counted in the year of the replaced file) and correction (counted in the year of the replacing file when the lowest rating differs). A failed entry counts as later_version_dropped when the last valid entry before it in its group is from an earlier file, which is the rule of the row build (a valid line of the same file before it hides the older one).
- The Panel type does not change: its arrays are int64, which later PRs rely on. The columns are widened at the end, one column at a time, and each small buffer is freed once it is used.
- `in_sample` returns True at rate 1 without hashing (the hash is always below 2^64, so the result is the same).
- Cache (`cache.py`). A compressed npz with one array per column in the narrowest type that holds the range (a value that does not fit stops the save), the keys as two text arrays, and a `meta` entry with JSON: format version, code version, the years, the sha256 of each input zip, the sample rate, max_file_year and the per-year counts. `load_panel` uses `allow_pickle=False` and refuses a file with another format or code version, and, when the caller passes them, other input hashes or another sample, each with a message that ends in "Run bridgeplan build again." It also refuses columns of different lengths and bridge ids outside the key list. The write goes to a temp file in the same folder and `os.replace`; a symlinked or non-regular target, a missing folder, or a target that is an input zip is refused.
- `bridgeplan build`. It checks the sample, finds `YYYY.zip` files, checks every sha256 against sources.json, runs the layout gate (ADR 0010) and builds from the years that pass. Exit 0 done, 1 an error with a next step, 3 the gate dropped a year (the rest are written). The other commands still exit 2.

## Complexity

With R records read and M kept rows: reading O(R), the sort O(M log M), counts O(M). Memory is about 29 bytes per read row while reading and 14 int64 columns (112 bytes per kept row) at the end, plus the bridge key objects.

## Measured

On a 16 GB Apple laptop with the 26 pinned zips (docs/nbi_fields.md), DIR holding the zips:

- `python scripts/panel_memory.py DIR 2000-2025 1.0 columns`: rows=8761015, kept_bytes_per_row=128, peak_bytes_per_row=178. That is about 1.56 GB (178 times 8,761,015), under the 2 GB target. The estimate in ADR 0011 was 8,774,880 rows.
- `python scripts/panel_memory.py DIR 2000-2025 0.1 columns`: rows=877488, kept 128, peak 177 (the row build: 132 and 567).
- `python scripts/panel_memory.py DIR 2024 1.0 columns`: rows=623192, kept 265, peak 436 (the row build: 305 and 713). One year keeps one key object per row, so the bytes per row are higher than for 26 years.
- `python scripts/panel_time.py DIR 2000-2025 1.0 columns` printed build_seconds 155 to 166 over three runs. At sample 0.1 both builds took 99 to 101 seconds. The spec target is under 30 minutes.
- The same script prints the peak resident memory of the whole process, which is noisier than the tracemalloc figure and includes Python and numpy: 1.56 and 1.78 GB when it only built, 2.04 to 2.28 GB in the runs of `panel_time.py`, which hashes the zips first (the cause was not found). So the 2 GB target is met by the tracemalloc measure and is close by the resident measure.

## Equality

`tests/test_columnar.py` compares the two builds field by field (arrays, keys, counts, sample) and all three work rules of `transitions`, on a fixture that hits every count reason, with and without an origin year and at two sample rates, and on random small year files (hypothesis). `python scripts/panel_counts.py DIR 2000-2025 0.1 rows` and `... columns` print the same text on the pinned zips, and so do the two builds for 2021 to 2024 at sample 1.0.

## Consequences

- What would close a thin margin: narrow dtypes in the Panel type (the 14 columns would take 27 instead of 112 bytes per row, but every consumer must then watch for overflow), and a compact key store instead of one object per bridge.
- The cache file is only valid for the code version that wrote it. That is strict on purpose: it stops a stale panel from feeding a model after a rule change.
- The gate runs again in `build`, which adds a pass over each zip.
