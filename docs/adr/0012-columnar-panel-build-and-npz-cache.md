# 12. Columnar panel build and the npz cache

Status: Accepted

## Context

ADR 0011 measured the row based build at 713 peak bytes per row for 2024 at sample 1.0 and estimated about 6.3 GB for 26 years at sample 1.0, against the spec target of under 2 GB of RAM for the full population. The spec also asks for a compressed npz cache and the `build` command. GB in this record means 10^9 bytes.

## Options

- Keep the dict of row tuples and trim it. Each kept row stays a Python object (an estimate, not measured), so the gap to 2 GB is unlikely to close.
- pandas, polars or DuckDB. They would shorten the code but add install weight, which the spec's "Files and ETL" section weighs against.
- Typed numpy columns and one sort. No new dependency, and memory is about the column widths.
- Reading into `array.array` or into preallocated numpy arrays. The number of rows is not known before the files are read, so a numpy array would need a first pass or repeated copies. `array.array` appends at the exact item width with amortised growth, and `np.frombuffer` views it without a copy. Chosen: `array.array` for reading, numpy for everything after.

## Decision

- Two builds. `panel.build_panel` (rows) stays as the reference implementation. `columnar.build_panel` is the build that `bridgeplan build` and the scripts use. Both read records through `panel.scan_year`, so the per-record rules and the read-stage counts (records, not_highway, too_short, not_sampled, invalid checks, no_rating, read, blank_rating, off_length_read) are the same code. Only the dedup differs. The row build is kept because a test can then prove the equality on every change. Like the row build, the columnar build trusts the zips as written by `fetch`, which pins their sha256, and the zip reader's size caps apply.
- Reading. Valid rows go into one `array.array` per column in small types (29 bytes per row in all: 4 for the bridge id, 4 for the month index, 1 to 4 for the other fields and the valid flag). Bridge keys (state, structure) are interned to integer ids. A record that fails a check but has a valid Item 90 is stored too, with `valid` 0, so later_version_dropped can be counted.
- Dedup. One stable argsort over `rank(bridge key) * 65536 + month index`, where the rank follows the sorted keys. Inside one (bridge, month) group the file order and then the line order are kept, and the last valid entry wins. Neighbouring valid entries in a group give duplicate_in_file (same file), superseded (counted in the year of the replaced file) and correction (counted in the year of the replacing file when the lowest rating differs). A failed entry counts as later_version_dropped when the last valid entry before it in its group is from an earlier file, which is the rule of the row build (a valid line of the same file before it hides the older one).
- Memory in `finish`. The sort order and the row index are int32, each temporary is deleted as soon as it is used, and the narrow buffers are taken one at a time and freed after use.
- The Panel holds narrow columns end to end. The widths are the `NARROW` table in `types.py` (27 bytes per kept row for 14 columns). Arithmetic widens to int64 where it needs to: `Panel.months()` and `transitions()` (whose outputs stay int64). The columns are the same in the row build, the columnar build and the cache. Bridge keys are two fixed-width byte arrays (`key_state` S3 and `key_structure` S15, latin-1), not one object per bridge. `Panel.keys` builds `BridgeKey` objects only when a caller asks for it; `Panel.n_bridges` is the count.
- `in_sample` returns True at rate 1 without hashing (the hash is always below 2^64, so the result is the same).
- Cache (`cache.py`). A compressed npz with one array per column in the `NARROW` types (a value that does not fit stops the save), the two key arrays and a `meta` entry with JSON: format version, code version, the years, the sha256 of each input zip, the sample rate, max_file_year and the per-year counts. The write goes to a temp file in the same folder, is flushed and fsynced, gets mode 0644 masked by the umask, and `os.replace` moves it in. A symlinked or non-regular target, a missing folder, or a target that is an input zip is refused.
- Cache load. The cache is trusted local data, not an authenticated artifact: it has no signature, and the checks below only stop damage and surprises. `load_panel(path, inputs, sample=None)` needs the input hashes, so the sha256 check cannot be skipped by leaving the argument out. It refuses a file over 200 MB before opening it, and a zip whose member names are not exactly the 14 columns, the two key arrays and `meta`, or whose members use any method other than stored or deflated. It reads and checks `meta` first (capped at 1 MB, uint8, a JSON that nests too deeply is refused): the format and code version, the sample (a number above 0 and at most 1), max_file_year (null or an integer from 2000 to 2025), the input hashes (a missing sha256 entry is refused), and `rows`, the row count written at save time, which must be at most 12 million (the full 26 years at sample 1.0 is 8,761,015, so the cap leaves 1.37 times headroom). Only then does it read the columns. Each member's declared size is checked, then its .npy header (dtype, 1-D, at most `rows` entries), and only that many bytes are read, so a small file that claims a huge array is refused before anything is decoded. Every column must have exactly `rows` entries. It never unpickles. A corrupt deflate stream, an encrypted member, an unparsable header (including very deeply nested ones) and a counts value such as 1e999 or a negative count are all refused. It then checks the counts years (2000 to 2025), month 1 to 12, rating 0 to 9, culvert 0 or 1, file year 2000 to 2025, inspection year within 99 years before the file year, and bridge ids that never go down and point into the key arrays. Each failure is a `CacheError` that ends in "Run bridgeplan build again." The other columns (length, deck_width, approach_width, year_built, reconstructed, frequency, material, nhs) are only bounded by their dtype, not by a business range.
- `bridgeplan build`. It checks the sample, finds `YYYY.zip` files, checks every sha256 against sources.json, runs the layout gate (ADR 0010) and builds from the years that pass. Exit 0 done, 1 an error with a next step, 3 the gate dropped a year (the rest are written). The other commands still exit 2.

## Complexity

With R records read and M kept rows: reading O(R), the sort O(M log M), counts O(M). Memory is about 29 bytes per read row while reading and 27 bytes per kept row at the end, plus the key arrays (18 bytes per bridge).

## Measured

On a 16 GB Apple laptop (Python 3.13, other programs running), with the 26 pinned zips (pins in sources.json), DIR holding the zips. GB means 10^9 bytes. Memory by `ru_maxrss` is the macOS value, which is a different measure from the macOS memory footprint. The 1.36 GB of zips cannot go to CI, so there is no Linux figure.

- `python scripts/panel_time.py DIR 2000-2025 1.0 columns`, three runs: rows=8761015 each time; peak RSS 1.251, 1.238 and 1.299 GB (143, 141 and 148 bytes per row); build time 218, 195 and 168 s (other work ran on the machine at the same time). All three RSS figures are under 2 GB. By peak RSS the 2 GB target is met on this Mac. The earlier build, with int64 panel columns and one key object per bridge, printed 2.04, 2.25 and 2.28 GB for the same command.
- `python scripts/panel_memory.py DIR 2000-2025 1.0 columns`, one run (tracemalloc, traced allocations only): rows=8761015, kept_bytes_per_row=29, peak_bytes_per_row=148, about 1.30 GB in all (148 times 8,761,015). This counts traced allocations only, so it is not the process size. The 29 includes the key arrays (18 bytes per bridge), so it is above the 27 bytes of the narrow columns alone.
- `python scripts/panel_memory.py DIR 2000-2025 0.1 columns`, one run: rows=877488, kept 29, peak 148 (the row build: kept 132, peak 567).
- `python scripts/panel_memory.py DIR 2024 1.0 columns`, one run: rows=623192, kept 45, peak 418 (the row build: kept 305, peak 713).
- `python scripts/panel_time.py DIR 2000-2025 0.1 columns`, one run: rows=877488, build_seconds=109, peak RSS 0.217 GB. The spec target for the build is under 30 minutes.
- Cache load worst case, measured with `python -I` on a crafted file (14 columns of zeros, valid meta, small key arrays; macOS `ru_maxrss`). Before the hardening, with a 20 million row cap, a 528 KB file that claimed 20,000,000 rows loaded at 1.28 GB peak. The reader now fills one preallocated array in 1 MB chunks (no raw copy), the range checks use the narrow dtypes (no int64 temporaries), and the cap is 12 million rows (1.37 times the real 8,761,015). The same kind of file with 20,000,000 rows is now refused at 43 MB peak. With 12,000,000 rows, the largest file that can load, the peak is 318 MB. Counts values are checked for being finite integers and not negative.

## Equality

`tests/test_columnar.py` compares the two builds field by field (arrays, keys, counts, sample) and all three work rules of `transitions`, on a fixture that hits every count reason, with and without an origin year and at two sample rates, and on random small year files (hypothesis). Values are compared, not dtypes. `python scripts/panel_counts.py DIR 2000-2025 0.1 rows` and `... columns` print the same text on the pinned zips, and so do the two builds for 2021 to 2024 at sample 1.0.

## Consequences

- The Panel type changed from int64 columns to the narrow types and from a tuple of `BridgeKey` to key arrays. No model code used it yet. A later consumer that does arithmetic on a column must widen it first, as `transitions()` does.
- The cache file is only valid for the code version that wrote it. That is strict on purpose: it stops a stale panel from feeding a model after a rule change.
- The gate runs again in `build`, which adds a pass over each zip.
- The resident figure depends on the machine and on what else runs. A different machine or Python build can print a different number.
