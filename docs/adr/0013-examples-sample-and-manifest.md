# 13. Examples sample and manifest

Status: Accepted

## Context

The spec asks for an examples/ folder with a 0.25 percent hash sample of bridges, under 3 MB, that a reader can open without downloading 26 zips (about 1.36 GB). The raw files are not committed (ADR 2). CI has no raw files either.

## Options

- Commit the sample and nothing else. A reader cannot tell which source it came from or whether it was edited.
- Commit the sample and a manifest, and let CI check the manifest against the files and the pins in sources.json. No download in CI. Chosen.
- Rebuild the sample in CI from the raw files. It proves the most but needs 1.36 GB of download on every run, so no.

## Decision

- `scripts/make_examples.py build RAW` uses the same steps as `bridgeplan build`: find the zips, check each sha256 pin, run the layout gate, and run `columnar.build_panel` with sample 0.0025. It refuses to write if the gate drops a year, so the sample always comes from the full pinned set.
- Routine inspections only: the NBI file has one record per bridge and year, with the date of the last routine inspection (Item 90). The panel already keeps one row per bridge and inspection month.
- Files: `panel_sample.csv` (plain CSV, LF line endings, no quoting needed), `README.txt` (source note, license notice, disclaimer) and `manifest.json` (sorted keys, so a rebuild gives the same bytes).
- Manifest: schema, sample rate, row and bridge counts, years, url and sha256 of each source zip, sha256 and size of each file.
- `--check` fails when the manifest is missing or unreadable, a file is missing, extra or changed, the row count differs, the total is over 3 MB, the sample is not 0.0025, or a source pin differs from sources.json. A changed pin therefore forces a rebuild in the same PR.
- CSV files under examples/ need `!examples/**/*.csv` in .gitignore, because a global ignore may hide CSV.
- The CI step runs only when examples/manifest.json exists.

## Complexity

Build is the panel build, O(R) reading plus O(M log M) sort for R records and M kept rows, then O(M) to write. Check is O(size of examples), which is under 3 MB.

## Limits

- The sample is small and shows the shape of the data. It is not for estimating state or national figures.
- The 3 MB cap and the figure of about 1,500 bridges are not measured. The full files were not built for this PR. As an estimate, about 40,000 rows at roughly 60 bytes a row is about 2.4 MB, which is near the cap. If the real build goes over 3 MB, `build` raises, removes the files it just wrote, and the default sample must shrink.
- This PR adds the script, tests and docs only. A later PR with the real data delivers examples/ and its outputs.
