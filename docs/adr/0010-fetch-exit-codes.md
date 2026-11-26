# 10. Fetch exit codes tell a dropped year from a fetch error

Status: Accepted

## Context

`bridgeplan fetch` downloads the pinned files and then runs the layout gate. The gate can drop a year (wrong record length, values out of range) while every download is fine. A dropped year is not a download failure, so a script needs its own exit code to tell the two apart.

## Decision

- Exit 0: every requested year was downloaded and passed the gate.
- Exit 1: a fetch error (bad URL, hash mismatch, size cap, zip guard, unsafe --out path, network or disk error). The message says what to do next.
- Exit 3: all downloads worked, but the gate dropped at least one year. The dropped years and the reasons are printed. Exit 2 is a usage error: a missing or unknown command, or `reproduce` flags that do not fit the chosen form (ADR 26).

## Consequences

Scripts can tell the cases apart. The `build` step runs the same gate, skips dropped years and prints them; listing them in the analysis files is planned (report module).
