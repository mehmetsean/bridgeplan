# 10. Fetch exit codes tell a dropped year from a fetch error

Status: Accepted

## Context

`bridgeplan fetch` downloads the pinned files and then runs the layout gate. The gate can drop a year (wrong record length, values out of range) while every download is fine. A script that only checks for exit code 0 would miss a dropped year if the command exited 0, and would treat it like a broken download if the command exited 1.

## Decision

- Exit 0: every requested year was downloaded and passed the gate.
- Exit 1: a fetch error (bad URL, hash mismatch, size cap, zip guard, unsafe --out path, network or disk error). The message says what to do next.
- Exit 3: all downloads worked, but the gate dropped at least one year. The dropped years and the reasons are printed. Exit 2 stays reserved for commands that are not built yet.

## Consequences

Scripts can tell the cases apart. A later `build` step reads the same gate result and skips dropped years, and every report lists them.
