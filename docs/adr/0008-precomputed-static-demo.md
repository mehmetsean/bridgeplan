# 8. Precomputed static demo in v0.1

Status: Accepted

## Context

A browser solver would need Pyodide with highspy and more testing. The first release should stay small and checkable.

## Decision

The v0.1 demo is planned to be a static site built from precomputed JSON by a script in the repo. It runs no solver and loads no user data. In-browser re-planning is planned for v0.2.

## Consequences

The page is planned to be small and easy to test. Visitors cannot change inputs in v0.1.
