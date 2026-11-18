# 9. Aggregates only on public pages

Status: Accepted

## Context

A list of named bridges with forecasts could read as a verdict on one bridge or one owner. Condition ratings are inspector judgments and forecasts are wrong for many single bridges.

## Decision

The README, the demo and the docs will show aggregates only. The CLI writes per-bridge rows only to the user's own output folder, next to the disclaimer.

## Consequences

Public pages cannot be mistaken for bridge safety statements. A reader who wants bridge rows runs the tool on public data themselves.
