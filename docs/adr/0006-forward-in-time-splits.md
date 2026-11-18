# 6. Forward-in-time splits with a time guard and per-origin dedup

Status: Accepted

## Context

A random split by bridge measures fit on bridges like the training ones, not forecasts of later years. NBI files repeat and sometimes correct earlier inspections, so a later file can leak into a model fitted at an earlier origin.

## Decision

Score on rolling origins 2016, 2019 and 2022. Training and tuning rows come only from files up to the origin, deduplicated per origin with the latest file up to that origin winning. Only the evaluate module reads outcomes after an origin. Tests will rewrite files after the origin and check that nothing in training or in test inputs changes.

## Consequences

Scores measure forecasts of later years. The dedup and the guard add code and tests. Corrections after an origin cannot help a model, which matches real use.
