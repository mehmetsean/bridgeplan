# 16. Empirical action effects and plan inputs

Status: Accepted

## Context

The plan needs the rating after replacement or rehabilitation, and for each bridge a deck area, a state and an NHS flag (for the unit cost). ADR 15 leaves the effects to this record, because they need `Transitions` to say why a row was flagged as work.

## Options

- Assume fixed ratings after an action (9 and 7). Simple, but ignores what the data shows. Kept only as the fall-back.
- Take the first rating after any work flag. The flag also covers rating rises of 2, which are not known actions. Rejected.
- Use only the two Item changes: Item 27 (year built) for replacement, Item 106 (year reconstructed) for rehabilitation. Chosen.

## Decision

- `Transitions` gains `new_built` and `new_reconstructed` (Item 27 or 106 differs between the two inspections), `deck_area` (square meters), `nhs` and `state`, all from the start inspection. The panel already holds every column, so the npz cache does not change.
- Deck area is (Item 49 / 10) x (Item 52 / 10). A culvert with Item 52 at 0 uses Item 32 instead, as in the Item 32 and Item 52 text quoted in docs/nbi_fields.md.
- `BridgeTable` gains `deck_area`, `nhs` and `state`. They default to None so existing callers keep working, and `table_of` fills them from `Transitions`. The state unit cost table is in ADR 20.
- `risk.action_effects(train, min_cases=500, last_year=None)` returns a frozen `ActionEffects` with one `ActionEffect` per action: the rating distribution after the action (10 values), the case count and a fall-back flag. Replacement cases are rows with `new_built`. Rehabilitation cases are rows with `new_reconstructed` and not `new_built`, so a row counts once. The rating is the one at the later inspection.
- Only rows with `end_year <= last_year` count, so the caller passes the training origin. The function takes the rows as given; the time split belongs to evaluate.
- Below 500 cases an action gets all weight on rating 9 (replace) or 7 (rehab) and `fallback` is true. At 500 it is empirical. Counts are returned; printing them is planned (report module).

## Complexity

O(m) for m transitions, one pass with boolean masks and a bincount.

## Limits

- An Item change is a proxy. Item 27 can change for a data fix, and Item 106 for work that is not a full rehabilitation. The case count is in `ActionEffect.n_cases` so a reader can judge.
- The rating at the later inspection can be a few years after the work, so it may already include some wear.
- The effect is one national distribution per action, not per cohort or state.
- Bridges that get both flags count as replaced.
- The culvert flag means "Item 62 is numeric", not a structure type code.
