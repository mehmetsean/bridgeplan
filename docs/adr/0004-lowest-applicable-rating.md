# 4. Condition state is the lowest applicable rating

Status: Accepted

## Context

A bridge has separate ratings for deck, superstructure and substructure, and a culvert has one rating. A forecast needs one state per bridge. 23 CFR 490.409 classifies a bridge by its lowest rating (https://www.law.cornell.edu/cfr/text/23/490.409).

## Decision

State is the lowest of Items 58, 59 and 60 for a bridge and Item 62 for a culvert. Poor is 0 to 4, fair 5 or 6, good 7 to 9. Records with no applicable rating are dropped and counted.

## Consequences

One 10-state chain describes every bridge and the poor class matches the federal rule. The lowest rating is not exactly Markov, and docs/spec.md lists this under Limits.
