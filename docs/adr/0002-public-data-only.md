# 2. Public data only, no single state named by default

Status: Accepted

## Context

The project is a public portfolio piece. Data from an employer or an agency account would be nonpublic and could not be checked by a reader. A result shown for one named state could read as a verdict on that state or on its bridges.

## Decision

Use only public FHWA National Bridge Inventory files and public literature. The default sample and plan portfolio mix all states. A single state is planned to be chosen only by the user with a --state option, and only in their own output folder.

## Consequences

The stored results can be recomputed from the same public files and compared with `bridgeplan reproduce` ([ADR 26](0026-full-run-and-readme-numbers.md) lists what is compared and what was not run on the full files). Results are not tied to any owner's network. The plan command writes per-bridge rows only to the user's own output folder.
