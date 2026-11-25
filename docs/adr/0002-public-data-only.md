# 2. Public data only, no single state named by default

Status: Accepted

## Context

The project is a public portfolio piece. Data from an employer or an agency account would be nonpublic and could not be checked by a reader. A result shown for one named state could read as a verdict on that state or on its bridges.

## Decision

Use only public FHWA National Bridge Inventory files and public literature. The default sample and plan portfolio mix all states. A single state is planned to be chosen only by the user with a --state option, and only in their own output folder.

## Consequences

Every number is planned to be recomputable by anyone from the same public files. Results are not tied to any owner's network. The plan command writes per-bridge rows only to the user's own output folder.
