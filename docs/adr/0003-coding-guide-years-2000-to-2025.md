# 3. Coding Guide years 2000 to 2025, SNBI later

Status: Accepted

## Context

FHWA says 2025 was the last year data was submitted in the Coding Guide ASCII format (https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm). Later files use the SNBI format. Years before 2000 have not been checked for units and layout.

## Decision

Version 0.1 reads Coding Guide files for 2000 to 2025 only. SNBI files are planned for v0.3 through the FHWA crosswalk, with a schema break flag. Years before 2000 stay out until checked.

## Consequences

One fixed-width layout covers every year read, and a layout gate drops any year that fails and the command output lists it; listing it in the analysis files is planned (report module). Results cover Coding Guide data only, and the README says so.
