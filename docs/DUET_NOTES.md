# Duet notes

- 2026-12-09: The repo is public now, so CI runs on GitHub's hosted Ubuntu machines instead of the self-hosted Mac. There `make_measured.py --check` failed on one value: the 2016 multistep AUC differed by 1.06e-5, which is half of one positive and negative pair (35 poor bridges times 1,347 others), so a tie on the Mac broke the other way on Linux. AUC now gets a 1e-4 tolerance in the CI block comparison; every other chain value keeps 1e-6. The stored numbers were not rebuilt.
- 2026-12-09: Speed: timed the examples regression block, not the plan commands, because highspy could not be installed on the machine used; the change only touches the EM fit and keeps every output the same.
- 2026-12-09: Tests: highspy could not be installed on the machine used, so the new tests only use code that runs without the solver, and the coverage numbers taken there are for that part of the suite; CI runs the whole suite.
- 2026-12-09: SECURITY.md already covers reporting and supported versions, so it was kept as it is.
- 2026-12-09: No CONTRIBUTING.md: the spec and tests/test_release_docs.py say the file must not exist.
- 2026-12-09: No new test file for the weakest module: the CI gate already holds `src/bridgeplan`, `benchmarks` and the two README scripts at 100 percent, and every other script in `scripts/` has its own test file.
- README: no CI badge, because tests/test_release_docs.py forbids badges in the README.
