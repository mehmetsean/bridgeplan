# Security

## How to report a problem

Please do not open a public issue for a security problem.

1. Open a private security advisory on this repository: the Security tab, then "Report a vulnerability".
2. Or send a message on LinkedIn: https://www.linkedin.com/in/mstuzunkan

Say which version or commit you used, what you ran and what happened. A small input that shows the problem helps most.

## Supported versions

Only the latest release gets fixes.

## What bridgeplan does with outside input

- `bridgeplan fetch` downloads only the URLs pinned in `src/bridgeplan/sources.json`, over HTTPS, from www.fhwa.dot.gov, and stops when a sha256 does not match its pin. Check: `pytest tests/test_fetch.py --no-cov`
- Zip members are read as streams. Member names with paths and members over the size cap are refused. Nothing that is downloaded is run. Check: `pytest tests/test_fetch.py --no-cov`
- The commands that read the zips check each file against its pinned sha256 first. Check: `pytest tests/test_cli.py tests/test_cli_reproduce.py --no-cov`
- Text cells in the CSV outputs that start with =, +, - or @ (also after leading spaces), or with a tab or carriage return, get a leading apostrophe. A cell that starts with a zero-width character or a byte order mark before one of those characters is not escaped. Check: `pytest tests/test_outputs.py --no-cov`
- The demo page in `site/` loads nothing from other hosts, sets no cookie and reads no user data. Check: the browser check in the README.

## Limits

- An output file that is a hard link is written in place, so the other name of that file changes too. Symbolic links are refused.
- The plan output files are not written as one step. A failed run can leave some new and some old files.
