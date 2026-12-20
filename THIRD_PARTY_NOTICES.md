# Third-party notices

The all rights reserved notice in LICENSE covers bridgeplan's own code and text. It does not cover the items below, which keep their own terms.

## Data

- FHWA National Bridge Inventory files (https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm) and the FHWA unit cost table (https://www.fhwa.dot.gov/bridge/nbi/sd2025.cfm). The repo holds no NBI file. It holds a hash sample of bridges in examples/, a 52-row CSV of unit costs, and aggregates computed from the NBI files in src/bridgeplan/measured.json and site/data.json. No license text was found on these pages. bridgeplan makes no claim about their license status. Source, retrieval date and changes made are in [DATA.md](DATA.md) and [docs/unit_costs.md](docs/unit_costs.md).

## Runtime dependencies

`pyproject.toml` asks for numpy 2.3.2 or later and highspy 1.13.1 or later. `constraints.txt` pins highspy 1.16.1 for CI and numpy 2.5.5, or numpy 2.4.6 on Python 3.11, because numpy 2.5.5 requires Python 3.12 or later (field requires_python in https://pypi.org/pypi/numpy/2.5.5/json). The table records the versions used for the published measurements. The newer highspy 1.16.1 package also uses the MIT license. highspy is the Python binding of the HiGHS solver and ships it.

| Package | Version checked | License as listed in installed metadata |
|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| highspy | 1.16.0 | MIT |

Check: `python -c "from importlib.metadata import metadata; print(metadata('numpy')['License-Expression'], metadata('highspy')['License-Expression'])"`

## Build and development tools

Used to build, lint and test. They are not part of the package and are not needed to run it. The build tool is pinned in `pyproject.toml`; the others are not pinned, so no version is listed.

| Package | Use | License as listed in installed metadata |
|---|---|---|
| hatchling 1.33.0 | build backend | MIT |
| pytest | tests | MIT |
| pytest-cov | coverage | MIT |
| hypothesis | property tests | MPL-2.0 |
| ruff | lint and format | MIT |
| mypy | type check | MIT |

Check: `python -c "from importlib.metadata import metadata; [print(n, metadata(n)['License-Expression']) for n in ('hatchling', 'pytest', 'pytest-cov', 'hypothesis', 'ruff', 'mypy')]"` (install hatchling first with `python -m pip install hatchling==1.33.0`; the build installs it only into its own build folder)

## Development tools for the browser check

Used only by `tools/browser-check`, never by the package or the demo page. The versions are pinned in `tools/browser-check/package-lock.json`.

| Package | Version | License as listed in the lock file |
|---|---|---|
| playwright | 1.64.1 | Apache-2.0 |
| playwright-core | 1.64.1 | Apache-2.0 |
| @axe-core/playwright | 4.14.0 | MPL-2.0 |
| axe-core | 4.14.1 | MPL-2.0 |

Check: `node -e 'const l=require("./tools/browser-check/package-lock.json"); for (const [k, v] of Object.entries(l.packages)) if (k) console.log(k, v.version, v.license)'`
