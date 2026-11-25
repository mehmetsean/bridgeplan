# Third-party notices

The all rights reserved notice in LICENSE covers bridgeplan's own code and text. It does not cover the items below, which keep their own terms.

## Data

- FHWA National Bridge Inventory files (https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm) and the FHWA unit cost table (https://www.fhwa.dot.gov/bridge/nbi/sd2025.cfm). The repo holds no NBI file. It holds a hash sample of bridges in examples/ and a 52-row CSV of unit costs. No license text was found on these pages. bridgeplan makes no claim about their license status. Source, retrieval date and changes made are in [DATA.md](DATA.md) and [docs/unit_costs.md](docs/unit_costs.md).

## Runtime dependencies

| Package | Version checked | License as listed in installed metadata |
|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| highspy | 1.16.0 | MIT |

Check: `python -c "from importlib.metadata import metadata; print(metadata('numpy')['License-Expression'], metadata('highspy')['License-Expression'])"`

## Development tools for the browser check

Used only by `tools/browser-check`, never by the package or the demo page. The versions are pinned in `tools/browser-check/package-lock.json`.

| Package | Version | License as listed in the lock file |
|---|---|---|
| playwright | 1.64.1 | Apache-2.0 |
| playwright-core | 1.64.1 and 1.65.1 | Apache-2.0 |
| @axe-core/playwright | 4.14.0 | MPL-2.0 |
| axe-core | 4.14.1 | MPL-2.0 |

Check: `node -e 'const l=require("./tools/browser-check/package-lock.json"); for (const [k, v] of Object.entries(l.packages)) if (k) console.log(k, v.version, v.license)'`
