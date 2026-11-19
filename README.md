# bridgeplan

Planned: bridge deterioration forecasts and budget-limited work plans from public FHWA National Bridge Inventory data, to be measured on forward holdout years.

Status: early. The plan for version 0.1 is in [docs/spec.md](docs/spec.md). The NBI reader (field table, record parser and layout gate), `bridgeplan fetch` and `bridgeplan build` exist. The fields, units and measured file sizes are in [docs/nbi_fields.md](docs/nbi_fields.md). No model or planner exists yet.

Decision support only, not engineering, legal, tax, accounting or financial advice. Not a bridge inspection, safety assessment or load rating. No guarantee of compliance with any rule or of any result. Not affiliated with or endorsed by FHWA or USDOT.

## Commands

`bridgeplan fetch --years 2000-2025 --out data/raw` downloads the pinned yearly NBI files into a folder inside the current folder, checks each sha256 and runs the layout gate. Exit codes: 0 every year passed, 1 a fetch error, 3 the gate dropped at least one year (listed in the output).

`bridgeplan build data/raw --sample 0.10 --out data/panel.npz` checks each zip against its pinned sha256, runs the layout gate, builds the panel and writes a compressed npz cache with its metadata (format version, years, input sha256, sample, code version). Exit codes: 0 done, 1 an error with the next step in the message, 3 the gate dropped at least one year (the rest are built). It refuses a symlinked or non-regular output path and never writes over an input.

These are planned and not built yet. Each one prints a "not built yet" message and exits with code 2.

- `bridgeplan evaluate data/raw --out eval/`
- `bridgeplan plan data/panel.npz --budget-level 1.0 --plan-sample 0.05 --out plan/`
- `bridgeplan reproduce` and `bridgeplan reproduce --quick`

Version 0.1 is planned to cover NBI files in the Coding Guide format for 2000 to 2025.

## Development

```
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

CI never downloads NBI files.

## License

All rights reserved. You may view the code and run it to evaluate it. Commercial use needs a paid license from Mehmet Tuzunkan: https://www.linkedin.com/in/mstuzunkan

Outside code contributions are not accepted. Bug reports by issue are welcome.
