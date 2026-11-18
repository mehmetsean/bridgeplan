# bridgeplan

Planned: bridge deterioration forecasts and budget-limited work plans from public FHWA National Bridge Inventory data, to be measured on forward holdout years.

Status: design stage. The plan for version 0.1 is in [docs/spec.md](docs/spec.md). The package has a scaffold only: types and a command line stub. No model, data reader or planner exists yet.

Decision support only, not engineering, legal, tax, accounting or financial advice. Not a bridge inspection, safety assessment or load rating. No guarantee of compliance with any rule or of any result. Not affiliated with or endorsed by FHWA or USDOT.

## Planned commands

None of these are built yet. Each one prints a "not built yet" message and exits with code 2.

- `bridgeplan fetch --years 2000-2025 --out data/raw`
- `bridgeplan build data/raw --sample 0.10 --out data/panel.npz`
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
