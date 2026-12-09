# Contributing

This is a personal portfolio repo. Outside code contributions are not accepted, but issues and bug reports are welcome. Security problems go through [SECURITY.md](SECURITY.md), not a public issue.

## Run the checks

```
python -m venv .venv
. .venv/bin/activate
python -m pip install -c constraints.txt -e ".[dev]"
ruff check .
ruff format --check .
mypy --strict src tests scripts benchmarks
pytest --cov=bridgeplan --cov=benchmarks --cov=scripts --cov-report=term-missing --cov-fail-under=100
python scripts/reproduce_readme.py --check
```

The full list of CI checks is in the Checks section of the README. None of them downloads NBI files.

## Branches and pull requests

Work happens on a short branch off `main`, one change per branch. Open a pull request into `main`; CI (`.github/workflows/ci.yml`) must pass before a merge. Nothing is pushed to `main` directly.
