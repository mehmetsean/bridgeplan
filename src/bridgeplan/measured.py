"""The measured run: scores, intervals and the multi-step check as one dict.

The same function builds the CI block from examples/ (fixed EM steps, small
kappa grid), the run written by `bridgeplan evaluate` and the evaluation part
of the full block made by `bridgeplan reproduce`.
"""

import csv
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path
from typing import Any, cast

import numpy as np

from bridgeplan import evaluate, multistep, panel
from bridgeplan.bootstrap import DRAWS, SEED
from bridgeplan.cohorts import DEFAULT_KAPPAS
from bridgeplan.evaluate import BASELINES, ORIGINS, WindowResult
from bridgeplan.markov import DEFAULT_EM, FIXED_500, EmControl
from bridgeplan.safe_text import shown
from bridgeplan.types import NARROW, CohortModel, Counts, Panel

SCHEMA = 1
CI_KAPPAS = (0.0, 50.0, 1000.0)
MULTI_ORIGINS = (2016, 2019)
RULES = panel.WORK_RULES
EXAMPLES_SAMPLE = 0.0025
TOLERANCES = {"panel": 1e-9, "baselines": 1e-9, "chain": 1e-6}
RANK_TOLERANCE = {"auc": 1e-4}
CSV_NAME = "panel_sample.csv"
JSON_NAME = "measured.json"


class MeasuredError(Exception):
    pass


@dataclass(frozen=True)
class Settings:
    kappas: tuple[float, ...]
    control: EmControl
    draws: int = DRAWS
    seed: int = SEED
    origins: tuple[int, ...] = ORIGINS
    multi_origins: tuple[int, ...] = MULTI_ORIGINS

    def describe(self) -> dict[str, Any]:
        steps = "until converged" if self.control.tol is not None else "fixed"
        return {
            "kappas": list(self.kappas),
            "em": {"steps": steps, "max_steps": self.control.max_steps},
            "draws": self.draws,
            "seed": self.seed,
            "origins": list(self.origins),
            "multi_origins": list(self.multi_origins),
        }


CI_SETTINGS = Settings(kappas=CI_KAPPAS, control=FIXED_500)
FULL_SETTINGS = Settings(kappas=DEFAULT_KAPPAS, control=DEFAULT_EM)


def read_examples(folder: Path) -> Panel:
    path = folder / CSV_NAME
    if not path.is_file():
        raise MeasuredError(
            f"{shown(path)} is missing. Run from the repo folder or pass --examples."
        )
    names: list[tuple[str, str]] = []
    seen: dict[tuple[str, str], int] = {}
    ids: list[int] = []
    values: dict[str, list[int]] = {k: [] for k in NARROW if k != "bridge"}
    try:
        with path.open(newline="", encoding="ascii") as f:
            for row in csv.DictReader(f):
                key = (row["state"], row["structure"])
                if key not in seen:
                    seen[key] = len(names)
                    names.append(key)
                ids.append(seen[key])
                for k, column in values.items():
                    column.append(int(row[k]))
    except (KeyError, ValueError, UnicodeDecodeError) as e:
        raise MeasuredError(
            f"{shown(path)} is not a bridgeplan examples file: {shown(repr(e))}"
        ) from e
    if not ids:
        raise MeasuredError(f"{shown(path)} has no rows")
    columns = {"bridge": np.array(ids, dtype=NARROW["bridge"])}
    for k, column in values.items():
        columns[k] = np.array(column, dtype=NARROW[k])
    return panel.from_columns(names, columns, Counts({}), EXAMPLES_SAMPLE, None)


def window_counts(res: WindowResult) -> dict[str, Any]:
    return {
        "n_test": res.n_test,
        "n_item91_dropped": res.n_item91_dropped,
        "n_item91_clamped": res.n_item91_clamped,
        "n_gap_differs": res.n_gap_differs,
        "n_work": res.n_work,
        "work_share": res.work_share,
    }


def split_window(res: WindowResult) -> tuple[dict[str, Any], dict[str, Any]]:
    """Window results as (baseline part, chain part)."""
    base: dict[str, Any] = {"counts": window_counts(res), "models": {}}
    chain: dict[str, Any] = {"kappa": res.kappa, "models": {}}
    for m in res.models:
        part = base if m.name in BASELINES else chain
        part["models"][m.name] = asdict(m)
    iv = res.intervals
    if iv is None:
        return base, chain
    base["bootstrap"] = {"metrics": {}, "vs": {}, "vs_states": {}}
    chain["bootstrap"] = {"metrics": {}, "vs": {}, "vs_states": {}}
    base["bootstrap"]["n_bridges"] = chain["bootstrap"]["n_bridges"] = iv.n_bridges
    base["bootstrap"]["n_states"] = chain["bootstrap"]["n_states"] = iv.n_states
    for name, table in iv.metrics.items():
        part = base if name in BASELINES else chain
        part["bootstrap"]["metrics"][name] = asdict_table(table)
    for key, paired in (("vs", iv.vs), ("vs_states", iv.vs_states)):
        for against, by_model in paired.items():
            for name, table in by_model.items():
                both = against in BASELINES and name in BASELINES
                part = base if both else chain
                slot = part["bootstrap"][key].setdefault(against, {})
                slot[name] = asdict_table(table)
    return base, chain


def asdict_table(table: Mapping[str, Any]) -> dict[str, Any]:
    return {k: asdict(v) for k, v in table.items()}


def multi_dict(res: multistep.MultiResult) -> dict[str, Any]:
    return {
        "n_starts": res.n_starts,
        "n_no_outcome": res.n_no_outcome,
        "rows": {r.label: asdict(r) for r in res.rows},
    }


def origin_views(
    data: Panel, origins: Iterable[int], early: Mapping[int, Panel] | None
) -> dict[int, panel.StartView]:
    """Start views."""
    views = {}
    for o in origins:
        found = panel.restrict_dates(data, o) if early is None else early[o]
        views[o] = panel.start_view(data, found, o)
    return views


def compute(
    data: Panel, settings: Settings, early: Mapping[int, Panel] | None = None
) -> dict[str, Any]:
    """The measured run on a panel. Values are plain JSON types."""
    out: dict[str, Any] = {"schema": SCHEMA, "settings": settings.describe()}
    all_origins = sorted(set(settings.origins) | set(settings.multi_origins))
    views = origin_views(data, all_origins, early)
    main = {o: panel.transitions(data, "main", views[o]) for o in all_origins}
    base_part: dict[str, Any] = {"windows": {}, "sensitivity": {}}
    chain_part: dict[str, Any] = {"windows": {}, "sensitivity": {}, "multistep": {}}
    counts: dict[str, Any] = {"rows": len(data), "bridges": data.n_bridges}
    counts["transitions"] = {}
    for rule in RULES:
        latest = panel.transitions(data, rule)
        counts["transitions"][rule] = {
            "n": len(latest),
            "work": int(latest.work.sum()),
        }
        if rule == "main":
            continue
        for o in settings.origins:
            tr = panel.transitions(data, rule, views[o])
            res = evaluate.evaluate_origin(
                tr, o, settings.kappas, settings.control, draws=0
            )
            b, c = split_window(res)
            base_part["sensitivity"].setdefault(rule, {})[str(o)] = b
            chain_part["sensitivity"].setdefault(rule, {})[str(o)] = c
    for o in all_origins:
        split = evaluate.split_origin(main[o], o)
        fitted = evaluate.fit_models(split, settings.kappas, settings.control)
        if o in settings.origins:
            res = evaluate.evaluate_origin(
                main[o],
                o,
                settings.kappas,
                settings.control,
                settings.draws,
                settings.seed,
                fitted,
            )
            b, c = split_window(res)
            base_part["windows"][str(o)] = b
            chain_part["windows"][str(o)] = c
        if o in settings.multi_origins:
            cohort = cast(CohortModel, fitted[1]["cohort"])
            result = multistep.check_origin(data, cohort, o, views[o])
            chain_part["multistep"][str(o)] = multi_dict(result)
    out["panel"] = counts
    out["baselines"] = base_part
    out["chain"] = chain_part
    return cast(dict[str, Any], json.loads(json.dumps(out, allow_nan=False)))


def ci_block(folder: Path) -> dict[str, Any]:
    return compute(read_examples(folder), CI_SETTINGS)


def compare(expected: Any, actual: Any, tol: float, path: str = "") -> list[str]:
    """Differences between two JSON values. Integers and text must match."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        problems = []
        for key in sorted(set(expected) | set(actual)):
            where = f"{shown(path)}/{key}"
            if key not in expected:
                problems.append(f"{where} is new")
            elif key not in actual:
                problems.append(f"{where} is missing")
            else:
                wide = max(tol, RANK_TOLERANCE.get(key, 0.0))
                problems += compare(expected[key], actual[key], wide, where)
        return problems
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{shown(path)} has {len(actual)} items, expected {len(expected)}"]
        return [
            p
            for i, (e, a) in enumerate(zip(expected, actual, strict=True))
            for p in compare(e, a, tol, f"{shown(path)}[{i}]")
        ]
    got, want = shown(repr(actual)), shown(repr(expected))
    numbers = (int, float)
    both_numbers = isinstance(expected, numbers) and isinstance(actual, numbers)
    both_numbers = both_numbers and not isinstance(expected, bool)
    if both_numbers and (isinstance(expected, float) or isinstance(actual, float)):
        if abs(expected - actual) <= tol:
            return []
        return [f"{shown(path)} is {got}, expected {want} within {tol}"]
    if expected == actual and type(expected) is type(actual):
        return []
    return [f"{shown(path)} is {got}, expected {want}"]


def compare_blocks(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    problems = []
    for key in ("schema", "settings"):
        problems += compare(expected.get(key), actual.get(key), 0.0, f"/{key}")
    for section, tol in TOLERANCES.items():
        problems += compare(
            expected.get(section), actual.get(section), tol, f"/{section}"
        )
    return problems


def packaged_path() -> Path:
    return Path(str(resources.files("bridgeplan").joinpath(JSON_NAME)))


def load_packaged(path: Path | None = None) -> dict[str, Any]:
    target = path or packaged_path()
    try:
        data = json.loads(target.read_text(encoding="ascii"))
        block = data["ci"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise MeasuredError(f"{shown(target)} is not readable: {shown(repr(e))}") from e
    if not isinstance(block, dict):
        raise MeasuredError(f"{shown(target)} has no ci block")
    return block


def dump(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=1, sort_keys=True, allow_nan=False) + "\n"
