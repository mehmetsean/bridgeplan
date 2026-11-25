import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from bridgeplan.safe_text import shown

ASSUMPTIONS_FILE = Path(__file__).parent / "data" / "assumptions.json"
VERSION = 1

NOTES = {
    "tail_years": "Years after the plan counted in risk. An assumption, no source.",
    "rehab_ratio": "Rehab cost over replacement cost, the ratio FHWA uses.",
    "plan_sample": "Share of 2025 bridges in the plan, chosen by hash.",
    "budget_levels": "Multiples of the base budget, which replaces every poor bridge.",
    "time_limit": "MILP time limit in seconds.",
    "gap": "MILP relative gap.",
    "seed": "Solver seed.",
    "min_cases": "Fewest cases for an empirical action effect.",
    "replace_fallback": "Rating after replacement below min_cases.",
    "rehab_fallback": "Rating after rehabilitation below min_cases.",
}


@dataclass(frozen=True)
class Assumptions:
    tail_years: int = 10
    rehab_ratio: float = 0.68
    plan_sample: float = 0.05
    budget_levels: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0)
    time_limit: float = 300.0
    gap: float = 1e-4
    seed: int = 1
    min_cases: int = 500
    replace_fallback: int = 9
    rehab_fallback: int = 7

    def __post_init__(self) -> None:
        floats = {
            "rehab_ratio": self.rehab_ratio,
            "plan_sample": self.plan_sample,
            "time_limit": self.time_limit,
            "gap": self.gap,
        }
        if not isinstance(self.budget_levels, tuple | list):
            raise ValueError(
                f"budget_levels must be a list, got {shown(repr(self.budget_levels))}"
            )
        for name, value in (
            *floats.items(),
            *(("budget_levels", v) for v in self.budget_levels),
        ):
            as_float(name, value)
        if self.tail_years < 0:
            raise ValueError("tail_years must be 0 or more")
        if not 0 < self.rehab_ratio < 1:
            raise ValueError("rehab_ratio must be above 0 and below 1")
        if not 0 < self.plan_sample <= 1:
            raise ValueError("plan_sample must be above 0 and at most 1")
        if not self.budget_levels or min(self.budget_levels) <= 0:
            raise ValueError(
                "budget_levels must be a non-empty list of positive numbers"
            )
        if self.time_limit <= 0:
            raise ValueError("time_limit must be above 0")
        if self.gap < 0:
            raise ValueError("gap must be 0 or more")
        if self.min_cases < 1:
            raise ValueError("min_cases must be 1 or more")
        for name in ("replace_fallback", "rehab_fallback"):
            if not 0 <= getattr(self, name) <= 9:
                raise ValueError(f"{name} must be a rating from 0 to 9")


def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"assumptions: duplicate key {shown(repr(key))}")
        out[key] = value
    return out


def as_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {shown(repr(value))}")
    try:
        out = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite, got a huge number") from None
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {shown(repr(value))}")
    return out


def number(name: str, value: Any, whole: bool) -> Any:
    if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)):
        kind = "a whole number" if whole else "a number"
        raise ValueError(f"{name} must be {kind}, got {shown(repr(value))}")
    return value if whole else as_float(name, value)


def read_assumptions(text: str) -> Assumptions:
    try:
        top = json.loads(text, object_pairs_hook=no_duplicates)
    except json.JSONDecodeError as e:
        raise ValueError(f"assumptions: bad json ({e})") from e
    except RecursionError:
        raise ValueError("assumptions: json is nested too deeply") from None
    if not isinstance(top, dict) or set(top) != {"version", "assumptions"}:
        raise ValueError("assumptions: top level must have version and assumptions")
    version = top["version"]
    if type(version) is not int or version != VERSION:
        raise ValueError(
            f"assumptions: version must be {VERSION}, got {shown(repr(top['version']))}"
        )
    body = top["assumptions"]
    names = [f.name for f in fields(Assumptions)]
    if not isinstance(body, dict) or set(body) != set(names):
        raise ValueError(f"assumptions: keys must be {names}")
    values: dict[str, Any] = {}
    defaults = Assumptions()
    for name in names:
        entry = body[name]
        if not isinstance(entry, dict) or set(entry) != {"value", "note"}:
            raise ValueError(f"assumptions: {name} must have value and note")
        if not isinstance(entry["note"], str):
            raise ValueError(f"assumptions: {name} note must be text")
        values[name] = typed(name, entry["value"], getattr(defaults, name))
    return Assumptions(**values)


def typed(name: str, value: Any, default: Any) -> Any:
    if isinstance(default, tuple):
        if not isinstance(value, list):
            raise ValueError(f"{name} must be a list, got {shown(repr(value))}")
        return tuple(number(name, v, False) for v in value)
    return number(name, value, isinstance(default, int))


def load_assumptions(path: Path = ASSUMPTIONS_FILE) -> Assumptions:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise ValueError(f"{shown(path.name)}: not utf-8 text ({e})") from e
    return read_assumptions(text)


def dump_assumptions(a: Assumptions) -> str:
    body = {}
    for f in fields(Assumptions):
        value = getattr(a, f.name)
        body[f.name] = {
            "value": list(value) if isinstance(value, tuple) else value,
            "note": NOTES[f.name],
        }
    return json.dumps({"version": VERSION, "assumptions": body}, indent=2) + "\n"


def write_assumptions(a: Assumptions, path: Path) -> None:
    path.write_text(dump_assumptions(a), encoding="utf-8")
