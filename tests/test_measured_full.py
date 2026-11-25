import re
from typing import Any

import pytest

from bridgeplan import fetch, full_run, measured

YEARS = list(range(fetch.FIRST_YEAR, fetch.LAST_YEAR + 1))
WORDS = {
    "until converged",
    "persistence",
    "empirical",
    "pooled",
    "cohort",
    "all",
    "no_work",
    "optimal",
    "time_limit",
    "milp_optimal",
    "fix_and_solve",
    "incumbent",
}
BASELINES = ("worst_first", "worst_first_menu", "greedy_ratio")


@pytest.fixture(scope="module")
def block() -> dict[str, Any]:
    return full_run.load_full(measured.packaged_path())


def texts(value: Any, path: str = "") -> list[tuple[str, str]]:
    if isinstance(value, dict):
        return [t for k, v in value.items() for t in texts(v, f"{path}/{k}")]
    if isinstance(value, list):
        return [t for v in value for t in texts(v, path)]
    return [(path, value)] if isinstance(value, str) else []


def test_the_block_was_made_from_the_pinned_files_with_the_fixed_settings(
    block: dict[str, Any],
) -> None:
    inputs = block["inputs"]
    pins = fetch.load_sources()
    assert inputs["years"] == YEARS
    assert inputs["sha256"] == {str(y): pins[y].sha256 for y in YEARS}
    assert inputs["zip_bytes"] == sum(pins[y].zip_bytes for y in YEARS)
    assert inputs["sample"] == full_run.FULL_SAMPLE
    assert inputs["plan_sample"] == full_run.PLAN_SAMPLE
    assert block["settings"] == measured.FULL_SETTINGS.describe()
    assert block["schema"] == measured.SCHEMA
    assert list(block["plan"]["levels"]) == [f"{v:g}" for v in full_run.PLAN_LEVELS]


def test_the_block_holds_aggregates_only(block: dict[str, Any]) -> None:
    found = texts(block)
    assert len(found) > 30
    for path, text in found:
        if path.startswith("/inputs/sha256/"):
            assert re.fullmatch(r"[0-9a-f]{64}", text)
        elif path.startswith("/run/"):
            assert path in ("/run/machine", "/run/python", "/run/numpy", "/run/highspy")
        else:
            assert text in WORDS, (path, text)


def test_the_block_agrees_with_itself(block: dict[str, Any]) -> None:
    assert full_run.compare_full(block, block) == []
    seconds = block["run"]["seconds"]
    parts = sum(seconds[k] for k in ("checks", "panels", "evaluate", "plan"))
    assert seconds["total"] == pytest.approx(parts, abs=0.3)
    assert seconds["total"] > 60
    assert block["run"]["peak_rss_bytes"] > 50_000_000
    panel = block["panel"]
    assert panel["bridges"] > 10_000
    assert panel["rows"] > panel["bridges"]


def test_every_window_scores_the_four_models_on_the_same_rows(
    block: dict[str, Any],
) -> None:
    for origin in map(str, measured.FULL_SETTINGS.origins):
        base = block["baselines"]["windows"][origin]
        chain = block["chain"]["windows"][origin]
        models = {**base["models"], **chain["models"]}
        assert sorted(models) == ["cohort", "empirical", "persistence", "pooled"]
        sizes = {m["main"]["n"] for m in models.values()}
        counts = base["counts"]
        assert sizes == {counts["n_test"] - counts["n_work"]}
        assert counts["n_test"] > 10_000
        assert {m["with_work"]["n"] for m in models.values()} == {counts["n_test"]}
        assert counts["work_share"] == pytest.approx(
            counts["n_work"] / counts["n_test"]
        )


def test_plan_values_respect_the_bound_and_the_budget(block: dict[str, Any]) -> None:
    plan = block["plan"]
    assert plan["bridges"] > 10_000
    budgets = []
    for level in plan["levels"].values():
        solver, methods = level["solver"], level["methods"]
        budgets.append(level["yearly_budget"])
        best = methods["milp"]["avoided"]["estimate"]
        assert best == pytest.approx(solver["objective"], rel=1e-9)
        assert solver["dual_bound"] is not None
        assert best <= solver["dual_bound"] * (1 + 1e-9)
        assert best >= methods["greedy_ratio"]["avoided"]["estimate"] * (1 - 1e-9)
        for name in BASELINES:
            assert methods[name]["avoided"]["estimate"] <= solver["dual_bound"]
            assert methods[name]["spend"] <= 10 * level["yearly_budget"] * (1 + 1e-9)
        assert methods["milp"]["spend"] <= 10 * level["yearly_budget"] * (1 + 1e-9)
        assert methods["do_nothing"]["spend"] == 0
        assert methods["do_nothing"]["avoided"]["estimate"] == 0
        assert solver["options_after_prune"] <= solver["options_before"]
        assert solver["options_before"] == plan["bridges"] * 2 * 10
    low, mid, high = budgets
    assert mid == pytest.approx(2 * low)
    assert high == pytest.approx(2 * mid)
