import re
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan.options import (
    PLAN_YEARS,
    REHAB,
    REPLACE,
    Options,
    base_budget,
    budgets,
    build_options,
    prune,
)
from bridgeplan.plan_inputs import load_unit_costs
from bridgeplan.risk import ActionEffect
from bridgeplan.types import N_STATES, BridgeTable, CohortModel, MarkovModel
from plan_helpers import (
    chain,
    cohort_model,
    down_matrix,
    effects,
    plan_table,
    point,
)

COSTS = load_unit_costs()
RISK0 = 100 * sum(1 - 0.5**k for k in range(1, 11))
P_FIVE_DROPS = 1 / 32 + 7 / 64 + 29 / 128 + 93 / 256 + 1 / 2
AFTER9 = 100 * P_FIVE_DROPS
AFTER_MIXED = 100 * (0.5 + 0.5 * P_FIVE_DROPS + 0.5 * 9)


def build(
    model: MarkovModel | CohortModel,
    table: BridgeTable,
    replace_effect: ActionEffect,
    rehab_effect: ActionEffect,
    tail: int = 0,
) -> Options:
    return build_options(
        model,
        table,
        effects(replace_effect, rehab_effect),
        COSTS,
        2026,
        tail,
        0.68,
    )


def one(opts: Options, bridge: int, action: int, year: int) -> tuple[float, float]:
    hit = (opts.bridge == bridge) & (opts.action == action) & (opts.year == year)
    assert hit.sum() == 1
    return float(opts.cost[hit][0]), float(opts.benefit[hit][0])


def test_replace_in_year_one_hand_value() -> None:
    table = plan_table([5], [100.0])
    opts = build(chain(down_matrix(0.5)), table, point(9), point(7))
    cost, benefit = one(opts, 0, REPLACE, 1)
    assert benefit == pytest.approx(RISK0 - AFTER9)
    assert cost == pytest.approx(264791.94)


def test_rehab_cost_is_the_ratio_times_replacement() -> None:
    table = plan_table([5], [100.0])
    opts = build(chain(down_matrix(0.5)), table, point(9), point(7))
    assert one(opts, 0, REHAB, 3)[0] == pytest.approx(180058.5192)


def test_non_nhs_bridge_uses_the_other_column() -> None:
    table = plan_table([5], [100.0], nhs=[0])
    opts = build(chain(down_matrix(0.5)), table, point(9), point(7))
    assert one(opts, 0, REPLACE, 1)[0] == pytest.approx(231423.85)


def test_last_plan_year_with_no_tail_counts_one_year() -> None:
    table = plan_table([5], [100.0])
    opts = build(chain(down_matrix(0.5)), table, point(9), point(7))
    assert one(opts, 0, REPLACE, 10)[1] == pytest.approx(99.90234375)


def test_mixed_effect_hand_value() -> None:
    mixed = ActionEffect(np.array([0, 0, 0, 0.5, 0, 0, 0, 0, 0, 0.5]), 900, False)
    assert mixed.probs.sum() == 1.0
    table = plan_table([5], [100.0])
    opts = build(chain(down_matrix(0.5)), table, point(9), mixed)
    assert one(opts, 0, REHAB, 1)[1] == pytest.approx(RISK0 - AFTER_MIXED)


def test_tail_years_add_risk_after_the_plan() -> None:
    table = plan_table([5], [100.0])
    short = build(chain(down_matrix(0.5)), table, point(9), point(7), tail=0)
    longer = build(chain(down_matrix(0.5)), table, point(9), point(7), tail=5)
    assert one(longer, 0, REPLACE, 1)[1] > one(short, 0, REPLACE, 1)[1]


def test_replacement_resets_the_cohort_age() -> None:
    model = cohort_model(np.tile(np.eye(N_STATES), (40, 1, 1)))
    old = plan_table([5], [100.0], built=[1900])
    spec = model.spec
    cohort = int(spec.cohort_of(old)[0])
    matrices = model.matrices.copy()
    matrices[cohort] = down_matrix(0.5)
    model = cohort_model(matrices)
    opts = build(model, old, point(9), point(9))
    assert one(opts, 0, REPLACE, 1)[1] == pytest.approx(RISK0)
    assert one(opts, 0, REHAB, 1)[1] == pytest.approx(RISK0 - AFTER9)


def test_table_without_plan_fields_is_refused() -> None:
    bare = replace(plan_table([5], [100.0]), deck_area=None)
    with pytest.raises(
        ValueError, match=re.escape("table needs deck_area, nhs and state")
    ):
        build(chain(down_matrix(0.5)), bare, point(9), point(7))


def test_options_cover_every_bridge_action_and_year() -> None:
    table = plan_table([5, 3, 8], [100.0, 50.0, 70.0])
    opts = build(chain(down_matrix(0.3)), table, point(9), point(7))
    assert len(opts) == 3 * 2 * PLAN_YEARS
    assert sorted(set(opts.year.tolist())) == list(range(1, PLAN_YEARS + 1))


@given(
    rating=st.integers(0, 9),
    rate=st.floats(0.01, 0.9),
    year=st.integers(1, PLAN_YEARS),
    tail=st.integers(0, 6),
    area=st.floats(1, 5000),
)
@settings(max_examples=60, deadline=None)
def test_benefit_is_not_negative_when_the_action_is_better(
    rating: int, rate: float, year: int, tail: int, area: float
) -> None:
    table = plan_table([rating], [area])
    opts = build(chain(down_matrix(rate)), table, point(9), point(max(rating, 7)), tail)
    for action in (REPLACE, REHAB):
        assert one(opts, 0, action, year)[1] >= -1e-9


@given(
    rating=st.integers(0, 9),
    rate=st.floats(0.05, 0.9),
    scale=st.floats(0.5, 20),
)
@settings(max_examples=30, deadline=None)
def test_benefit_scales_with_deck_area(rating: int, rate: float, scale: float) -> None:
    model = chain(down_matrix(rate))
    small = build(model, plan_table([rating], [10.0]), point(9), point(7))
    large = build(model, plan_table([rating], [10.0 * scale]), point(9), point(7))
    assert np.allclose(large.benefit, small.benefit * scale)
    assert np.allclose(large.cost, small.cost * scale)


def make(rows: list[tuple[int, int, int, float, float]]) -> Options:
    cols = list(zip(*rows, strict=True))
    return Options(
        bridge=np.array(cols[0], dtype=np.int64),
        action=np.array(cols[1], dtype=np.int64),
        year=np.array(cols[2], dtype=np.int64),
        cost=np.array(cols[3]),
        benefit=np.array(cols[4]),
    )


def rows_of(opts: Options) -> set[tuple[int, int, int, float, float]]:
    return set(
        zip(
            opts.bridge.tolist(),
            opts.action.tolist(),
            opts.year.tolist(),
            opts.cost.tolist(),
            opts.benefit.tolist(),
            strict=True,
        )
    )


def test_prune_hand_cases() -> None:
    opts = make(
        [
            (0, 0, 1, 10, 5),
            (0, 1, 1, 6, 5),
            (0, 0, 2, 10, 8),
            (0, 1, 2, 6, 3),
            (1, 0, 1, 4, 0),
            (1, 1, 1, 4, -2),
            (2, 0, 3, 5, 4),
            (2, 1, 3, 5, 4),
            (3, 0, 1, 1, 5),
            (3, 1, 1, 2, 4),
            (3, 2, 1, 3, 6),
        ]
    )
    got = rows_of(prune(opts))
    assert got == {
        (0, 1, 1, 6, 5),
        (0, 0, 2, 10, 8),
        (0, 1, 2, 6, 3),
        (2, 0, 3, 5, 4),
        (3, 0, 1, 1, 5),
        (3, 2, 1, 3, 6),
    }


def test_prune_empty_and_all_useless() -> None:
    assert len(prune(make([(0, 0, 1, 5, 0), (0, 1, 1, 2, -1)]))) == 0


option_rows = st.lists(
    st.tuples(
        st.integers(0, 3),
        st.integers(0, 2),
        st.integers(1, 3),
        st.integers(1, 6).map(float),
        st.integers(-2, 6).map(float),
    ),
    max_size=30,
)


def best_within(opts: Options, bridge: int, year: int, cap: float) -> float:
    hit = (opts.bridge == bridge) & (opts.year == year) & (opts.cost <= cap)
    return float(max([0.0, *opts.benefit[hit].tolist()]))


@given(option_rows)
@settings(max_examples=80, deadline=None)
def test_prune_keeps_the_best_option_at_every_budget(
    rows: list[tuple[int, int, int, float, float]],
) -> None:
    opts = make(rows) if rows else make([(0, 0, 1, 1.0, 0.0)])
    kept = prune(opts)
    for bridge in range(4):
        for year in range(1, 4):
            for cap in range(1, 7):
                assert best_within(kept, bridge, year, cap) == best_within(
                    opts, bridge, year, cap
                )
    assert (kept.benefit > 0).all()


@given(option_rows)
@settings(max_examples=80, deadline=None)
def test_prune_is_idempotent_and_leaves_no_dominated_option(
    rows: list[tuple[int, int, int, float, float]],
) -> None:
    opts = make(rows) if rows else make([(0, 0, 1, 1.0, 0.0)])
    once = prune(opts)
    assert rows_of(prune(once)) == rows_of(once)
    seen: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for b, _, y, c, g in rows_of(once):
        seen.setdefault((b, y), []).append((c, g))
    for group in seen.values():
        for c, g in group:
            assert not any(
                c2 <= c and g2 >= g and (c2, g2) != (c, g) for c2, g2 in group
            )


def test_base_budget_hand_value() -> None:
    cost = np.array([100.0, 200.0, 300.0, 400.0])
    rating = np.array([3, 4, 5, 9])
    assert base_budget(cost, rating) == pytest.approx(30.0)
    assert base_budget(cost, np.array([5, 6, 7, 9])) == 0.0


def test_budgets_hand_value() -> None:
    got = budgets(30.0, 0.5)
    assert got.shape == (PLAN_YEARS,)
    assert (got == 15.0).all()


@given(
    base=st.floats(0, 1e9),
    level=st.floats(0.01, 5),
    factor=st.floats(0.1, 10),
)
@settings(max_examples=60, deadline=None)
def test_budgets_scale_linearly(base: float, level: float, factor: float) -> None:
    assert np.allclose(budgets(base, level * factor), budgets(base, level) * factor)
    assert np.allclose(budgets(base * factor, level), budgets(base, level) * factor)
    assert budgets(base, 2 * level).sum() == pytest.approx(
        2 * budgets(base, level).sum()
    )


@pytest.mark.parametrize("ratio", [0.0, -0.1, 1.5, float("nan")])
def test_build_options_rejects_a_bad_rehab_ratio(ratio: float) -> None:
    table = plan_table([5], [100.0])
    with pytest.raises(
        ValueError,
        match=re.escape(f"rehab_ratio must be above 0 and at most 1, got {ratio!r}"),
    ):
        build_options(
            chain(down_matrix(0.5)),
            table,
            effects(point(9), point(7)),
            COSTS,
            2026,
            0,
            ratio,
        )


def test_rehab_ratio_one_costs_the_same_as_replacement() -> None:
    table = plan_table([5], [100.0])
    opts = build_options(
        chain(down_matrix(0.5)),
        table,
        effects(point(9), point(7)),
        COSTS,
        2026,
        0,
        1.0,
    )
    assert one(opts, 0, REHAB, 1)[0] == one(opts, 0, REPLACE, 1)[0]


@pytest.mark.parametrize("level", [0.0, -1.0, float("inf"), float("nan")])
def test_budgets_rejects_a_bad_level(level: float) -> None:
    with pytest.raises(
        ValueError,
        match=re.escape(f"level must be above 0 and finite, got {level!r}"),
    ):
        budgets(30.0, level)
