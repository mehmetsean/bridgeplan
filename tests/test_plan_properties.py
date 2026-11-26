import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan.baselines import greedy_ratio, worst_first, worst_first_menu
from bridgeplan.options import Options, Plan, plan_spend, prune
from bridgeplan.plan import SolveSettings, solve_lp, solve_milp
from solve_helpers import brute_force, full_options

EXACT = SolveSettings(time_limit=60.0, gap=0.0, seed=1)
TOL = 1e-6
MAX_BRIDGES = 4
MAX_YEARS = 3


@st.composite
def instances(draw: st.DrawFn) -> tuple[Options, list[float], np.ndarray, np.ndarray]:
    n = draw(st.integers(1, MAX_BRIDGES))
    years = draw(st.integers(1, MAX_YEARS))
    size = (2, years, n)
    cost = np.array(
        draw(
            st.lists(st.integers(1, 6), min_size=2 * years * n, max_size=2 * years * n)
        )
    )
    gain = np.array(
        draw(
            st.lists(st.integers(0, 9), min_size=2 * years * n, max_size=2 * years * n)
        )
    )
    money = draw(st.lists(st.integers(0, 12), min_size=years, max_size=years))
    rating = np.array(
        draw(st.lists(st.integers(0, 9), min_size=n * years, max_size=n * years))
    )
    area = np.array(
        draw(st.lists(st.integers(1, 3), min_size=n, max_size=n)), dtype=float
    )
    options = full_options(cost.reshape(size), gain.reshape(size), n, years)
    return options, [float(m) for m in money], rating.reshape(n, years), area


def feasible(options: Options, plan: Plan, money: list[float]) -> bool:
    bridges = options.bridge[plan.chosen]
    spend = plan_spend(options, plan, len(money))
    return len(set(bridges.tolist())) == len(bridges) and bool(
        (spend <= np.array(money) + TOL).all()
    )


@given(instances())
@settings(max_examples=150, deadline=None)
def test_milp_matches_brute_force_and_beats_every_baseline(
    case: tuple[Options, list[float], np.ndarray, np.ndarray],
) -> None:
    options, money, rating, area = case
    menu = prune(options)
    got = solve_milp(options, money, EXACT)
    assert got.status == "optimal"
    assert feasible(options, got.plan, money)
    assert abs(got.objective - brute_force(options, money)) <= TOL
    pruned = solve_milp(menu, money, EXACT)
    assert abs(pruned.objective - got.objective) <= TOL
    plans = [
        worst_first(options, money, rating, area),
        worst_first_menu(menu, money, rating, area),
        greedy_ratio(menu, money),
    ]
    for plan in plans:
        assert got.objective >= plan.objective - TOL
        assert got.dual_bound >= plan.objective - TOL
    assert feasible(options, plans[0], money)
    assert feasible(menu, plans[1], money)
    assert feasible(menu, plans[2], money)
    assert solve_lp(options, money).bound >= got.objective - TOL


@given(
    st.integers(2, 8),
    st.integers(1, 3),
    st.integers(0, 10_000),
)
@settings(max_examples=60, deadline=None)
def test_a_basic_lp_solution_has_at_most_t_fractional_bridges(
    n: int, years: int, seed: int
) -> None:
    rng = np.random.default_rng(seed)
    cost = rng.uniform(1, 10, size=(2, years, n))
    gain = cost * rng.uniform(0.5, 1.5, size=cost.shape)
    options = full_options(cost, gain, n, years)
    money = [float(cost.sum() / (2 * years * 5))] * years
    lp = solve_lp(options, money)
    assert lp.basic
    assert lp.fractional <= years


def test_the_fractional_count_property_is_not_empty() -> None:
    rng = np.random.default_rng(3)
    cost = rng.uniform(1, 10, size=(2, 2, 8))
    options = full_options(cost, cost * rng.uniform(0.5, 1.5, size=cost.shape), 8, 2)
    lp = solve_lp(options, [float(cost.sum() / 20)] * 2)
    assert 1 <= lp.fractional <= 2
