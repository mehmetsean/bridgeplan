import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bridgeplan import bootstrap


def test_codes_are_dense() -> None:
    codes = bootstrap.cluster_codes(np.array([7, 3, 7, 9]))
    assert codes.tolist() == [1, 0, 1, 2]


def test_estimate_is_the_plain_mean() -> None:
    x = np.array([1.0, 2.0, 6.0, 3.0])
    out = bootstrap.bootstrap_means({"x": x}, np.array([0, 1, 2, 3]), draws=50)
    assert out["x"].estimate == pytest.approx(3.0)


def test_constant_values_give_a_point_interval() -> None:
    x = np.full(30, 2.5)
    out = bootstrap.bootstrap_means({"x": x}, np.arange(30), draws=100)
    assert out["x"].lower == pytest.approx(2.5)
    assert out["x"].upper == pytest.approx(2.5)


def test_interval_covers_the_mean_of_normal_data() -> None:
    x = np.random.default_rng(1).normal(10, 2, 400)
    out = bootstrap.bootstrap_means({"x": x}, np.arange(400), draws=1000)["x"]
    se = 2 / 20
    assert out.lower < out.estimate < out.upper
    assert out.upper - out.lower == pytest.approx(2 * 1.96 * se, rel=0.25)


def test_same_seed_same_result_other_seed_differs() -> None:
    x = np.random.default_rng(2).random(200)
    c = np.arange(200) // 4
    a = bootstrap.bootstrap_means({"x": x}, c, draws=200, seed=5)
    b = bootstrap.bootstrap_means({"x": x}, c, draws=200, seed=5)
    d = bootstrap.bootstrap_means({"x": x}, c, draws=200, seed=6)
    assert a == b
    assert a != d


def test_columns_share_draws() -> None:
    x = np.random.default_rng(3).random(100)
    out = bootstrap.bootstrap_means({"a": x, "b": 2 * x}, np.arange(100), draws=100)
    assert out["b"].lower == pytest.approx(2 * out["a"].lower)
    assert out["b"].upper == pytest.approx(2 * out["a"].upper)


def test_chunks_do_not_change_the_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.random.default_rng(4).random(60)
    c = np.arange(60)
    whole = bootstrap.bootstrap_means({"x": x}, c, draws=64)
    monkeypatch.setattr(bootstrap, "CHUNK_CELLS", 120)
    assert bootstrap.bootstrap_means({"x": x}, c, draws=64) == whole


def test_clustering_widens_the_interval() -> None:
    rng = np.random.default_rng(5)
    group = rng.normal(0, 1, 50)
    x = np.repeat(group, 20) + rng.normal(0, 0.1, 1000)
    alone = bootstrap.bootstrap_means({"x": x}, np.arange(1000), draws=500)["x"]
    joined = bootstrap.bootstrap_means({"x": x}, np.repeat(np.arange(50), 20), 500)["x"]
    assert joined.upper - joined.lower > 3 * (alone.upper - alone.lower)


def test_two_clusters_stay_inside_the_value_range() -> None:
    x = np.array([0.0, 1.0])
    out = bootstrap.bootstrap_means({"x": x}, np.array([0, 1]), draws=2000)
    assert 0.0 <= out["x"].lower <= out["x"].upper <= 1.0


@pytest.mark.parametrize(
    ("values", "clusters", "draws", "text"),
    [
        ({}, np.array([0]), 10, "no values"),
        ({"x": np.array([])}, np.array([], dtype=int), 10, "no rows"),
        ({"x": np.ones(3), "y": np.ones(2)}, np.arange(3), 10, "same length"),
        ({"x": np.ones(3)}, np.arange(2), 10, "one cluster code"),
        ({"x": np.ones(3)}, np.arange(4), 10, "one cluster code"),
        ({"x": np.array([1.0, np.nan])}, np.arange(2), 10, "finite"),
        ({"x": np.ones(3)}, np.arange(3), 0, "draws"),
    ],
)
def test_bad_input(
    values: dict[str, np.ndarray], clusters: np.ndarray, draws: int, text: str
) -> None:
    with pytest.raises(ValueError, match=text):
        bootstrap.bootstrap_means(values, clusters, draws=draws)


def test_all_draws_empty_is_an_error() -> None:
    for seed in range(200):
        try:
            bootstrap.bootstrap_means(
                {"x": np.ones(1)}, np.array([0]), draws=1, seed=seed
            )
        except ValueError as e:
            assert "no draw" in str(e)
            return
    raise AssertionError("no seed gave an empty draw")


def test_empty_draws_are_skipped() -> None:
    x = np.array([1.0, 3.0])
    out = bootstrap.bootstrap_means({"x": x}, np.array([0, 0]), draws=300)["x"]
    assert out.lower == pytest.approx(2.0)
    assert out.upper == pytest.approx(2.0)


@settings(max_examples=40, deadline=None)
@given(
    x=st.lists(st.floats(-1e3, 1e3), min_size=5, max_size=60),
    groups=st.integers(2, 10),
    seed=st.integers(0, 10**6),
)
def test_lower_at_most_upper_and_deterministic(
    x: list[float], groups: int, seed: int
) -> None:
    values = np.array(x)
    clusters = np.arange(len(x)) % groups
    a = bootstrap.bootstrap_means({"x": values}, clusters, draws=60, seed=seed)["x"]
    b = bootstrap.bootstrap_means({"x": values}, clusters, draws=60, seed=seed)["x"]
    assert a.lower <= a.upper
    assert a == b
    assert min(x) - 1e-9 <= a.lower
    assert a.upper <= max(x) + 1e-9


def test_default_draws_is_one_thousand() -> None:
    assert bootstrap.DRAWS == 1000
    x = np.random.default_rng(4).random(60)
    c = np.arange(60) // 3
    assert bootstrap.bootstrap_means({"x": x}, c) == bootstrap.bootstrap_means(
        {"x": x}, c, draws=1000
    )
    assert bootstrap.bootstrap_means({"x": x}, c) != bootstrap.bootstrap_means(
        {"x": x}, c, draws=999
    )


def test_many_chunks_give_the_same_result_as_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = np.random.default_rng(5).random(60)
    c = np.arange(60) // 3
    one = bootstrap.bootstrap_means({"x": x}, c, draws=50)
    monkeypatch.setattr(bootstrap, "CHUNK_CELLS", 3 * 20)
    three = bootstrap.bootstrap_means({"x": x}, c, draws=50)
    monkeypatch.setattr(bootstrap, "CHUNK_CELLS", 1)
    each = bootstrap.bootstrap_means({"x": x}, c, draws=50)
    assert three == one
    assert each == one
