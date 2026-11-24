import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from bridgeplan import metrics

P = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
Y = np.array([0, 2])
P3 = np.array([[0.6, 0.4, 0.0], [0.2, 0.3, 0.5], [0.1, 0.2, 0.7]])
Y3 = np.array([1, 0, 2])


def test_log_loss() -> None:
    assert metrics.log_loss(P, Y) == pytest.approx((np.log(2) + np.log(1.25)) / 2)


def test_log_loss_zero_hit_is_finite() -> None:
    assert np.isfinite(metrics.log_loss(np.array([[1.0, 0.0]]), np.array([1])))


def test_brier() -> None:
    assert metrics.brier(P, Y) == pytest.approx(0.22)


def test_rps() -> None:
    assert metrics.rps(P, Y) == pytest.approx(0.085)


def test_rps_needs_two_classes() -> None:
    with pytest.raises(ValueError, match="2 classes"):
        metrics.rps(np.ones((1, 1)), np.array([0]))


def test_mae_expected() -> None:
    assert metrics.mae_expected(P, Y) == pytest.approx(0.5)


def test_accuracy_and_within_one() -> None:
    assert metrics.accuracy(P3, Y3) == pytest.approx(1 / 3)
    assert metrics.within_one(P3, Y3) == pytest.approx(2 / 3)


def test_brier_binary() -> None:
    p = np.array([0.9, 0.2, 0.6])
    y = np.array([1, 0, 0])
    assert metrics.brier_binary(p, y) == pytest.approx(0.41 / 3)


def test_reliability_and_ece() -> None:
    p = np.array([0.4, 0.1, 0.3, 0.2])
    y = np.array([1, 0, 1, 0])
    table = metrics.reliability_table(p, y, bins=2)
    assert (table[0].n, table[0].mean_obs) == (2, 0.0)
    assert table[0].mean_pred == pytest.approx(0.15)
    assert (table[1].n, table[1].mean_obs) == (2, 1.0)
    assert table[1].mean_pred == pytest.approx(0.35)
    assert metrics.ece(p, y, bins=2) == pytest.approx(0.4)


def test_reliability_skips_empty_bins() -> None:
    table = metrics.reliability_table(np.array([0.1, 0.2]), np.array([0, 1]))
    assert len(table) == 2
    assert [b.n for b in table] == [1, 1]


def test_reliability_bins_must_be_positive() -> None:
    with pytest.raises(ValueError, match="bins"):
        metrics.reliability_table(np.array([0.1]), np.array([0]), bins=0)


def test_auc_hand_value() -> None:
    score = np.array([0.1, 0.4, 0.35, 0.8])
    assert metrics.auc(score, np.array([0, 0, 1, 1])) == pytest.approx(0.75)


def test_auc_ties_count_half() -> None:
    assert metrics.auc(np.array([0.5, 0.5]), np.array([0, 1])) == 0.5


def test_auc_needs_both_outcomes() -> None:
    with pytest.raises(ValueError, match="both"):
        metrics.auc(np.array([0.1, 0.2]), np.array([1, 1]))


def test_top_share_capture() -> None:
    score = np.array([0.9, 0.8, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.05, 0.01])
    y = np.zeros(10, dtype=int)
    y[[0, 2]] = 1
    assert metrics.top_share_capture(score, y, 0.1) == pytest.approx(0.5)
    assert metrics.top_share_capture(score, y, 0.2) == pytest.approx(0.5)
    assert metrics.top_share_capture(score, y, 1.0) == 1.0


def test_top_share_capture_errors() -> None:
    score = np.array([0.1, 0.2])
    with pytest.raises(ValueError, match="top"):
        metrics.top_share_capture(score, np.array([0, 1]), 0.0)
    with pytest.raises(ValueError, match="positive"):
        metrics.top_share_capture(score, np.array([0, 0]))


def test_input_checks() -> None:
    with pytest.raises(ValueError, match="no rows"):
        metrics.log_loss(np.zeros((0, 3)), np.zeros(0, dtype=int))
    with pytest.raises(ValueError, match="n values"):
        metrics.log_loss(P, np.array([0]))
    with pytest.raises(ValueError, match="0 to k"):
        metrics.log_loss(P, np.array([0, 3]))
    with pytest.raises(ValueError, match="1-d"):
        metrics.brier_binary(np.array([0.1]), np.array([0, 1]))
    with pytest.raises(ValueError, match="no rows"):
        metrics.brier_binary(np.zeros(0), np.zeros(0, dtype=int))


def dist(k: int) -> st.SearchStrategy[list[float]]:
    return st.lists(st.floats(0.001, 1.0), min_size=k, max_size=k)


def normalize(rows: list[list[float]]) -> np.ndarray:
    x = np.array(rows)
    out: np.ndarray = x / x.sum(axis=1, keepdims=True)
    return out


@given(st.lists(st.integers(0, 4), min_size=1, max_size=30))
def test_perfect_forecast_scores_zero(labels: list[int]) -> None:
    y = np.array(labels)
    p = np.eye(5)[y]
    assert metrics.log_loss(p, y) == pytest.approx(0.0, abs=1e-12)
    assert metrics.rps(p, y) == 0.0
    assert metrics.brier(p, y) == 0.0
    assert metrics.mae_expected(p, y) == 0.0
    assert metrics.accuracy(p, y) == 1.0


@given(
    st.lists(st.tuples(dist(2), st.integers(0, 1)), min_size=1, max_size=30),
)
def test_rps_is_half_brier_with_two_classes(
    data: list[tuple[list[float], int]],
) -> None:
    p = normalize([d[0] for d in data])
    y = np.array([d[1] for d in data])
    assert metrics.rps(p, y) == pytest.approx(metrics.brier(p, y) / 2)


@given(
    st.lists(st.tuples(st.floats(0, 1), st.booleans()), min_size=2, max_size=40),
)
def test_auc_and_ece_ranges(data: list[tuple[float, bool]]) -> None:
    score = np.array([d[0] for d in data])
    y = np.array([d[1] for d in data])
    assert 0 <= metrics.ece(score, y) <= 1
    if y.any() and not y.all():
        a = metrics.auc(score, y)
        assert 0 <= a <= 1
        assert metrics.auc(-score, y) == pytest.approx(1 - a)


def test_log_floor_value() -> None:
    got = metrics.log_loss(np.array([[1.0, 0.0]]), np.array([1]))
    assert got == pytest.approx(-np.log(1e-15))


def test_ece_weights_bins_by_size() -> None:
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    y = np.array([0, 0, 1, 1, 0, 1, 1])
    assert metrics.ece(p, y, bins=3) == pytest.approx(1.2 / 7)


def test_top_share_ceil_and_epsilon() -> None:
    score = np.arange(15, 0, -1, dtype=float)
    y = np.zeros(15, dtype=int)
    y[1] = 1
    assert metrics.top_share_capture(score, y, 0.1) == 1.0
    score = np.arange(30, 0, -1, dtype=float)
    y = np.zeros(30, dtype=int)
    y[2] = 1
    assert metrics.top_share_capture(score, y, 0.1) == 1.0
    y = np.zeros(30, dtype=int)
    y[3] = 1
    assert metrics.top_share_capture(score, y, 0.1) == 0.0


def test_top_share_epsilon_at_0_28() -> None:
    assert 0.28 * 25 > 7
    score = np.arange(25, 0, -1, dtype=float)
    y = np.zeros(25, dtype=int)
    y[7] = 1
    assert metrics.top_share_capture(score, y, 0.28) == 0.0
    y = np.zeros(25, dtype=int)
    y[6] = 1
    assert metrics.top_share_capture(score, y, 0.28) == 1.0


def test_rejects_non_finite_and_bad_probabilities() -> None:
    y = np.array([0])
    with pytest.raises(ValueError, match="finite"):
        metrics.log_loss(np.array([[np.nan, 1.0]]), y)
    with pytest.raises(ValueError, match="finite"):
        metrics.auc(np.array([np.inf, 0.0]), np.array([1, 0]))
    with pytest.raises(ValueError, match="0 to 1"):
        metrics.brier(np.array([[1.5, -0.5]]), y)
    with pytest.raises(ValueError, match="sum to 1"):
        metrics.brier(np.array([[0.5, 0.4]]), y)
    with pytest.raises(ValueError, match="0 to 1"):
        metrics.brier_binary(np.array([1.2]), np.array([1]))
    with pytest.raises(ValueError, match="n values"):
        metrics.brier(np.array([[0.5, 0.5]]), np.array([[0]]))
    with pytest.raises(ValueError, match="1-d"):
        metrics.auc(np.array([0.1, 0.2]), np.array([[0, 1]]))


def test_auc_accepts_scores_outside_unit_interval() -> None:
    assert metrics.auc(np.array([-5.0, 7.0]), np.array([0, 1])) == 1.0


def test_row_values_means_match_scores() -> None:
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.ones(10), size=200)
    y = rng.integers(0, 10, 200)
    rows = metrics.row_values(p, y)
    assert set(rows) == set(metrics.ROW_METRICS)
    assert rows["log_loss"].mean() == pytest.approx(metrics.log_loss(p, y))
    assert rows["rps"].mean() == pytest.approx(metrics.rps(p, y))
    assert rows["brier"].mean() == pytest.approx(metrics.brier(p, y))
    assert rows["mae"].mean() == pytest.approx(metrics.mae_expected(p, y))
    assert rows["accuracy"].mean() == pytest.approx(metrics.accuracy(p, y))
    assert rows["within_one"].mean() == pytest.approx(metrics.within_one(p, y))


def test_row_values_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        metrics.row_values(np.full((2, 3), 0.5), np.array([0, 1]))


def test_top_share_capture_ties_count_in_proportion() -> None:
    score = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    assert metrics.top_share_capture(score, y, 0.3) == pytest.approx(
        (1 + 2 * 1 / 4) / 2
    )


def test_top_share_capture_all_tied_is_the_share() -> None:
    score = np.ones(20)
    y = np.zeros(20, dtype=int)
    y[:5] = 1
    assert metrics.top_share_capture(score, y, 0.1) == pytest.approx(0.1)


def test_row_values_needs_two_classes() -> None:
    with pytest.raises(ValueError, match="2 classes"):
        metrics.row_values(np.ones((2, 1)), np.array([0, 0]))
