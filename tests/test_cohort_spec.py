import numpy as np

from bridgeplan.types import BridgeTable, CohortSpec, table_of
from markov_helpers import make_tr


def table(
    material: list[int], culvert: list[int], built: list[int], year: list[int]
) -> BridgeTable:
    m = len(material)
    return BridgeTable(
        rating=np.full(m, 7, dtype=np.int64),
        culvert=np.array(culvert, dtype=np.int64),
        material=np.array(material, dtype=np.int64),
        year_built=np.array(built, dtype=np.int64),
        year=np.array(year, dtype=np.int64),
    )


def test_there_are_forty_cohorts() -> None:
    spec = CohortSpec()
    assert spec.n_bands == 4
    assert spec.n_cohorts == 40


def test_age_band_edges() -> None:
    t = table(
        [1] * 5, [0] * 5, [2000, 1980, 1960, 1940, 1920], [2019, 2019, 2019, 2019, 2019]
    )
    bands = CohortSpec().cohort_of(t) % 4
    assert bands.tolist() == [0, 1, 2, 3, 3]
    t20 = table([1], [0], [1999], [2019])
    assert (CohortSpec().cohort_of(t20) % 4).tolist() == [1]


def test_material_groups() -> None:
    codes = list(range(10))
    t = table(codes, [0] * 10, [2000] * 10, [2010] * 10)
    group = CohortSpec().cohort_of(t) // 8
    assert group.tolist() == [4, 0, 0, 1, 1, 2, 2, 3, 4, 4]


def test_unknown_material_goes_to_other() -> None:
    t = table([-1, 42], [0, 0], [2000, 2000], [2010, 2010])
    assert (CohortSpec().cohort_of(t) // 8).tolist() == [4, 4]


def test_culvert_flag_changes_cohort() -> None:
    t = table([1, 1], [0, 1], [2000, 2000], [2010, 2010])
    a, b = CohortSpec().cohort_of(t)
    assert b - a == 4


def test_unknown_year_built_is_band_zero() -> None:
    t = table([1], [0], [0], [2010])
    assert CohortSpec().cohort_of(t).tolist() == [0]


def test_step_moves_into_next_band() -> None:
    t = table([1], [0], [2000], [2019])
    spec = CohortSpec()
    assert spec.cohort_of(t, 0).tolist() == [0]
    assert spec.cohort_of(t, 1).tolist() == [1]


def test_every_cohort_id_is_in_range_and_labels_are_unique() -> None:
    spec = CohortSpec()
    labels = {spec.label(c) for c in range(spec.n_cohorts)}
    assert len(labels) == 40
    assert spec.label(0) == "concrete bridge age 0 to 19"
    assert spec.label(39) == "other culvert age 60+"


def test_table_of_uses_start_side_fields() -> None:
    tr = make_tr([5], [4], [1])
    t = table_of(tr)
    assert t.rating.tolist() == [5]
    assert len(t) == 1
