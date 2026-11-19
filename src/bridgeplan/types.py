from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]
SmallArray = NDArray[np.integer[Any]]
TextArray = NDArray[np.bytes_]
NARROW: dict[str, np.dtype[Any]] = {
    "bridge": np.dtype(np.int32),
    "year": np.dtype(np.int16),
    "month": np.dtype(np.int8),
    "rating": np.dtype(np.int8),
    "culvert": np.dtype(np.int8),
    "year_built": np.dtype(np.int16),
    "reconstructed": np.dtype(np.int16),
    "frequency": np.dtype(np.int16),
    "material": np.dtype(np.int8),
    "length": np.dtype(np.int32),
    "deck_width": np.dtype(np.int16),
    "approach_width": np.dtype(np.int16),
    "nhs": np.dtype(np.int8),
    "file_year": np.dtype(np.int16),
}
STATE_TYPE = np.dtype("S3")
STRUCTURE_TYPE = np.dtype("S15")
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

N_STATES = 10
POOR_MAX = 4
FAIR_MAX = 6
MAX_GAP_YEARS = 4


def class_of(rating: int) -> str:
    if not 0 <= rating < N_STATES:
        raise ValueError(f"rating must be 0 to 9, got {rating}")
    if rating <= POOR_MAX:
        return "poor"
    if rating <= FAIR_MAX:
        return "fair"
    return "good"


def gap_years(months: int) -> int | None:
    if months < 6 or months > 12 * MAX_GAP_YEARS + 5:
        return None
    return (months - 6) // 12 + 1


@dataclass(frozen=True, slots=True)
class BridgeKey:
    state: str
    structure: str


@dataclass(frozen=True)
class Transition:
    key: BridgeKey
    start_rating: int
    end_rating: int
    gap: int
    end_year: int


@dataclass(frozen=True)
class Counts:
    by_year: Mapping[int, Mapping[str, int]]

    def get(self, year: int, reason: str) -> int:
        return self.by_year.get(year, {}).get(reason, 0)

    def total(self, reason: str) -> int:
        return sum(r.get(reason, 0) for r in self.by_year.values())

    def reasons(self) -> list[str]:
        names = {name for r in self.by_year.values() for name in r}
        return sorted(names)

    def lines(self) -> list[str]:
        out = []
        for year in sorted(self.by_year):
            parts = [f"{k}={v}" for k, v in sorted(self.by_year[year].items())]
            out.append(f"{year}: " + ", ".join(parts))
        return out


@dataclass(frozen=True)
class Panel:
    key_state: TextArray = field(repr=False)
    key_structure: TextArray = field(repr=False)
    bridge: SmallArray
    year: SmallArray
    month: SmallArray
    rating: SmallArray
    culvert: SmallArray
    year_built: SmallArray
    reconstructed: SmallArray
    frequency: SmallArray
    material: SmallArray
    length: SmallArray
    deck_width: SmallArray
    approach_width: SmallArray
    nhs: SmallArray
    file_year: SmallArray
    counts: Counts
    sample: float
    max_file_year: int | None

    def __len__(self) -> int:
        return len(self.bridge)

    @property
    def n_bridges(self) -> int:
        return len(self.key_state)

    @property
    def keys(self) -> tuple[BridgeKey, ...]:
        return tuple(
            BridgeKey(s.decode("latin-1"), t.decode("latin-1"))
            for s, t in zip(
                self.key_state.tolist(), self.key_structure.tolist(), strict=True
            )
        )

    def months(self) -> IntArray:
        return self.year.astype(np.int64) * 12 + self.month

    def lookup(self) -> dict[tuple[BridgeKey, int], int]:
        keys = self.keys
        months = self.months()
        return {
            (keys[b], int(m)): i
            for i, (b, m) in enumerate(
                zip(self.bridge.tolist(), months.tolist(), strict=True)
            )
        }


@dataclass(frozen=True)
class Transitions:
    rule: str
    bridge: IntArray
    start_rating: IntArray
    end_rating: IntArray
    gap: IntArray
    start_year: IntArray
    end_year: IntArray
    culvert: IntArray
    material: IntArray
    year_built: IntArray
    frequency: IntArray
    work: BoolArray
    new_built: BoolArray
    new_reconstructed: BoolArray
    deck_area: FloatArray
    nhs: IntArray
    state: TextArray
    counts: Counts

    def __len__(self) -> int:
        return len(self.bridge)

    @property
    def leaves_zero(self) -> BoolArray:
        zero: BoolArray = self.start_rating == 0
        leaves: BoolArray = self.end_rating > 0
        return zero & leaves


PROB_FLOOR = 1e-6


def floor_rows(x: FloatArray, floor: float = PROB_FLOOR) -> FloatArray:
    y: FloatArray = np.maximum(x, floor)
    out: FloatArray = y / y.sum(axis=1, keepdims=True)
    return out


def check_ratings(x: IntArray) -> None:
    if len(x) and (x.min() < 0 or x.max() >= N_STATES):
        raise ValueError(f"ratings must be 0 to {N_STATES - 1}")


MATERIAL_GROUPS = (4, 0, 0, 1, 1, 2, 2, 3, 4, 4)
MATERIAL_NAMES = ("concrete", "steel", "prestressed", "wood", "other")
POOR_STATES = POOR_MAX + 1


@dataclass(frozen=True)
class BridgeTable:
    rating: IntArray
    culvert: IntArray
    material: IntArray
    year_built: IntArray
    year: IntArray
    deck_area: FloatArray | None = None
    nhs: IntArray | None = None
    state: TextArray | None = None

    def __len__(self) -> int:
        return len(self.rating)


def table_of(tr: Transitions) -> BridgeTable:
    return BridgeTable(
        rating=tr.start_rating,
        culvert=tr.culvert,
        material=tr.material,
        year_built=tr.year_built,
        year=tr.start_year,
        deck_area=tr.deck_area,
        nhs=tr.nhs,
        state=tr.state,
    )


@dataclass(frozen=True)
class MarkovModel:
    matrix: FloatArray
    loglik: float
    objective: float
    iterations: int
    converged: bool
    start_diff: float
    n_used: int
    n_left_zero: int
    n_zero_prob: int

    def predict_proba(self, tr: Transitions, gap: IntArray) -> FloatArray:
        check_ratings(tr.start_rating)
        out = np.zeros((len(gap), N_STATES))
        clipped = np.clip(gap, 1, MAX_GAP_YEARS)
        for g in np.unique(clipped):
            rows = clipped == g
            power = np.linalg.matrix_power(self.matrix, int(g))
            out[rows] = power[tr.start_rating[rows]]
        return floor_rows(out)

    def propagate(self, table: BridgeTable, years: int) -> FloatArray:
        check_years(years)
        check_ratings(table.rating)
        dist = np.eye(N_STATES)[table.rating]
        out = np.zeros((len(table), years, N_STATES))
        for k in range(years):
            dist = dist @ self.matrix
            out[:, k] = dist
        return out


def check_years(years: int) -> None:
    if years < 1:
        raise ValueError(f"years must be at least 1, got {years}")


@dataclass(frozen=True)
class CohortSpec:
    age_edges: tuple[int, ...] = (20, 40, 60)
    min_transitions: int = 100

    @property
    def n_bands(self) -> int:
        return len(self.age_edges) + 1

    @property
    def n_cohorts(self) -> int:
        return len(MATERIAL_NAMES) * 2 * self.n_bands

    def cohort_of(self, table: BridgeTable, step: int = 0) -> IntArray:
        known = table.year_built > 0
        age = np.where(known, table.year + step - table.year_built, 0)
        band = np.searchsorted(np.array(self.age_edges), age, side="right")
        code = np.clip(table.material, 0, len(MATERIAL_GROUPS) - 1)
        group = np.array(MATERIAL_GROUPS)[code]
        is_culvert = (table.culvert != 0).astype(np.int64)
        out: IntArray = (group * 2 + is_culvert) * self.n_bands + band
        return out

    def label(self, cohort: int) -> str:
        rest, band = divmod(cohort, self.n_bands)
        group, is_culvert = divmod(rest, 2)
        edges = (0, *self.age_edges)
        low = edges[band]
        last = band + 1 == len(edges)
        span = f"{low}+" if last else f"{low} to {edges[band + 1] - 1}"
        kind = "culvert" if is_culvert else "bridge"
        return f"{MATERIAL_NAMES[group]} {kind} age {span}"


@dataclass(frozen=True)
class CohortModel:
    spec: CohortSpec
    pooled: MarkovModel
    matrices: FloatArray
    models: tuple[MarkovModel, ...]
    kappa: float
    small: tuple[int, ...]

    def propagate(self, table: BridgeTable, years: int) -> FloatArray:
        check_years(years)
        check_ratings(table.rating)
        dist = np.eye(N_STATES)[table.rating]
        out = np.zeros((len(table), years, N_STATES))
        for k in range(years):
            cohort = self.spec.cohort_of(table, k)
            for c in np.unique(cohort):
                rows = cohort == c
                dist[rows] = dist[rows] @ self.matrices[c]
            out[:, k] = dist
        return out

    def predict_proba(self, tr: Transitions, gap: IntArray) -> FloatArray:
        years = np.clip(gap, 1, MAX_GAP_YEARS)
        steps = self.propagate(table_of(tr), MAX_GAP_YEARS)
        out: FloatArray = steps[np.arange(len(gap)), years - 1]
        return floor_rows(out)
