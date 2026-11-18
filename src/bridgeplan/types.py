from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]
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
    keys: tuple[BridgeKey, ...] = field(repr=False)
    bridge: IntArray
    year: IntArray
    month: IntArray
    rating: IntArray
    culvert: IntArray
    year_built: IntArray
    reconstructed: IntArray
    frequency: IntArray
    material: IntArray
    length: IntArray
    deck_width: IntArray
    approach_width: IntArray
    nhs: IntArray
    file_year: IntArray
    counts: Counts
    sample: float
    max_file_year: int | None

    def __len__(self) -> int:
        return len(self.bridge)

    def months(self) -> IntArray:
        return self.year * 12 + self.month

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
    counts: Counts

    def __len__(self) -> int:
        return len(self.bridge)

    @property
    def leaves_zero(self) -> BoolArray:
        zero: BoolArray = self.start_rating == 0
        leaves: BoolArray = self.end_rating > 0
        return zero & leaves
