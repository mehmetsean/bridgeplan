from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]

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


@dataclass(frozen=True)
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
