from typing import NamedTuple

import numpy as np

from bridgeplan.types import BoolArray, FloatArray, IntArray

LOG_FLOOR = 1e-15


class Bin(NamedTuple):
    n: int
    mean_pred: float
    mean_obs: float


SUM_TOL = 1e-6


def check_multi(p: FloatArray, y: IntArray) -> None:
    if p.ndim != 2 or y.ndim != 1 or len(p) != len(y):
        raise ValueError("p must be (n, k) and y must have n values")
    if len(y) == 0:
        raise ValueError("no rows to score")
    if not np.isfinite(p).all():
        raise ValueError("p must be finite")
    if p.min() < 0 or p.max() > 1:
        raise ValueError("p must be in 0 to 1")
    if np.abs(p.sum(axis=1) - 1).max() > SUM_TOL:
        raise ValueError("each row of p must sum to 1")
    if y.min() < 0 or y.max() >= p.shape[1]:
        raise ValueError("y must be in 0 to k - 1")


def check_binary(p: FloatArray, y: BoolArray | IntArray, prob: bool = True) -> None:
    if p.ndim != 1 or y.ndim != 1 or len(p) != len(y):
        raise ValueError("p and y must be 1-d with the same length")
    if len(y) == 0:
        raise ValueError("no rows to score")
    if not np.isfinite(p).all():
        raise ValueError("p must be finite")
    if prob and (p.min() < 0 or p.max() > 1):
        raise ValueError("p must be in 0 to 1")


def hit(p: FloatArray, y: IntArray) -> FloatArray:
    out: FloatArray = p[np.arange(len(y)), y]
    return out


def log_loss(p: FloatArray, y: IntArray) -> float:
    check_multi(p, y)
    return float(-np.log(np.maximum(hit(p, y), LOG_FLOOR)).mean())


def onehot(p: FloatArray, y: IntArray) -> FloatArray:
    out = np.zeros_like(p)
    out[np.arange(len(y)), y] = 1.0
    return out


def brier(p: FloatArray, y: IntArray) -> float:
    check_multi(p, y)
    return float(((p - onehot(p, y)) ** 2).sum(axis=1).mean())


def rps(p: FloatArray, y: IntArray) -> float:
    check_multi(p, y)
    k = p.shape[1]
    if k < 2:
        raise ValueError("rps needs at least 2 classes")
    diff = np.cumsum(p - onehot(p, y), axis=1)[:, : k - 1]
    return float((diff**2).sum(axis=1).mean() / (k - 1))


def mae_expected(p: FloatArray, y: IntArray) -> float:
    check_multi(p, y)
    mean = p @ np.arange(p.shape[1])
    return float(np.abs(mean - y).mean())


def accuracy(p: FloatArray, y: IntArray) -> float:
    check_multi(p, y)
    return float((p.argmax(axis=1) == y).mean())


def within_one(p: FloatArray, y: IntArray) -> float:
    check_multi(p, y)
    return float((np.abs(p.argmax(axis=1) - y) <= 1).mean())


def brier_binary(p: FloatArray, y: BoolArray | IntArray) -> float:
    check_binary(p, y)
    return float(((p - y) ** 2).mean())


def reliability_table(
    p: FloatArray, y: BoolArray | IntArray, bins: int = 10
) -> tuple[Bin, ...]:
    check_binary(p, y)
    if bins < 1:
        raise ValueError("bins must be at least 1")
    order = np.argsort(p, kind="stable")
    out = []
    for idx in np.array_split(order, bins):
        if len(idx):
            out.append(Bin(len(idx), float(p[idx].mean()), float(y[idx].mean())))
    return tuple(out)


def ece(p: FloatArray, y: BoolArray | IntArray, bins: int = 10) -> float:
    table = reliability_table(p, y, bins)
    n = sum(b.n for b in table)
    return sum(b.n * abs(b.mean_pred - b.mean_obs) for b in table) / n


def ranks(x: FloatArray) -> FloatArray:
    order = np.argsort(x, kind="stable")
    sorted_x = x[order]
    out = np.empty(len(x))
    start = 0
    while start < len(x):
        stop = start
        while stop + 1 < len(x) and sorted_x[stop + 1] == sorted_x[start]:
            stop += 1
        out[order[start : stop + 1]] = (start + stop) / 2 + 1
        start = stop + 1
    return out


def auc(score: FloatArray, y: BoolArray | IntArray) -> float:
    check_binary(score, y, prob=False)
    pos = y.astype(bool)
    n_pos = int(pos.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("auc needs both outcomes")
    r = ranks(score)
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def top_share_capture(
    score: FloatArray, y: BoolArray | IntArray, top: float = 0.1
) -> float:
    """Share of positives in the top fraction by score. Ties at the cutoff
    count in proportion, the expected value under a random tie break."""
    check_binary(score, y, prob=False)
    if not 0 < top <= 1:
        raise ValueError("top must be above 0 and at most 1")
    pos = y.astype(bool)
    if not pos.any():
        raise ValueError("no positive outcomes")
    k = max(1, int(np.ceil(top * len(y) - 1e-9)))
    cut = np.sort(score)[::-1][k - 1]
    above = score > cut
    tied = score == cut
    slots = k - int(above.sum())
    found = pos[above].sum() + pos[tied].sum() * slots / int(tied.sum())
    return float(found / pos.sum())


ROW_METRICS = ("log_loss", "rps", "brier", "mae", "accuracy", "within_one")


def row_values(p: FloatArray, y: IntArray) -> dict[str, FloatArray]:
    """Per-row terms whose means are the scores of the same name."""
    check_multi(p, y)
    k = p.shape[1]
    if k < 2:
        raise ValueError("row values need at least 2 classes")
    diff = np.cumsum(p - onehot(p, y), axis=1)[:, : k - 1]
    best = p.argmax(axis=1)
    return {
        "log_loss": -np.log(np.maximum(hit(p, y), LOG_FLOOR)),
        "rps": (diff**2).sum(axis=1) / (k - 1),
        "brier": ((p - onehot(p, y)) ** 2).sum(axis=1),
        "mae": np.abs(p @ np.arange(k) - y),
        "accuracy": (best == y).astype(np.float64),
        "within_one": (np.abs(best - y) <= 1).astype(np.float64),
    }
