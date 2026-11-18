"""Npz panel cache."""

import json
import os
import tempfile
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

import bridgeplan
from bridgeplan import fetch
from bridgeplan.types import (
    NARROW,
    STATE_TYPE,
    STRUCTURE_TYPE,
    Counts,
    Panel,
)

FORMAT = 1
MAX_FILE_BYTES = 200_000_000
MAX_ROWS = 50_000_000
MAX_META_BYTES = 1_000_000
HEADER_SLACK = 10_000
REBUILD = "Run bridgeplan build again."
KEY_TYPES = {"key_state": STATE_TYPE, "key_structure": STRUCTURE_TYPE}
COLUMN_TYPES = {**NARROW, **KEY_TYPES}
MEMBERS = {f"{name}.npy" for name in COLUMN_TYPES} | {"meta.npy"}
META_KEYS = {"format", "code_version", "sample", "max_file_year", "counts"}


class CacheError(Exception):
    pass


def check_target(path: Path, inputs: Iterable[Path] = ()) -> None:
    if path.is_symlink():
        raise CacheError(f"{path} is a symbolic link. Choose a normal file path.")
    if path.exists() and not path.is_file():
        raise CacheError(f"{path} is not a regular file. Choose a normal file path.")
    if not path.parent.is_dir():
        raise CacheError(
            f"folder {path.parent} does not exist. Create it, or choose another --out."
        )
    for source in inputs:
        if path.exists() and source.exists() and path.samefile(source):
            raise CacheError(f"{path} is an input file. Choose another --out path.")


def save_panel(panel: Panel, path: Path, inputs: Mapping[int, str]) -> None:
    check_target(path)
    arrays: dict[str, Any] = {}
    for name, dtype in NARROW.items():
        column = getattr(panel, name)
        narrow = column.astype(dtype)
        if not np.array_equal(narrow, column):
            raise CacheError(
                f"column {name} has values that do not fit {dtype.name}."
                " Widen its type in NARROW."
            )
        arrays[name] = narrow
    arrays["key_state"] = panel.key_state.astype(STATE_TYPE)
    arrays["key_structure"] = panel.key_structure.astype(STRUCTURE_TYPE)
    meta = {
        "format": FORMAT,
        "code_version": bridgeplan.__version__,
        "years": sorted(inputs),
        "sha256": {str(y): inputs[y] for y in sorted(inputs)},
        "sample": panel.sample,
        "max_file_year": panel.max_file_year,
        "counts": {str(y): dict(c) for y, c in panel.counts.by_year.items()},
    }
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode("ascii"), dtype=np.uint8)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".panel-", suffix=".tmp")
    try:
        mask = os.umask(0)
        os.umask(mask)
        os.fchmod(fd, 0o644 & ~mask)
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def load_panel(
    path: Path,
    inputs: Mapping[int, str],
    sample: float | None = None,
) -> Panel:
    if not path.is_file():
        raise CacheError(f"{path} does not exist. {REBUILD}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise CacheError(f"{path} is over {MAX_FILE_BYTES} bytes. {REBUILD}")
    try:
        with zipfile.ZipFile(path) as zf:
            data = read_members(path, zf)
    except (OSError, ValueError, EOFError, RecursionError, zipfile.BadZipFile) as e:
        raise CacheError(f"cannot read {path}: {e}. {REBUILD}") from e
    meta = read_meta(path, data.pop("meta"))
    check_meta(path, meta, inputs, sample)
    return build_panel(path, data, meta)


def read_members(path: Path, zf: zipfile.ZipFile) -> dict[str, Any]:
    names = [i.filename for i in zf.infolist()]
    if len(names) != len(set(names)) or set(names) != MEMBERS:
        raise CacheError(f"{path} does not hold the expected arrays. {REBUILD}")
    sizes: dict[str, tuple[int, np.dtype[Any]]] = {
        n: (MAX_ROWS, t) for n, t in COLUMN_TYPES.items()
    }
    sizes["meta"] = (MAX_META_BYTES, np.dtype(np.uint8))
    data = {}
    for name, (cap, dtype) in sizes.items():
        info = zf.getinfo(f"{name}.npy")
        if info.file_size > cap * dtype.itemsize + HEADER_SLACK:
            raise CacheError(f"{path} member {name} is too large. {REBUILD}")
        with zf.open(info) as f:
            data[name] = read_array(path, name, f, cap, dtype)
    lengths = {len(a) for n, a in data.items() if n not in KEY_TYPES and n != "meta"}
    if len(lengths) != 1 or len(data["key_state"]) != len(data["key_structure"]):
        raise CacheError(f"{path} columns do not fit together. {REBUILD}")
    return data


def read_array(
    path: Path, name: str, f: Any, cap: int, dtype: np.dtype[Any]
) -> np.ndarray[Any, Any]:
    version = np.lib.format.read_magic(f)
    if version == (1, 0):
        shape, _, found = np.lib.format.read_array_header_1_0(f)
    elif version == (2, 0):
        shape, _, found = np.lib.format.read_array_header_2_0(f)
    else:
        raise CacheError(f"{path} member {name} has an unknown array version.")
    if found != dtype:
        raise CacheError(f"{path} column {name} has type {found}. {REBUILD}")
    if len(shape) != 1 or shape[0] > cap:
        raise CacheError(f"{path} column {name} has shape {shape}. {REBUILD}")
    want = shape[0] * dtype.itemsize
    raw = f.read(want)
    if len(raw) != want:
        raise CacheError(f"{path} column {name} is cut short. {REBUILD}")
    return np.frombuffer(raw, dtype=dtype).copy()


def read_meta(path: Path, raw: Any) -> dict[str, Any]:
    try:
        meta = json.loads(raw.tobytes())
    except (ValueError, RecursionError) as e:
        raise CacheError(f"{path} has no readable metadata. {REBUILD}") from e
    if not isinstance(meta, dict) or not META_KEYS <= meta.keys():
        raise CacheError(f"{path} has no readable metadata. {REBUILD}")
    return meta


def check_meta(
    path: Path,
    meta: dict[str, Any],
    inputs: Mapping[int, str],
    sample: float | None,
) -> None:
    if meta["format"] != FORMAT:
        raise CacheError(
            f"{path} is format {meta['format']}, this version reads format {FORMAT}."
            f" {REBUILD}"
        )
    if meta["code_version"] != bridgeplan.__version__:
        raise CacheError(
            f"{path} was built by bridgeplan {meta['code_version']}, this is"
            f" {bridgeplan.__version__}. {REBUILD}"
        )
    found = meta["sample"]
    if isinstance(found, bool) or not isinstance(found, int | float):
        raise CacheError(f"{path} has a bad sample value. {REBUILD}")
    if not 0 < found <= 1:
        raise CacheError(f"{path} has sample {found}, outside 0 to 1. {REBUILD}")
    if sample is not None and found != sample:
        raise CacheError(f"{path} has sample {found}, expected {sample}. {REBUILD}")
    origin = meta["max_file_year"]
    if isinstance(origin, bool) or not (origin is None or isinstance(origin, int)):
        raise CacheError(f"{path} has a bad max_file_year. {REBUILD}")
    want = {str(y): h for y, h in inputs.items()}
    if meta.get("sha256") != want:
        raise CacheError(
            f"{path} was built from other input files (years or sha256 differ)."
            f" {REBUILD}"
        )


def check_values(path: Path, data: dict[str, Any]) -> None:
    bridge = data["bridge"]
    bad = bool((data["month"] < 1).any() or (data["month"] > 12).any())
    bad |= bool((data["rating"] < 0).any() or (data["rating"] > 9).any())
    bad |= bool((data["culvert"] < 0).any() or (data["culvert"] > 1).any())
    file_year = data["file_year"].astype(np.int64)
    year = data["year"].astype(np.int64)
    bad |= bool((file_year < fetch.FIRST_YEAR).any())
    bad |= bool((file_year > fetch.LAST_YEAR).any())
    bad |= bool((year > file_year).any() or (year < file_year - 99).any())
    if len(bridge):
        bad |= bool(bridge.min() < 0 or bridge.max() >= len(data["key_state"]))
        bad |= bool((bridge[1:] < bridge[:-1]).any())
    if bad:
        raise CacheError(f"{path} has values out of range. {REBUILD}")


def build_panel(path: Path, data: dict[str, Any], meta: dict[str, Any]) -> Panel:
    try:
        counts = Counts(
            {
                int(y): {str(k): int(v) for k, v in c.items()}
                for y, c in meta["counts"].items()
            }
        )
    except (AttributeError, TypeError, ValueError) as e:
        raise CacheError(f"{path} has bad counts: {e!r}. {REBUILD}") from e
    check_values(path, data)
    return Panel(
        counts=counts,
        sample=float(meta["sample"]),
        max_file_year=meta["max_file_year"],
        **data,
    )
