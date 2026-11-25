"""Npz panel cache."""

import json
import os
import tempfile
import tokenize
import zipfile
import zlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

import bridgeplan
from bridgeplan import fetch
from bridgeplan.safe_text import shown
from bridgeplan.types import (
    NARROW,
    STATE_TYPE,
    STRUCTURE_TYPE,
    Counts,
    Panel,
)

FORMAT = 1
MAX_FILE_BYTES = 200_000_000
MAX_ROWS = 12_000_000
MAX_KEYS = 2_000_000
CHUNK = 1_000_000
MAX_META_BYTES = 1_000_000
HEADER_SLACK = 10_000
REBUILD = "Run bridgeplan build again."
KEY_TYPES = {"key_state": STATE_TYPE, "key_structure": STRUCTURE_TYPE}
COLUMN_TYPES = {**NARROW, **KEY_TYPES}
MEMBERS = {f"{name}.npy" for name in COLUMN_TYPES} | {"meta.npy"}
META_KEYS = {"format", "code_version", "sample", "max_file_year", "counts", "rows"}
METHODS = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
READ_ERRORS = (
    OSError,
    ValueError,
    EOFError,
    MemoryError,
    tokenize.TokenError,
    RuntimeError,
    zlib.error,
    zipfile.BadZipFile,
)


class CacheError(Exception):
    pass


def check_target(path: Path, inputs: Iterable[Path] = ()) -> None:
    if path.is_symlink():
        raise CacheError(
            f"{shown(path)} is a symbolic link. Choose a normal file path."
        )
    if path.exists() and not path.is_file():
        raise CacheError(
            f"{shown(path)} is not a regular file. Choose a normal file path."
        )
    if not path.parent.is_dir():
        raise CacheError(
            f"folder {shown(path.parent)} does not exist."
            " Create it, or choose another --out."
        )
    for source in inputs:
        if path.exists() and source.exists() and path.samefile(source):
            raise CacheError(
                f"{shown(path)} is an input file. Choose another --out path."
            )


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
        "rows": len(panel),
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
        raise CacheError(f"{shown(path)} does not exist. {REBUILD}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise CacheError(f"{shown(path)} is over {MAX_FILE_BYTES} bytes. {REBUILD}")
    try:
        with zipfile.ZipFile(path) as zf:
            check_members(path, zf)
            meta = read_meta(path, read_member(path, zf, "meta", MAX_META_BYTES))
            check_meta(path, meta, inputs, sample)
            data = read_columns(path, zf, meta["rows"])
    except READ_ERRORS as e:
        raise CacheError(
            f"cannot read {shown(path)}: {shown(repr(e))}. {REBUILD}"
        ) from e
    return build_panel(path, data, meta)


def check_members(path: Path, zf: zipfile.ZipFile) -> None:
    infos = zf.infolist()
    names = [i.filename for i in infos]
    if len(names) != len(set(names)) or set(names) != MEMBERS:
        raise CacheError(f"{shown(path)} does not hold the expected arrays. {REBUILD}")
    if any(i.compress_type not in METHODS for i in infos):
        raise CacheError(f"{shown(path)} uses an unexpected compression. {REBUILD}")


def read_member(
    path: Path, zf: zipfile.ZipFile, name: str, cap: int
) -> np.ndarray[Any, Any]:
    dtype = COLUMN_TYPES.get(name, np.dtype(np.uint8))
    info = zf.getinfo(f"{name}.npy")
    if info.file_size > cap * dtype.itemsize + HEADER_SLACK:
        raise CacheError(f"{shown(path)} member {name} is too large. {REBUILD}")
    with zf.open(info) as f:
        return read_array(path, name, f, cap, dtype)


def read_columns(path: Path, zf: zipfile.ZipFile, rows: int) -> dict[str, Any]:
    data = {
        name: read_member(path, zf, name, MAX_KEYS if name in KEY_TYPES else rows)
        for name in COLUMN_TYPES
    }
    wrong = any(len(a) != rows for n, a in data.items() if n not in KEY_TYPES)
    if wrong or len(data["key_state"]) != len(data["key_structure"]):
        raise CacheError(f"{shown(path)} columns do not fit together. {REBUILD}")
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
        raise CacheError(
            f"{shown(path)} member {name} has an unknown array version. {REBUILD}"
        )
    if found != dtype:
        raise CacheError(f"{shown(path)} column {name} has type {found}. {REBUILD}")
    if len(shape) != 1 or shape[0] > cap:
        raise CacheError(f"{shown(path)} column {name} has shape {shape}. {REBUILD}")
    out = np.empty(shape[0], dtype=dtype)
    view = out.view(np.uint8)
    for start in range(0, len(view), CHUNK):
        n = min(CHUNK, len(view) - start)
        part = f.read(n)
        if len(part) != n:
            raise CacheError(f"{shown(path)} column {name} is cut short. {REBUILD}")
        view[start : start + n] = np.frombuffer(part, dtype=np.uint8)
    return out


def read_meta(path: Path, raw: Any) -> dict[str, Any]:
    try:
        meta = json.loads(raw.tobytes())
    except (ValueError, RecursionError) as e:
        raise CacheError(f"{shown(path)} has no readable metadata. {REBUILD}") from e
    if not isinstance(meta, dict) or not META_KEYS <= meta.keys():
        raise CacheError(f"{shown(path)} has no readable metadata. {REBUILD}")
    return meta


def is_year(value: Any) -> bool:
    ok = isinstance(value, int) and not isinstance(value, bool)
    return ok and fetch.FIRST_YEAR <= value <= fetch.LAST_YEAR


def check_meta(
    path: Path,
    meta: dict[str, Any],
    inputs: Mapping[int, str],
    sample: float | None,
) -> None:
    if isinstance(meta["format"], bool) or not isinstance(meta["format"], int):
        raise CacheError(f"{shown(path)} has a bad format value. {REBUILD}")
    if meta["format"] != FORMAT:
        raise CacheError(
            f"{shown(path)} is format {meta['format']},"
            f" this version reads format {FORMAT}."
            f" {REBUILD}"
        )
    if meta["code_version"] != bridgeplan.__version__:
        raise CacheError(
            f"{shown(path)} was built by bridgeplan"
            f" {shown(meta['code_version'])}, this is"
            f" {bridgeplan.__version__}. {REBUILD}"
        )
    found = meta["sample"]
    if isinstance(found, bool) or not isinstance(found, int | float):
        raise CacheError(f"{shown(path)} has a bad sample value. {REBUILD}")
    if not 0 < found <= 1:
        raise CacheError(f"{shown(path)} has sample {found}, outside 0 to 1. {REBUILD}")
    if sample is not None and found != sample:
        raise CacheError(
            f"{shown(path)} has sample {found}, expected {sample}. {REBUILD}"
        )
    origin = meta["max_file_year"]
    if origin is not None and not is_year(origin):
        raise CacheError(f"{shown(path)} has a bad max_file_year. {REBUILD}")
    rows = meta["rows"]
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise CacheError(f"{shown(path)} has a bad row count. {REBUILD}")
    if not 0 <= rows <= MAX_ROWS:
        raise CacheError(
            f"{shown(path)} claims {rows} rows, over {MAX_ROWS}. {REBUILD}"
        )
    want = {str(y): h for y, h in inputs.items()}
    if meta.get("sha256") != want:
        raise CacheError(
            f"{shown(path)} was built from other input files (years or sha256 differ)."
            f" {REBUILD}"
        )


def check_values(path: Path, data: dict[str, Any]) -> None:
    bridge = data["bridge"]
    bad = bool((data["month"] < 1).any() or (data["month"] > 12).any())
    bad |= bool((data["rating"] < 0).any() or (data["rating"] > 9).any())
    bad |= bool((data["culvert"] < 0).any() or (data["culvert"] > 1).any())
    file_year = data["file_year"]
    year = data["year"]
    bad |= bool((file_year < fetch.FIRST_YEAR).any())
    bad |= bool((file_year > fetch.LAST_YEAR).any())
    bad |= bool((year > file_year).any())
    bad |= bool((year < file_year - 99).any())
    if len(bridge):
        bad |= bool(bridge.min() < 0 or bridge.max() >= len(data["key_state"]))
        bad |= bool((bridge[1:] < bridge[:-1]).any())
    if bad:
        raise CacheError(f"{shown(path)} has values out of range. {REBUILD}")


def build_panel(path: Path, data: dict[str, Any], meta: dict[str, Any]) -> Panel:
    try:
        counts = Counts(
            {
                int(y): {str(k): int(v) for k, v in c.items()}
                for y, c in meta["counts"].items()
            }
        )
        if any(v < 0 for c in counts.by_year.values() for v in c.values()):
            raise ValueError("negative count")
    except (AttributeError, TypeError, ValueError, OverflowError) as e:
        raise CacheError(
            f"{shown(path)} has bad counts: {shown(repr(e))}. {REBUILD}"
        ) from e
    if not all(is_year(y) for y in counts.by_year):
        raise CacheError(f"{shown(path)} has bad counts: year out of range. {REBUILD}")
    check_values(path, data)
    return Panel(
        counts=counts,
        sample=float(meta["sample"]),
        max_file_year=meta["max_file_year"],
        **data,
    )
