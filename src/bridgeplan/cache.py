"""Compressed npz cache of a panel, with a small JSON metadata entry.

The file holds the columns in small integer types, the bridge keys as text
arrays and the metadata. Loading never unpickles, and it refuses a file that
was written by another format or code version, or from other inputs.
"""

import json
import os
import tempfile
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

import bridgeplan
from bridgeplan.types import BridgeKey, Counts, Panel

FORMAT = 1
NARROW = {
    "bridge": np.int32,
    "year": np.int16,
    "month": np.int8,
    "rating": np.int8,
    "culvert": np.int8,
    "year_built": np.int16,
    "reconstructed": np.int16,
    "frequency": np.int16,
    "material": np.int8,
    "length": np.int32,
    "deck_width": np.int16,
    "approach_width": np.int16,
    "nhs": np.int8,
    "file_year": np.int16,
}
REBUILD = "Run bridgeplan build again."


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
                f"column {name} has values that do not fit {dtype.__name__}."
            )
        arrays[name] = narrow
    arrays["key_state"] = np.array([k.state for k in panel.keys], dtype=np.str_)
    arrays["key_structure"] = np.array([k.structure for k in panel.keys], dtype=np.str_)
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
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def load_panel(
    path: Path,
    inputs: Mapping[int, str] | None = None,
    sample: float | None = None,
) -> Panel:
    if not path.is_file():
        raise CacheError(f"{path} does not exist. {REBUILD}")
    try:
        with np.load(path, allow_pickle=False) as npz:
            data = {name: npz[name] for name in npz.files}
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as e:
        raise CacheError(f"cannot read {path}: {e}. {REBUILD}") from e
    meta = read_meta(path, data)
    check_meta(path, meta, inputs, sample)
    return build_panel(path, data, meta)


def read_meta(path: Path, data: dict[str, Any]) -> dict[str, Any]:
    try:
        meta = json.loads(data["meta"].tobytes())
    except (KeyError, ValueError) as e:
        raise CacheError(f"{path} has no readable metadata. {REBUILD}") from e
    if (
        not isinstance(meta, dict)
        or not {"format", "code_version", "sample"} <= meta.keys()
    ):
        raise CacheError(f"{path} has no readable metadata. {REBUILD}")
    return meta


def check_meta(
    path: Path,
    meta: dict[str, Any],
    inputs: Mapping[int, str] | None,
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
    if sample is not None and meta["sample"] != sample:
        raise CacheError(
            f"{path} has sample {meta['sample']}, expected {sample}. {REBUILD}"
        )
    if inputs is not None:
        want = {str(y): h for y, h in inputs.items()}
        if meta.get("sha256") != want:
            raise CacheError(
                f"{path} was built from other input files (years or sha256"
                f" differ). {REBUILD}"
            )


def build_panel(path: Path, data: dict[str, Any], meta: dict[str, Any]) -> Panel:
    try:
        wide = {}
        for name, dtype in NARROW.items():
            if data[name].dtype != dtype:
                raise CacheError(f"{path} column {name} has type {data[name].dtype}.")
            wide[name] = data[name].astype(np.int64)
        states = data["key_state"].tolist()
        structures = data["key_structure"].tolist()
        counts = Counts(
            {
                int(y): {k: int(v) for k, v in c.items()}
                for y, c in meta["counts"].items()
            }
        )
        max_file_year = meta["max_file_year"]
        keys = tuple(BridgeKey(s, t) for s, t in zip(states, structures, strict=True))
    except (KeyError, AttributeError, TypeError, ValueError) as e:
        raise CacheError(f"{path} is incomplete: {e!r}. {REBUILD}") from e
    rows = len(wide["bridge"])
    bad_length = any(len(c) != rows for c in wide.values())
    bad_id = rows > 0 and not 0 <= wide["bridge"].min() <= wide["bridge"].max() < len(
        keys
    )
    if bad_length or bad_id:
        raise CacheError(f"{path} columns do not fit together. {REBUILD}")
    return Panel(
        keys=keys,
        counts=counts,
        sample=float(meta["sample"]),
        max_file_year=max_file_year,
        **wide,
    )
