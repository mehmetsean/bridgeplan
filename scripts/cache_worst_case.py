"""Craft a valid cache with many rows and keys, or load one and print peak RSS.

Usage:
  python scripts/cache_worst_case.py craft FILE ROWS KEYS   (FILE must not exist)
  python -I scripts/cache_worst_case.py load FILE
Craft and load run in separate processes so the peak is the load alone.
Peak RSS is macOS ru_maxrss (bytes). Synthetic data only.
"""

import json
import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np

import bridgeplan
from bridgeplan import cache
from bridgeplan.types import NARROW, STATE_TYPE, STRUCTURE_TYPE

HASH = {2018: "a" * 64}


def craft(path: Path, rows: int, keys: int) -> None:
    arrays: dict[str, Any] = {n: np.zeros(rows, dtype=d) for n, d in NARROW.items()}
    arrays["file_year"][:] = 2000
    arrays["year"][:] = 2000
    arrays["month"][:] = 1
    arrays["key_state"] = np.zeros(keys, dtype=STATE_TYPE)
    arrays["key_structure"] = np.zeros(keys, dtype=STRUCTURE_TYPE)
    meta = {
        "format": cache.FORMAT,
        "rows": rows,
        "code_version": bridgeplan.__version__,
        "years": [2018],
        "sha256": {"2018": HASH[2018]},
        "sample": 1.0,
        "max_file_year": None,
        "counts": {},
    }
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)


def load(path: Path) -> None:
    print("file_bytes", path.stat().st_size)
    try:
        panel = cache.load_panel(path, HASH)
        print("loaded", len(panel), panel.n_bridges)
    except cache.CacheError as e:
        print("refused", str(e)[-60:])
    print("peak_rss_bytes", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def usage() -> int:
    print(
        "Usage: python scripts/cache_worst_case.py craft FILE ROWS KEYS "
        "(FILE must not exist) | load FILE",
        file=sys.stderr,
    )
    return 2


def main(argv: list[str]) -> int:
    args = argv[1:]
    if len(args) == 4 and args[0] == "craft":
        try:
            rows, keys = int(args[2]), int(args[3])
        except ValueError:
            return usage()
        craft(Path(args[1]), rows, keys)
        return 0
    if len(args) == 2 and args[0] == "load":
        load(Path(args[1]))
        return 0
    return usage()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
