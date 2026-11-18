import dataclasses
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import bridgeplan
from bridgeplan import cache, columnar, panel
from bridgeplan.types import Panel
from nbi_fixtures import bridge_line, write_zip
from panel_files import messy, write_all
from panel_same import assert_same_panel

HASHES = {2018: "a" * 64, 2019: "b" * 64, 2020: "c" * 64}


def make_panel(folder: Path) -> Panel:
    return columnar.build_panel(write_all(messy(), folder), 1.0)


def saved(folder: Path) -> tuple[Path, Panel]:
    built = make_panel(folder)
    path = folder / "panel.npz"
    cache.save_panel(built, path, HASHES)
    return path, built


def rewrite(path: Path, change: Any) -> None:
    with np.load(path, allow_pickle=False) as npz:
        data = {name: npz[name] for name in npz.files}
    change(data)
    with path.open("wb") as f:
        np.savez_compressed(f, **data)


def edit_meta(path: Path, **values: object) -> None:
    def change(data: dict[str, Any]) -> None:
        meta = json.loads(data["meta"].tobytes())
        meta.update(values)
        data["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)

    rewrite(path, change)


def test_round_trip(tmp_path: Path) -> None:
    path, built = saved(tmp_path)
    assert_same_panel(cache.load_panel(path, HASHES, 1.0), built)
    assert_same_panel(cache.load_panel(path, HASHES), built)


def test_round_trip_with_origin(tmp_path: Path) -> None:
    raw = write_all(messy(), tmp_path)
    built = columnar.build_panel(raw, 1.0, 2019)
    path = tmp_path / "p.npz"
    cache.save_panel(built, path, HASHES)
    assert_same_panel(cache.load_panel(path, HASHES), built)


def test_round_trip_empty(tmp_path: Path) -> None:
    built = columnar.build_panel({}, 0.5)
    path = tmp_path / "p.npz"
    cache.save_panel(built, path, {})
    assert_same_panel(cache.load_panel(path, {}), built)


def test_metadata_entry(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    with np.load(path, allow_pickle=False) as npz:
        meta = json.loads(npz["meta"].tobytes())
        assert npz["rating"].dtype == np.int8
    assert meta["format"] == cache.FORMAT
    assert meta["code_version"] == bridgeplan.__version__
    assert meta["years"] == [2018, 2019, 2020]
    assert meta["sha256"]["2019"] == "b" * 64
    assert meta["sample"] == 1.0


def test_columns_are_not_wider_than_needed(tmp_path: Path) -> None:
    path, built = saved(tmp_path)
    assert path.stat().st_size < 20 * len(built) + 5000


def test_garbage_file(tmp_path: Path) -> None:
    path = tmp_path / "p.npz"
    path.write_bytes(b"not a zip at all" * 10)
    with pytest.raises(cache.CacheError, match="cannot read.*build again"):
        cache.load_panel(path, HASHES)


def test_truncated_file(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    path.write_bytes(path.read_bytes()[:200])
    with pytest.raises(cache.CacheError, match="cannot read"):
        cache.load_panel(path, HASHES)


def test_format_mismatch(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, format=99)
    with pytest.raises(cache.CacheError, match="format 99.*reads format 1"):
        cache.load_panel(path, HASHES)


def test_code_version_mismatch(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, code_version="0.0.1")
    with pytest.raises(cache.CacheError, match="built by bridgeplan 0.0.1"):
        cache.load_panel(path, HASHES)


def test_input_mismatch(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    other = {**HASHES, 2020: "d" * 64}
    with pytest.raises(cache.CacheError, match="other input files"):
        cache.load_panel(path, other)
    with pytest.raises(cache.CacheError, match="other input files"):
        cache.load_panel(path, {2018: HASHES[2018]})


@pytest.mark.parametrize("meta", [b"not json", b"[1, 2]", b'{"format": 1}', b"\xff"])
def test_bad_metadata(tmp_path: Path, meta: bytes) -> None:
    path, _ = saved(tmp_path)
    rewrite(path, lambda d: d.update(meta=np.frombuffer(meta, dtype=np.uint8)))
    with pytest.raises(cache.CacheError, match="no readable metadata"):
        cache.load_panel(path, HASHES)


def test_wrong_column_type(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    rewrite(path, lambda d: d.update(rating=d["rating"].astype(np.int64)))
    with pytest.raises(cache.CacheError, match="column rating has type"):
        cache.load_panel(path, HASHES)


def test_value_that_does_not_fit(tmp_path: Path) -> None:
    built = make_panel(tmp_path)
    big = dataclasses.replace(built, rating=built.rating.astype(np.int64) + 300)
    with pytest.raises(cache.CacheError, match="column rating"):
        cache.save_panel(big, tmp_path / "p.npz", HASHES)
    assert not (tmp_path / "p.npz").exists()


def test_symlink_target_is_refused(tmp_path: Path) -> None:
    built = make_panel(tmp_path)
    real = tmp_path / "real.npz"
    real.write_bytes(b"keep")
    link = tmp_path / "link.npz"
    link.symlink_to(real)
    with pytest.raises(cache.CacheError, match="symbolic link"):
        cache.save_panel(built, link, HASHES)
    assert real.read_bytes() == b"keep"


def test_dangling_symlink_is_refused(tmp_path: Path) -> None:
    built = make_panel(tmp_path)
    link = tmp_path / "link.npz"
    link.symlink_to(tmp_path / "nowhere.npz")
    with pytest.raises(cache.CacheError, match="symbolic link"):
        cache.save_panel(built, link, HASHES)


def test_folder_target_is_refused(tmp_path: Path) -> None:
    built = make_panel(tmp_path)
    (tmp_path / "out").mkdir()
    with pytest.raises(cache.CacheError, match="not a regular file"):
        cache.save_panel(built, tmp_path / "out", HASHES)


def test_missing_folder(tmp_path: Path) -> None:
    built = make_panel(tmp_path)
    with pytest.raises(cache.CacheError, match="does not exist"):
        cache.save_panel(built, tmp_path / "no" / "p.npz", HASHES)


def test_input_is_never_overwritten(tmp_path: Path) -> None:
    zip_path = tmp_path / "2020.zip"
    write_zip(zip_path, [bridge_line("1", "0618")])
    before = zip_path.read_bytes()
    with pytest.raises(cache.CacheError, match="is an input file"):
        cache.check_target(zip_path, [zip_path])
    assert zip_path.read_bytes() == before
    cache.check_target(tmp_path / "new.npz", [zip_path])


def test_failed_write_keeps_old_file_and_leaves_no_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, built = saved(tmp_path)
    before = path.read_bytes()

    def broken(*args: object, **kw: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez_compressed", broken)
    with pytest.raises(OSError, match="disk full"):
        cache.save_panel(built, path, HASHES)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []


def test_cache_of_row_build_matches(tmp_path: Path) -> None:
    raw = write_all(messy(), tmp_path)
    built = panel.build_panel(raw, 1.0)
    path = tmp_path / "p.npz"
    cache.save_panel(built, path, HASHES)
    assert_same_panel(cache.load_panel(path, HASHES), built)


@settings(deadline=None, max_examples=30)
@given(
    st.dictionaries(
        st.integers(2017, 2022),
        st.lists(
            st.tuples(st.integers(0, 5), st.integers(1, 12), st.integers(14, 22)),
            max_size=8,
        ),
        max_size=4,
    )
)
def test_round_trip_of_random_files(
    data: dict[int, list[tuple[int, int, int]]],
) -> None:
    files = {
        y: [bridge_line(str(s), f"{m:02d}{yy:02d}") for s, m, yy in items]
        for y, items in data.items()
    }
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        built = columnar.build_panel(write_all(files, folder), 1.0)
        hashes = {y: "e" * 64 for y in files}
        cache.save_panel(built, folder / "p.npz", hashes)
        assert_same_panel(cache.load_panel(folder / "p.npz", hashes), built)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(cache.CacheError, match="does not exist.*build again"):
        cache.load_panel(tmp_path / "none.npz", HASHES)


def test_inputs_are_required() -> None:
    with pytest.raises(TypeError):
        cache.load_panel(Path("x.npz"))  # type: ignore[call-arg]


def test_sample_mismatch(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    with pytest.raises(cache.CacheError, match="sample 1.0, expected 0.1"):
        cache.load_panel(path, HASHES, sample=0.1)


def test_overwrite_replaces_old_file(tmp_path: Path) -> None:
    path, built = saved(tmp_path)
    cache.save_panel(columnar.build_panel({}, 1.0), path, {})
    assert len(cache.load_panel(path, {})) == 0
    assert len(built) > 0


def expect_refused(path: Path, match: str) -> None:
    with pytest.raises(cache.CacheError, match=match):
        cache.load_panel(path, HASHES)


def test_pickled_array_is_refused(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    rewrite(path, lambda d: d.update(rating=np.array([{"a": 1}], dtype=object)))
    expect_refused(path, "cannot read|has type")


def test_two_dimensional_column(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    rewrite(path, lambda d: d.update(rating=d["rating"].reshape(1, -1)))
    expect_refused(path, "has shape")


def test_extra_member(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    rewrite(path, lambda d: d.update(extra=np.zeros(3, dtype=np.int8)))
    expect_refused(path, "expected arrays")


def test_missing_member(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    rewrite(path, lambda d: d.pop("rating"))
    expect_refused(path, "expected arrays")


def test_missing_meta_member(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    rewrite(path, lambda d: d.pop("meta"))
    expect_refused(path, "expected arrays")


def test_duplicate_member_name(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    with zipfile.ZipFile(path, "a") as zf, pytest.warns(UserWarning):
        zf.writestr("rating.npy", b"x")
    expect_refused(path, "expected arrays")


def fake_member(rows: int, dtype: str = "|i1") -> bytes:
    out = io.BytesIO()
    header = {"descr": dtype, "fortran_order": False, "shape": (rows,)}
    np.lib.format.write_array_header_1_0(out, header)
    return out.getvalue()


def put_member(path: Path, name: str, blob: bytes) -> None:
    with zipfile.ZipFile(path) as zf:
        items = {i.filename: zf.read(i) for i in zf.infolist()}
    items[f"{name}.npy"] = blob
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for member, content in items.items():
            zf.writestr(member, content)


def test_oversized_declared_shape(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    put_member(path, "rating", fake_member(10**12))
    expect_refused(path, "has shape")


def test_declared_shape_longer_than_the_data(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    put_member(path, "rating", fake_member(1000))
    expect_refused(path, "cut short")


def test_oversized_member(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    put_member(path, "rating", fake_member(10) + bytes(cache.MAX_ROWS + 20_000))
    expect_refused(path, "too large")


def test_unknown_array_version(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    put_member(path, "rating", b"\x93NUMPY\x03\x00" + bytes(20))
    expect_refused(path, "unknown array version")


def test_version_2_header_is_read(tmp_path: Path) -> None:
    path, built = saved(tmp_path)
    out = io.BytesIO()
    header = {"descr": "|i1", "fortran_order": False, "shape": (len(built),)}
    np.lib.format.write_array_header_2_0(out, header)
    put_member(path, "rating", out.getvalue() + built.rating.astype(np.int8).tobytes())
    assert_same_panel(cache.load_panel(path, HASHES), built)


def test_oversized_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, _ = saved(tmp_path)
    monkeypatch.setattr(cache, "MAX_FILE_BYTES", 100)
    expect_refused(path, "is over 100 bytes")


def test_deeply_nested_meta(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    blob = np.frombuffer(b"[" * 100000, dtype=np.uint8)
    rewrite(path, lambda d: d.update(meta=blob))
    expect_refused(path, "no readable metadata")


def test_oversized_meta(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    blob = np.frombuffer(b" " * (cache.MAX_META_BYTES + 20_000), dtype=np.uint8)
    rewrite(path, lambda d: d.update(meta=blob))
    expect_refused(path, "too large")


def test_two_dimensional_meta(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    rewrite(path, lambda d: d.update(meta=d["meta"].reshape(1, -1)))
    expect_refused(path, "has shape")


def test_meta_of_the_wrong_type(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    rewrite(path, lambda d: d.update(meta=d["meta"].astype(np.int64)))
    expect_refused(path, "has type")


@pytest.mark.parametrize("value", ["x", None, True, 5, 0, -0.5, [1]])
def test_bad_sample_value(tmp_path: Path, value: object) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, sample=value)
    expect_refused(path, "sample")


@pytest.mark.parametrize("value", ["2020", 2020.5, True, [1]])
def test_bad_max_file_year(tmp_path: Path, value: object) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, max_file_year=value)
    expect_refused(path, "max_file_year")


@pytest.mark.parametrize("value", ["x", [1], {"2018": [1]}, {"x": {"a": 1}}])
def test_bad_counts_entry(tmp_path: Path, value: object) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, counts=value)
    expect_refused(path, "bad counts")


def test_columns_of_different_length(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    rewrite(path, lambda d: d.update(rating=d["rating"][:-1]))
    expect_refused(path, "do not fit together")


def test_key_arrays_of_different_length(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    rewrite(path, lambda d: d.update(key_state=d["key_state"][:-1]))
    expect_refused(path, "do not fit together")


def test_wrong_key_type(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    rewrite(path, lambda d: d.update(key_state=d["key_state"].astype("S9")))
    expect_refused(path, "has type")


@pytest.mark.parametrize(
    "name,bad",
    [
        ("month", 0),
        ("month", 13),
        ("year", 1000),
        ("year", 3000),
        ("file_year", 1999),
        ("file_year", 2026),
        ("rating", 10),
        ("rating", -1),
        ("culvert", 2),
        ("bridge", -1),
        ("bridge", 10**6),
    ],
)
def test_out_of_range_values(tmp_path: Path, name: str, bad: int) -> None:
    path, _ = saved(tmp_path)

    def change(d: dict[str, Any]) -> None:
        column = d[name].copy()
        column[len(column) // 2] = bad
        d[name] = column

    rewrite(path, change)
    expect_refused(path, "out of range")


def test_bridge_ids_that_go_down(tmp_path: Path) -> None:
    path, built = saved(tmp_path)
    assert len(built) > 3

    def change(d: dict[str, Any]) -> None:
        column = d["bridge"].copy()
        column[1], column[-1] = column[-1], column[1]
        d["bridge"] = column

    rewrite(path, change)
    expect_refused(path, "out of range")


def test_file_mode_follows_the_umask(tmp_path: Path) -> None:
    old = os.umask(0o022)
    try:
        path, _ = saved(tmp_path)
    finally:
        os.umask(old)
    assert path.stat().st_mode & 0o777 == 0o644
