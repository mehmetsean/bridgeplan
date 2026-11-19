import dataclasses
import io
import json
import os
import tempfile
import zipfile
import zlib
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
    path, built = saved(tmp_path)
    put_member(path, "rating", fake_member(len(built)))
    expect_refused(path, "cut short")


def test_declared_shape_above_the_row_count(tmp_path: Path) -> None:
    path, built = saved(tmp_path)
    put_member(path, "rating", fake_member(len(built) + 1) + bytes(len(built) + 1))
    expect_refused(path, "has shape")


def test_oversized_member(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    put_member(path, "rating", fake_member(10) + bytes(cache.MAX_ROWS + 20_000))
    expect_refused(path, "too large")


def test_unknown_array_version(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    put_member(path, "rating", b"\x93NUMPY\x03\x00" + bytes(20))
    expect_refused(path, "unknown array version.*build again")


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


def patch_header(path: Path, name: str, **fields: int) -> None:
    raw = bytearray(path.read_bytes())
    with zipfile.ZipFile(path) as zf:
        offset = zf.getinfo(f"{name}.npy").header_offset
    central = raw.index(f"{name}.npy".encode(), raw.index(b"PK\x01\x02")) - 46
    while raw[central : central + 4] != b"PK\x01\x02" or (
        raw[central + 46 : central + 46 + len(name) + 4] != f"{name}.npy".encode()
    ):
        central = raw.index(b"PK\x01\x02", central + 1)
    places = {"flags": (8, 2, 6, 2), "method": (10, 2, 4, 2)}
    for field, value in fields.items():
        c_at, size, l_at, _ = places[field]
        raw[central + c_at : central + c_at + size] = value.to_bytes(size, "little")
        raw[offset + l_at : offset + l_at + size] = value.to_bytes(size, "little")
    path.write_bytes(bytes(raw))


def stored_copy(path: Path) -> None:
    with zipfile.ZipFile(path) as zf:
        items = {i.filename: zf.read(i) for i in zf.infolist()}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for member, content in items.items():
            zf.writestr(member, content)


def test_corrupt_deflate_stream(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    stored_copy(path)
    patch_header(path, "meta", method=zipfile.ZIP_DEFLATED)
    expect_refused(path, "cannot read.*build again")


def test_encrypted_member(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    patch_header(path, "meta", flags=1)
    expect_refused(path, "cannot read.*build again")


def test_unexpected_compression(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    with zipfile.ZipFile(path) as zf:
        items = {i.filename: zf.read(i) for i in zf.infolist()}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_BZIP2) as zf:
        for member, content in items.items():
            zf.writestr(member, content)
    expect_refused(path, "unexpected compression")


@pytest.mark.parametrize("raw", ["Infinity", "1e999", "-Infinity"])
def test_infinite_count(tmp_path: Path, raw: str) -> None:
    path, _ = saved(tmp_path)

    def change(d: dict[str, Any]) -> None:
        text = json.dumps(json.loads(d["meta"].tobytes()) | {"counts": "@"})
        text = text.replace('"@"', '{"2018": {"read": ' + raw + "}}")
        d["meta"] = np.frombuffer(text.encode(), dtype=np.uint8)

    rewrite(path, change)
    expect_refused(path, "bad counts.*build again")


@pytest.mark.parametrize("value", [1999, 2026, 10**30, -1])
def test_max_file_year_out_of_range(tmp_path: Path, value: int) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, max_file_year=value)
    expect_refused(path, "max_file_year")


@pytest.mark.parametrize("year", ["1999", "2026", "0"])
def test_counts_year_out_of_range(tmp_path: Path, year: str) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, counts={year: {"read": 1}})
    expect_refused(path, "bad counts")


@pytest.mark.parametrize("value", ["x", None, True, 1.5, -1, [1]])
def test_bad_row_count(tmp_path: Path, value: object) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, rows=value)
    expect_refused(path, "row count|claims")


def test_row_count_over_the_cap(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, rows=cache.MAX_ROWS + 1)
    expect_refused(path, "claims")


def test_row_count_that_differs_from_the_columns(tmp_path: Path) -> None:
    path, built = saved(tmp_path)
    edit_meta(path, rows=len(built) + 1)
    expect_refused(path, "do not fit together")
    edit_meta(path, rows=len(built) - 1)
    expect_refused(path, "has shape")


def test_meta_is_read_before_the_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, format=99)
    seen: list[str] = []
    real = cache.read_array

    def spy(path: Path, name: str, *args: Any) -> Any:
        seen.append(name)
        return real(path, name, *args)

    monkeypatch.setattr(cache, "read_array", spy)
    expect_refused(path, "format 99")
    assert seen == ["meta"]


def test_meta_member_over_one_million_bytes(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    blob = np.frombuffer(b" " * 1_100_000, dtype=np.uint8)
    rewrite(path, lambda d: d.update(meta=blob))
    expect_refused(path, "too large")


def test_meta_header_claiming_over_one_million_bytes(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    put_member(path, "meta", fake_member(1_000_001, "|u1") + bytes(1_000_001))
    expect_refused(path, "has shape")


def header_with_shape(body: str) -> bytes:
    text = "{'descr': '|i1', 'fortran_order': False, 'shape': " + body + "}\n"
    return b"\x93NUMPY\x02\x00" + len(text).to_bytes(4, "little") + text.encode()


@pytest.mark.parametrize("body", ["[" * 300 + "]" * 300, "-" * 9000 + "1"])
def test_deeply_nested_npy_header(tmp_path: Path, body: str) -> None:
    path, _ = saved(tmp_path)
    put_member(path, "rating", header_with_shape(body))
    expect_refused(path, "cannot read.*build again")


def test_recursion_error_in_the_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = saved(tmp_path)

    def deep(*args: object) -> None:
        raise RecursionError("too deep")

    monkeypatch.setattr(cache, "read_array", deep)
    expect_refused(path, "cannot read.*build again")


def test_meta_without_sha256_is_refused(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)

    def change(d: dict[str, Any]) -> None:
        meta = json.loads(d["meta"].tobytes())
        del meta["sha256"]
        d["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)

    rewrite(path, change)
    expect_refused(path, "other input files")


def set_at(name: str, value: Any, index: int | None = None) -> Any:
    def change(d: dict[str, Any]) -> None:
        column = d[name].copy()
        column[len(column) // 2 if index is None else index] = value
        d[name] = column

    return change


def early_file_year(d: dict[str, Any]) -> None:
    set_at("file_year", 1999)(d)
    set_at("year", 1999)(d)


def set_year_offset(name: str, offset: int) -> Any:
    def change(d: dict[str, Any]) -> None:
        column = d[name].copy()
        column[len(column) // 2] = d["file_year"][len(column) // 2] + offset
        d[name] = column

    return change


def drop_bridge_by_one(d: dict[str, Any]) -> None:
    column = d["bridge"].copy()
    j = int(np.flatnonzero(column >= 1)[0]) + 1
    column[j] = column[j - 1] - 1
    d["bridge"] = column


def bridge_equals_key_count(d: dict[str, Any]) -> None:
    column = d["bridge"].copy()
    column[-1] = len(d["key_state"])
    d["bridge"] = column


OFF_BY_ONE = {
    "culvert -1": set_at("culvert", -1),
    "file_year before first": early_file_year,
    "year after file_year": set_year_offset("year", 1),
    "year 100 before file_year": set_year_offset("year", -100),
    "bridge -1": set_at("bridge", -1, 0),
    "bridge down by one": drop_bridge_by_one,
    "bridge equals key count": bridge_equals_key_count,
}


@pytest.mark.parametrize("case", list(OFF_BY_ONE))
def test_values_just_outside_the_limits(tmp_path: Path, case: str) -> None:
    path, built = saved(tmp_path)
    assert built.n_bridges > 2
    rewrite(path, OFF_BY_ONE[case])
    expect_refused(path, "out of range")


@pytest.mark.parametrize("value", [1.0001, 2])
def test_sample_just_above_one(tmp_path: Path, value: float) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, sample=value)
    expect_refused(path, "outside 0 to 1")


def test_cap_leaves_headroom_over_the_full_panel() -> None:
    assert cache.MAX_ROWS >= 1.3 * 8_761_015
    assert cache.MAX_ROWS <= 12_000_000


def valid_meta(rows: int) -> dict[str, Any]:
    return {
        "format": cache.FORMAT,
        "rows": rows,
        "code_version": bridgeplan.__version__,
        "sample": 1.0,
        "max_file_year": None,
        "counts": {},
        "sha256": {str(y): h for y, h in HASHES.items()},
    }


def test_row_count_boundary(tmp_path: Path) -> None:
    cache.check_meta(tmp_path, valid_meta(cache.MAX_ROWS), HASHES, None)
    cache.check_meta(tmp_path, valid_meta(0), HASHES, None)
    with pytest.raises(cache.CacheError, match="claims"):
        cache.check_meta(tmp_path, valid_meta(cache.MAX_ROWS + 1), HASHES, None)


def test_key_cap_leaves_headroom_over_the_estimated_bridge_count() -> None:
    assert cache.MAX_KEYS == 2_000_000
    assert cache.MAX_KEYS >= 2 * 890_000
    assert cache.MAX_KEYS <= 2_500_000


def test_keys_over_the_cap_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, built = saved(tmp_path)
    monkeypatch.setattr(cache, "MAX_KEYS", built.n_bridges - 1)
    with pytest.raises(cache.CacheError, match="has shape") as info:
        cache.load_panel(path, HASHES)
    assert str(info.value).endswith(cache.REBUILD)


def test_key_count_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, built = saved(tmp_path)
    monkeypatch.setattr(cache, "MAX_KEYS", built.n_bridges)
    assert cache.load_panel(path, HASHES).n_bridges == built.n_bridges
    monkeypatch.setattr(cache, "MAX_KEYS", built.n_bridges - 1)
    with pytest.raises(cache.CacheError, match="shape"):
        cache.load_panel(path, HASHES)


def test_key_member_over_the_cap_is_refused_by_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, built = saved(tmp_path)
    monkeypatch.setattr(cache, "MAX_KEYS", 0)
    monkeypatch.setattr(cache, "HEADER_SLACK", 0)
    with pytest.raises(cache.CacheError, match="too large"):
        cache.load_panel(path, HASHES)


META_NAMES = ["format", "code_version", "sample", "max_file_year", "counts", "rows"]


@pytest.mark.parametrize("key", META_NAMES)
def test_each_missing_meta_key(tmp_path: Path, key: str) -> None:
    path, _ = saved(tmp_path)

    def change(d: dict[str, Any]) -> None:
        meta = json.loads(d["meta"].tobytes())
        del meta[key]
        d["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)

    rewrite(path, change)
    expect_refused(path, "no readable metadata")


@pytest.mark.parametrize("value", ["1", 1.5, None, [1], True])
def test_format_that_is_not_an_int(tmp_path: Path, value: object) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, format=value)
    expect_refused(path, "bad format value.*build again")


@pytest.mark.parametrize("year", [2000, 2025])
def test_year_limits_accepted(tmp_path: Path, year: int) -> None:
    path, built = saved(tmp_path)

    def change(d: dict[str, Any]) -> None:
        d["file_year"] = np.full_like(d["file_year"], year)
        d["year"] = np.full_like(d["year"], year)

    rewrite(path, change)
    edit_meta(path, max_file_year=year, counts={str(year): {"read": 1}})
    assert len(cache.load_panel(path, HASHES)) == len(built)


@pytest.mark.parametrize("year", [1999, 2026])
def test_year_limits_refused(tmp_path: Path, year: int) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, max_file_year=year)
    expect_refused(path, "max_file_year")
    path, _ = saved(tmp_path)
    edit_meta(path, counts={str(year): {"read": 1}})
    expect_refused(path, "bad counts")
    path, _ = saved(tmp_path)

    def change(d: dict[str, Any]) -> None:
        d["file_year"] = np.full_like(d["file_year"], year)
        d["year"] = np.full_like(d["year"], year)

    rewrite(path, change)
    expect_refused(path, "out of range")


@pytest.mark.parametrize(
    "member",
    [
        b"\x93NUMPY\x01\x00" + b"\x05\x00" + b"not a dict",
        b"",
        b"\x93NU",
    ],
)
def test_garbage_array_member(tmp_path: Path, member: bytes) -> None:
    path, _ = saved(tmp_path)
    put_member(path, "rating", member)
    expect_refused(path, "cannot read.*build again")


@pytest.mark.parametrize(
    "error", [OSError, EOFError, NotImplementedError, zlib.error, MemoryError]
)
def test_reader_errors_become_cache_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    path, _ = saved(tmp_path)

    def fail(*args: object) -> None:
        raise error("boom")

    monkeypatch.setattr(cache, "read_array", fail)
    expect_refused(path, "cannot read.*build again")


@pytest.mark.parametrize("value", [None, [1]])
def test_counts_value_of_the_wrong_type(tmp_path: Path, value: object) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, counts={"2020": {"x": value}})
    expect_refused(path, "bad counts")


@pytest.mark.parametrize("value", [-1, -(10**9)])
def test_negative_count(tmp_path: Path, value: int) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, counts={"2020": {"x": value}})
    expect_refused(path, "bad counts.*build again")


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        ([7], "i1"),
        ([1, -2, 3, -4], "i1"),
        ([1, -2, 3, -4, 5], "i1"),
        ([1, -2, 3, -4, 5, 6, 7, 8, 9], "i1"),
        ([-5, 6, 7], "i2"),
        ([1, 2, 3], "i4"),
        ([0.5, 1.5, -2.5], "f4"),
    ],
)
def test_chunked_fill_round_trip(
    values: list[float], dtype: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cache, "CHUNK", 4)
    out = io.BytesIO()
    np.save(out, np.array(values, dtype=dtype))
    out.seek(0)
    monkeypatch.setattr(np, "empty", np.zeros)
    got = cache.read_array(Path("x.npz"), "col", out, 100, np.dtype(dtype))
    assert got.dtype == np.dtype(dtype)
    assert got.tolist() == values


def test_zero_count_loads(tmp_path: Path) -> None:
    path, _ = saved(tmp_path)
    edit_meta(path, counts={"2020": {"x": 0}})
    assert len(cache.load_panel(path, HASHES)) > 0


def test_file_size_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path, built = saved(tmp_path)
    size = path.stat().st_size
    monkeypatch.setattr(cache, "MAX_FILE_BYTES", size)
    assert len(cache.load_panel(path, HASHES)) == len(built)
    monkeypatch.setattr(cache, "MAX_FILE_BYTES", size - 1)
    expect_refused(path, "is over")


def test_member_size_boundary(tmp_path: Path) -> None:
    path, built = saved(tmp_path)
    rows = len(built)
    header = len(fake_member(rows))
    limit = rows + cache.HEADER_SLACK
    good = built.rating.astype(np.int8).tobytes()
    put_member(path, "rating", fake_member(rows) + good + bytes(limit - header - rows))
    assert len(cache.load_panel(path, HASHES)) == rows
    put_member(path, "rating", fake_member(rows) + bytes(limit - header + 1))
    expect_refused(path, "too large")
