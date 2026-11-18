import hashlib
import http.client
import io
import json
import re
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from http.client import HTTPMessage
from pathlib import Path
from typing import IO, Any

import pytest

from bridgeplan import fetch, nbi
from nbi_fixtures import good_lines

URL = "https://www.fhwa.dot.gov/bridge/nbi/2024nodel.zip"


def make_zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


def source_for(year: int, data: bytes, url: str = URL) -> fetch.Source:
    return fetch.Source(
        year=year,
        url=url,
        sha256=hashlib.sha256(data).hexdigest(),
        zip_bytes=len(data),
        unzipped_bytes=0,
        record_length=nbi.expected_length(year),
        members=1,
    )


class FakeOpener:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.calls: list[str] = []

    def __call__(self, url: str) -> AbstractContextManager[IO[bytes]]:
        self.calls.append(url)

        @contextmanager
        def manager() -> Iterator[IO[bytes]]:
            yield io.BytesIO(self.files[url])

        return manager()


def one_year(tmp_path: Path, year: int = 2024) -> tuple[fetch.Source, bytes, Path]:
    data = make_zip({"a.txt": b"hello\n"})
    out = tmp_path / "raw"
    return source_for(year, data), data, out


def test_real_sources_load_and_cover_every_year() -> None:
    sources = fetch.load_sources()
    assert sorted(sources) == list(range(2000, 2026))
    for year, s in sources.items():
        assert s.year == year
        assert re.fullmatch(r"[0-9a-f]{64}", s.sha256)
        assert s.url.startswith("https://www.fhwa.dot.gov/bridge/nbi/")
        assert s.url.endswith(".zip")
        assert s.record_length == nbi.expected_length(year)
        assert 0 < s.zip_bytes < fetch.MAX_ZIP_BYTES
        assert s.zip_bytes < s.unzipped_bytes <= fetch.MAX_TOTAL_BYTES


def good_data() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(Path(fetch.SOURCES_PATH).read_text())
    return data


def test_parse_sources_rejects_missing_year() -> None:
    data = good_data()
    del data["years"]["2010"]
    with pytest.raises(fetch.FetchError, match="years"):
        fetch.parse_sources(data)


def test_parse_sources_rejects_bad_schema() -> None:
    data = good_data()
    data["schema"] = 2
    with pytest.raises(fetch.FetchError, match="schema"):
        fetch.parse_sources(data)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("sha256", "abc", "sha256"),
        ("sha256", "A" * 64, "sha256"),
        ("url", "http://www.fhwa.dot.gov/bridge/nbi/2010.zip", "https"),
        ("url", "https://example.com/2010.zip", "host"),
        ("record_length", 433, "record_length"),
        ("zip_bytes", 0, "zip_bytes"),
        ("unzipped_bytes", "x", "unzipped_bytes"),
        ("url", 5, "url"),
    ],
)
def test_parse_sources_rejects_bad_entry(key: str, value: object, message: str) -> None:
    data = good_data()
    data["years"]["2010"][key] = value
    with pytest.raises(fetch.FetchError, match=message):
        fetch.parse_sources(data)


def test_parse_sources_rejects_non_object() -> None:
    with pytest.raises(fetch.FetchError, match="object"):
        fetch.parse_sources([])
    data = good_data()
    data["years"] = []
    with pytest.raises(fetch.FetchError, match="years"):
        fetch.parse_sources(data)
    data = good_data()
    data["years"]["2010"] = 5
    with pytest.raises(fetch.FetchError, match="2010"):
        fetch.parse_sources(data)


def test_allowed_hosts() -> None:
    assert fetch.ALLOWED_HOSTS == ("www.fhwa.dot.gov",)


@pytest.mark.parametrize(
    "url",
    [
        "http://www.fhwa.dot.gov/bridge/nbi/2024nodel.zip",
        "ftp://www.fhwa.dot.gov/bridge/nbi/2024nodel.zip",
        "file:///etc/passwd",
        "https://example.com/bridge/nbi/2024nodel.zip",
        "https://www.fhwa.dot.gov.example.com/x.zip",
        "https://user@www.fhwa.dot.gov/x.zip",
        "https://www.fhwa.dot.gov:8443/x.zip",
        "//www.fhwa.dot.gov/x.zip",
        "",
    ],
)
def test_check_url_refuses(url: str) -> None:
    with pytest.raises(fetch.FetchError):
        fetch.check_url(url)


def test_check_url_accepts_the_pinned_host() -> None:
    fetch.check_url(URL)
    fetch.check_url("https://www.fhwa.dot.gov:443/bridge/nbi/2000.zip")


def test_redirects_are_checked() -> None:
    handler = fetch.CheckedRedirect()
    req = urllib.request.Request(URL)
    headers = HTTPMessage()
    good = "https://www.fhwa.dot.gov/bridge/nbi/other.zip"
    assert handler.redirect_request(req, io.BytesIO(), 302, "Found", headers, good)
    for bad in ("http://www.fhwa.dot.gov/x.zip", "https://example.com/x.zip"):
        with pytest.raises(fetch.FetchError):
            handler.redirect_request(req, io.BytesIO(), 302, "Found", headers, bad)


def test_default_opener_refuses_bad_url_before_any_request() -> None:
    with pytest.raises(fetch.FetchError):
        fetch.open_url("http://www.fhwa.dot.gov/x.zip")


def test_default_opener_uses_checked_opener(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    class FakeResponse(io.BytesIO):
        pass

    class FakeDirector:
        def open(self, req: urllib.request.Request, timeout: float) -> IO[bytes]:
            seen.append(req.full_url)
            assert timeout == fetch.TIMEOUT_SECONDS
            return FakeResponse(b"zip")

    monkeypatch.setattr(fetch, "build_director", lambda: FakeDirector())
    with fetch.open_url(URL) as f:
        assert f.read() == b"zip"
    assert seen == [URL]


def test_build_director_has_no_plain_http() -> None:
    kinds = {type(h).__name__ for h in fetch.build_handlers()}
    assert "CheckedRedirect" in kinds
    assert "HTTPSHandler" in kinds
    assert "HTTPHandler" not in kinds
    assert "FileHandler" not in kinds
    assert "FTPHandler" not in kinds


def test_fetch_downloads_and_checks_hash(tmp_path: Path) -> None:
    source, data, out = one_year(tmp_path)
    opener = FakeOpener({URL: data})
    got = fetch.fetch([2024], out, {2024: source}, opener=opener, base=tmp_path)
    assert [g.year for g in got] == [2024]
    assert got[0].path == (tmp_path / "raw" / "2024.zip").resolve()
    assert got[0].path.read_bytes() == data
    assert got[0].sha256 == source.sha256
    assert not list(out.glob("*.part"))


def test_fetch_downloads_one_file_at_a_time(tmp_path: Path) -> None:
    d1 = make_zip({"a.txt": b"1\n"})
    d2 = make_zip({"b.txt": b"2\n"})
    u1 = "https://www.fhwa.dot.gov/bridge/nbi/2023nodel.zip"
    sources = {2023: source_for(2023, d1, u1), 2024: source_for(2024, d2)}
    opener = FakeOpener({u1: d1, URL: d2})
    fetch.fetch([2024, 2023], tmp_path / "raw", sources, opener=opener, base=tmp_path)
    assert opener.calls == [URL, u1]


def test_fetch_reuses_a_file_with_the_right_hash(tmp_path: Path) -> None:
    source, data, out = one_year(tmp_path)
    opener = FakeOpener({URL: data})
    fetch.fetch([2024], out, {2024: source}, opener=opener, base=tmp_path)
    fetch.fetch([2024], out, {2024: source}, opener=opener, base=tmp_path)
    assert opener.calls == [URL]


def test_fetch_replaces_a_file_with_the_wrong_hash(tmp_path: Path) -> None:
    source, data, out = one_year(tmp_path)
    out.mkdir()
    (out / "2024.zip").write_bytes(b"old")
    opener = FakeOpener({URL: data})
    fetch.fetch([2024], out, {2024: source}, opener=opener, base=tmp_path)
    assert (out / "2024.zip").read_bytes() == data


def test_fetch_stops_on_hash_mismatch_and_reports_new_hash(tmp_path: Path) -> None:
    source, data, out = one_year(tmp_path)
    changed = make_zip({"a.txt": b"changed\n"})
    opener = FakeOpener({URL: changed})
    with pytest.raises(fetch.HashMismatch) as e:
        fetch.fetch([2024], out, {2024: source}, opener=opener, base=tmp_path)
    new_hash = hashlib.sha256(changed).hexdigest()
    assert e.value.year == 2024
    assert e.value.expected == source.sha256
    assert e.value.actual == new_hash
    assert new_hash in str(e.value)
    assert not (out / "2024.zip").exists()
    assert not list(out.glob("*.part"))


def test_fetch_mismatch_stops_the_whole_run(tmp_path: Path) -> None:
    d1 = make_zip({"a.txt": b"1\n"})
    d2 = make_zip({"b.txt": b"2\n"})
    u1 = "https://www.fhwa.dot.gov/bridge/nbi/2023nodel.zip"
    sources = {2023: source_for(2023, d1, u1), 2024: source_for(2024, d2)}
    opener = FakeOpener({u1: b"not the pinned file", URL: d2})
    with pytest.raises(fetch.HashMismatch):
        fetch.fetch(
            [2023, 2024], tmp_path / "raw", sources, opener=opener, base=tmp_path
        )
    assert opener.calls == [u1]


def test_fetch_refuses_a_file_over_the_size_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, data, out = one_year(tmp_path)
    monkeypatch.setattr(fetch, "MAX_ZIP_BYTES", 10)
    with pytest.raises(fetch.FetchError, match="larger than"):
        fetch.fetch(
            [2024], out, {2024: source}, opener=FakeOpener({URL: data}), base=tmp_path
        )
    assert not list(out.glob("*.part"))


def test_fetch_refuses_a_zip_with_a_path_member(tmp_path: Path) -> None:
    data = make_zip({"../evil.txt": b"x\n"})
    source = source_for(2024, data)
    out = tmp_path / "raw"
    with pytest.raises(fetch.FetchError, match="member name"):
        fetch.fetch(
            [2024], out, {2024: source}, opener=FakeOpener({URL: data}), base=tmp_path
        )
    assert not (out / "2024.zip").exists()
    assert not (tmp_path / "evil.txt").exists()


def test_fetch_refuses_a_non_zip_with_the_right_hash(tmp_path: Path) -> None:
    data = b"this is not a zip"
    source = source_for(2024, data)
    with pytest.raises(fetch.FetchError, match="not a zip"):
        fetch.fetch(
            [2024],
            tmp_path / "raw",
            {2024: source},
            opener=FakeOpener({URL: data}),
            base=tmp_path,
        )


def test_fetch_unknown_year(tmp_path: Path) -> None:
    with pytest.raises(fetch.FetchError, match="no pinned source for 1999"):
        fetch.fetch([1999], tmp_path / "raw", {}, opener=FakeOpener({}), base=tmp_path)


def test_fetch_checks_the_pinned_url_again(tmp_path: Path) -> None:
    data = make_zip({"a.txt": b"x\n"})
    source = source_for(2024, data, "http://www.fhwa.dot.gov/x.zip")
    opener = FakeOpener({})
    with pytest.raises(fetch.FetchError, match="https"):
        fetch.fetch(
            [2024], tmp_path / "raw", {2024: source}, opener=opener, base=tmp_path
        )
    assert opener.calls == []


def test_fetch_uses_the_real_sources_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = fetch.load_sources()
    data = make_zip({"a.txt": b"x\n"})
    seen: list[str] = []

    def fake(url: str) -> AbstractContextManager[IO[bytes]]:
        seen.append(url)
        raise fetch.FetchError("stop here")

    monkeypatch.setattr(fetch, "open_url", fake)
    with pytest.raises(fetch.FetchError, match="stop here"):
        fetch.fetch([2010], tmp_path / "raw", base=tmp_path)
    assert seen == [real[2010].url]
    assert data


def test_fetch_without_a_given_opener_uses_open_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, data, out = one_year(tmp_path)
    monkeypatch.setattr(fetch, "open_url", FakeOpener({URL: data}))
    fetch.fetch([2024], out, {2024: source}, base=tmp_path)
    assert (out / "2024.zip").read_bytes() == data


def test_fetch_defaults_base_to_the_current_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, data, _ = one_year(tmp_path)
    monkeypatch.chdir(tmp_path)
    fetch.fetch([2024], Path("raw"), {2024: source}, opener=FakeOpener({URL: data}))
    assert (tmp_path / "raw" / "2024.zip").exists()


def test_safe_out_dir_accepts_a_folder_inside_base(tmp_path: Path) -> None:
    got = fetch.safe_out_dir(Path("data/raw"), tmp_path)
    assert got == (tmp_path / "data" / "raw").resolve()
    assert got.is_dir()


def test_safe_out_dir_accepts_an_absolute_path_inside_base(tmp_path: Path) -> None:
    got = fetch.safe_out_dir(tmp_path / "raw", tmp_path)
    assert got == (tmp_path / "raw").resolve()


@pytest.mark.parametrize("bad", ["..", "../x", "a/../../x", "/tmp", "/"])
def test_safe_out_dir_refuses_paths_outside_base(tmp_path: Path, bad: str) -> None:
    base = tmp_path / "work"
    base.mkdir()
    with pytest.raises(fetch.FetchError, match="outside"):
        fetch.safe_out_dir(Path(bad), base)


def test_safe_out_dir_refuses_the_base_itself(tmp_path: Path) -> None:
    with pytest.raises(fetch.FetchError, match="subfolder of the current folder"):
        fetch.safe_out_dir(Path("."), tmp_path)


def test_safe_out_dir_refuses_a_symlink_to_outside(tmp_path: Path) -> None:
    base = tmp_path / "work"
    base.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (base / "link").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(fetch.FetchError, match="symlink"):
        fetch.safe_out_dir(Path("link"), base)
    with pytest.raises(fetch.FetchError, match="symlink"):
        fetch.safe_out_dir(Path("link/raw"), base)
    assert list(elsewhere.iterdir()) == []


def test_safe_out_dir_refuses_a_symlink_that_stays_inside(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    with pytest.raises(fetch.FetchError, match="symlink"):
        fetch.safe_out_dir(Path("link"), tmp_path)


def test_safe_out_dir_refuses_a_file(tmp_path: Path) -> None:
    (tmp_path / "raw").write_text("x")
    with pytest.raises(fetch.FetchError, match="not a folder"):
        fetch.safe_out_dir(Path("raw"), tmp_path)


def test_fetch_refuses_a_symlinked_zip_name(tmp_path: Path) -> None:
    source, data, out = one_year(tmp_path)
    out.mkdir()
    target = tmp_path / "target.bin"
    target.write_bytes(b"keep")
    (out / "2024.zip").symlink_to(target)
    with pytest.raises(fetch.FetchError, match="symlink"):
        fetch.fetch(
            [2024], out, {2024: source}, opener=FakeOpener({URL: data}), base=tmp_path
        )
    assert target.read_bytes() == b"keep"


def test_fetch_refuses_a_symlinked_part_name(tmp_path: Path) -> None:
    source, data, out = one_year(tmp_path)
    out.mkdir()
    target = tmp_path / "target.bin"
    target.write_bytes(b"keep")
    (out / "2024.zip.part").symlink_to(target)
    with pytest.raises(fetch.FetchError, match="symlink"):
        fetch.fetch(
            [2024], out, {2024: source}, opener=FakeOpener({URL: data}), base=tmp_path
        )
    assert target.read_bytes() == b"keep"


def test_check_members_accepts_flat_names() -> None:
    z = zipfile.ZipFile(io.BytesIO(make_zip({"ab01.txt": b"x", "count.xls": b"y"})))
    fetch.check_members(z)


@pytest.mark.parametrize(
    "name",
    ["../x.txt", "/abs.txt", "dir/x.txt", "a\\b.txt", "..", "C:evil.txt"],
)
def test_check_members_refuses_bad_names(name: str) -> None:
    z = zipfile.ZipFile(io.BytesIO(make_zip({name: b"x"})))
    with pytest.raises(fetch.FetchError, match="member name"):
        fetch.check_members(z)


def test_check_members_refuses_oversize_member() -> None:
    z = zipfile.ZipFile(io.BytesIO(make_zip({"big.txt": b"x" * 100})))
    with pytest.raises(fetch.FetchError, match="larger than"):
        fetch.check_members(z, member_cap=50)


def test_check_members_refuses_oversize_total_and_count() -> None:
    z = zipfile.ZipFile(io.BytesIO(make_zip({"a.txt": b"x" * 40, "b.txt": b"x" * 40})))
    with pytest.raises(fetch.FetchError, match="together"):
        fetch.check_members(z, total_cap=60)
    with pytest.raises(fetch.FetchError, match="members"):
        fetch.check_members(z, max_members=1)


def write_zip(tmp_path: Path, members: dict[str, bytes]) -> Path:
    path = tmp_path / "x.zip"
    path.write_bytes(make_zip(members))
    return path


def test_read_lines_streams_text_members_only(tmp_path: Path) -> None:
    path = write_zip(
        tmp_path, {"A.TXT": b"one\r\ntwo\r\n", "c.xls": b"skip\n", "b.txt": b"three"}
    )
    assert list(fetch.read_lines(path)) == [b"one\r\n", b"two\r\n", b"three"]


def test_read_lines_enforces_the_caps_on_bytes_actually_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fetch, "check_members", lambda *args: None)
    path = write_zip(tmp_path, {"a.txt": b"x" * 10 + b"\n" + b"y" * 10 + b"\n"})
    with pytest.raises(fetch.FetchError, match="member over 15"):
        list(fetch.read_lines(path, member_cap=15))
    two = write_zip(tmp_path, {"a.txt": b"x" * 10 + b"\n", "b.txt": b"y" * 10 + b"\n"})
    with pytest.raises(fetch.FetchError, match="together over 15"):
        list(fetch.read_lines(two, total_cap=15))


def test_read_lines_refuses_overlong_lines(tmp_path: Path) -> None:
    path = write_zip(tmp_path, {"a.txt": b"x" * 10000 + b"\n"})
    with pytest.raises(fetch.FetchError, match="not an NBI file"):
        list(fetch.read_lines(path))


def test_read_lines_refuses_records_joined_without_line_breaks(
    tmp_path: Path,
) -> None:
    record = b"y" * 445
    path = write_zip(tmp_path, {"a.txt": record * 10 + b"\r\n"})
    with pytest.raises(fetch.FetchError, match="not an NBI file"):
        list(fetch.read_lines(path))


def test_read_lines_keeps_a_line_just_under_the_limit(tmp_path: Path) -> None:
    line = b"z" * (fetch.MAX_LINE - 1) + b"\n"
    path = write_zip(tmp_path, {"a.txt": line})
    assert list(fetch.read_lines(path)) == [line]


def test_read_lines_checks_names_first(tmp_path: Path) -> None:
    path = write_zip(tmp_path, {"../a.txt": b"x\n"})
    with pytest.raises(fetch.FetchError, match="member name"):
        list(fetch.read_lines(path))


def test_gate_file_runs_the_layout_gate(tmp_path: Path) -> None:
    lines = b"".join(good_lines(5000))
    path = write_zip(tmp_path, {"aa24.txt": lines})
    report = fetch.gate_file(2024, path)
    assert report.ok
    assert report.records == 5000


def test_parse_years() -> None:
    assert fetch.parse_years("2000-2003") == [2000, 2001, 2002, 2003]
    assert fetch.parse_years("2005") == [2005]
    assert fetch.parse_years("2003,2001-2002") == [2001, 2002, 2003]


@pytest.mark.parametrize("text", ["", "abc", "2003-2001", "2000-", "1999-2001", "2026"])
def test_parse_years_bad(text: str) -> None:
    with pytest.raises(fetch.FetchError):
        fetch.parse_years(text)


def test_open_url_error_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    class Failing:
        def open(self, req: urllib.request.Request, timeout: float) -> IO[bytes]:
            raise urllib.error.URLError("down")

    monkeypatch.setattr(fetch, "build_director", lambda: Failing())
    with pytest.raises(fetch.FetchError, match="down"):
        fetch.open_url(URL)


@pytest.mark.parametrize("url", ["http://www.fhwa.dot.gov/x.zip", "file:///etc/hosts"])
def test_director_cannot_open_other_schemes(url: str) -> None:
    with pytest.raises(urllib.error.URLError, match="unknown url type"):
        fetch.build_director().open(url)


def test_safe_out_dir_accepts_an_absolute_path_under_a_symlinked_base(
    tmp_path: Path,
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    got = fetch.safe_out_dir(link / "raw", link)
    assert got == (real / "raw").resolve()


def test_safe_out_dir_reports_a_folder_that_cannot_be_made(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        with pytest.raises(fetch.FetchError, match="Check the folder permissions"):
            fetch.safe_out_dir(Path("locked/raw"), tmp_path)
    finally:
        locked.chmod(0o700)


def test_open_new_file_refuses_a_symlink_and_replaces_a_stale_file(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.bin"
    target.write_bytes(b"keep")
    link = tmp_path / "x.part"
    link.symlink_to(target)
    with pytest.raises(fetch.FetchError, match="symlink"):
        fetch.open_new_file(link)
    assert target.read_bytes() == b"keep"
    stale = tmp_path / "y.part"
    stale.write_bytes(b"old")
    with fetch.open_new_file(stale) as f:
        f.write(b"new")
    assert stale.read_bytes() == b"new"


def test_open_new_file_reports_an_os_error(tmp_path: Path) -> None:
    with pytest.raises(fetch.FetchError, match="cannot write"):
        fetch.open_new_file(tmp_path / "missing" / "x.part")


class BrokenReader(io.BytesIO):
    def __init__(self, error: Exception) -> None:
        super().__init__(b"")
        self.error = error

    def read(self, size: int | None = -1) -> bytes:
        raise self.error


@pytest.mark.parametrize(
    "error",
    [
        http.client.IncompleteRead(b"ab"),
        TimeoutError("timed out"),
        ConnectionResetError("reset"),
    ],
)
def test_fetch_wraps_errors_during_the_stream(tmp_path: Path, error: Exception) -> None:
    source, _data, out = one_year(tmp_path)

    @contextmanager
    def opener(url: str) -> Iterator[IO[bytes]]:
        yield BrokenReader(error)

    with pytest.raises(fetch.FetchError, match="run fetch again") as e:
        fetch.fetch([2024], out, {2024: source}, opener=opener, base=tmp_path)
    assert URL in str(e.value)
    assert not list(out.glob("*.part"))


def test_fetch_reports_a_read_only_out_folder(tmp_path: Path) -> None:
    source, data, out = one_year(tmp_path)
    out.mkdir()
    out.chmod(0o500)
    try:
        with pytest.raises(fetch.FetchError, match="cannot write"):
            fetch.fetch(
                [2024],
                out,
                {2024: source},
                opener=FakeOpener({URL: data}),
                base=tmp_path,
            )
    finally:
        out.chmod(0o700)


def test_member_name_with_two_dots_inside_is_refused() -> None:
    z = zipfile.ZipFile(io.BytesIO(make_zip({"a..b.txt": b"x"})))
    with pytest.raises(fetch.FetchError, match="member name"):
        fetch.check_members(z)


def test_default_base_uses_the_logical_folder_when_it_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    monkeypatch.chdir(link)
    monkeypatch.setenv("PWD", str(link))
    assert fetch.default_base() == link
    monkeypatch.setenv("PWD", str(tmp_path))
    assert fetch.default_base() == Path.cwd()
    monkeypatch.delenv("PWD")
    assert fetch.default_base() == Path.cwd()


def test_fetch_refuses_a_folder_at_the_zip_name(tmp_path: Path) -> None:
    source, data, out = one_year(tmp_path)
    (out / "2024.zip").mkdir(parents=True)
    with pytest.raises(fetch.FetchError, match="Remove it, then run fetch again"):
        fetch.fetch(
            [2024], out, {2024: source}, opener=FakeOpener({URL: data}), base=tmp_path
        )


def test_read_lines_wraps_a_corrupted_member(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("a.txt", b"hello world\n" * 10)
    raw = bytearray(buf.getvalue())
    raw[raw.index(b"hello") + 2] ^= 0xFF
    path = tmp_path / "bad.zip"
    path.write_bytes(bytes(raw))
    with pytest.raises(fetch.FetchError, match="Delete the zip, then run fetch again"):
        list(fetch.read_lines(path))


def test_read_lines_wraps_a_file_that_is_not_a_zip(tmp_path: Path) -> None:
    path = tmp_path / "x.zip"
    path.write_bytes(b"not a zip")
    with pytest.raises(fetch.FetchError, match="cannot read x.zip"):
        list(fetch.read_lines(path))


def test_sha256_wraps_a_read_error(tmp_path: Path) -> None:
    missing = tmp_path / "gone.zip"
    with pytest.raises(fetch.FetchError, match="Check the file, then run fetch"):
        fetch._sha256_of(missing)


def test_check_zip_wraps_a_read_error(tmp_path: Path) -> None:
    missing = tmp_path / "gone.zip"
    with pytest.raises(fetch.FetchError, match="Check the file, then run fetch"):
        fetch._check_zip(missing)
