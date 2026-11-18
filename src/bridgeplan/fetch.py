"""Download the pinned NBI yearly files and read them safely.

Rules:
- Only https URLs on the hosts in ALLOWED_HOSTS are opened, and every redirect
  is checked the same way. Nothing downloaded is ever run.
- Files are downloaded one at a time, streamed to disk, and checked against the
  sha256 pinned in sources.json. A mismatch stops the run and prints the new hash.
- Zip members must have flat names (no folders, no absolute names, no ..), stay
  under the size caps, and are read as a stream. The caps count bytes actually read.
- The --out folder must resolve to a folder strictly inside the base folder
  (the current folder by default). Any symlink on the way, in the folder path or
  as a file name we write, is refused.
"""

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from http.client import HTTPMessage
from pathlib import Path
from typing import IO
from urllib.parse import urlsplit

from bridgeplan import nbi

ALLOWED_HOSTS = ("www.fhwa.dot.gov",)
SOURCES_PATH = Path(__file__).with_name("sources.json")
FIRST_YEAR = 2000
LAST_YEAR = 2025
MAX_ZIP_BYTES = 200_000_000
MAX_MEMBER_BYTES = 100_000_000
MAX_TOTAL_BYTES = 500_000_000
MAX_MEMBERS = 200
MAX_LINE = 4096
CHUNK = 1 << 20
TIMEOUT_SECONDS = 60.0
MEMBER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._()-]*")

Opener = Callable[[str], AbstractContextManager[IO[bytes]]]


class FetchError(Exception):
    pass


class HashMismatch(FetchError):
    def __init__(self, year: int, expected: str, actual: str) -> None:
        super().__init__(
            f"sha256 mismatch for {year}: pinned {expected}, got {actual}. "
            "FHWA may have corrected the file. Check it, then change the pin in "
            "sources.json in a reviewed PR with a CHANGELOG line."
        )
        self.year = year
        self.expected = expected
        self.actual = actual


@dataclass(frozen=True)
class Source:
    year: int
    url: str
    sha256: str
    zip_bytes: int
    unzipped_bytes: int
    record_length: int
    members: int


@dataclass(frozen=True)
class FetchedFile:
    year: int
    path: Path
    sha256: str
    zip_bytes: int


def check_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise FetchError(f"only https URLs are allowed, got {url!r}")
    if parts.hostname not in ALLOWED_HOSTS or "@" in parts.netloc:
        raise FetchError(f"host not allowed: {url!r}")
    if parts.port not in (None, 443):
        raise FetchError(f"port not allowed: {url!r}")


def _entry(year: int, raw: object) -> Source:
    if not isinstance(raw, dict):
        raise FetchError(f"sources.json: entry for {year} is not an object")
    for key in ("zip_bytes", "unzipped_bytes", "record_length", "members"):
        value = raw.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise FetchError(f"sources.json {year}: {key} must be a positive integer")
    url = raw.get("url")
    digest = raw.get("sha256")
    if not isinstance(url, str):
        raise FetchError(f"sources.json {year}: url must be a string")
    check_url(url)
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise FetchError(f"sources.json {year}: sha256 must be 64 lowercase hex digits")
    if raw["record_length"] != nbi.expected_length(year):
        raise FetchError(f"sources.json {year}: record_length does not match nbi.py")
    return Source(
        year,
        url,
        digest,
        raw["zip_bytes"],
        raw["unzipped_bytes"],
        raw["record_length"],
        raw["members"],
    )


def parse_sources(data: object) -> dict[int, Source]:
    if not isinstance(data, dict):
        raise FetchError("sources.json must be an object")
    if data.get("schema") != 1:
        raise FetchError("sources.json: unknown schema")
    years = data.get("years")
    wanted = {str(y) for y in range(FIRST_YEAR, LAST_YEAR + 1)}
    if not isinstance(years, dict) or set(years) != wanted:
        raise FetchError(
            f"sources.json: years must be exactly {FIRST_YEAR} to {LAST_YEAR}"
        )
    return {int(y): _entry(int(y), years[y]) for y in sorted(years)}


def load_sources(path: Path | None = None) -> dict[int, Source]:
    text = (path or SOURCES_PATH).read_text(encoding="utf-8")
    return parse_sources(json.loads(text))


class CheckedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def build_handlers() -> tuple[urllib.request.BaseHandler, ...]:
    return (
        urllib.request.ProxyHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.UnknownHandler(),
        CheckedRedirect(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    )


def build_director() -> urllib.request.OpenerDirector:
    director = urllib.request.OpenerDirector()
    for handler in build_handlers():
        director.add_handler(handler)
    return director


def open_url(url: str) -> AbstractContextManager[IO[bytes]]:
    check_url(url)
    request = urllib.request.Request(url, headers={"User-Agent": "bridgeplan"})
    try:
        return build_director().open(request, timeout=TIMEOUT_SECONDS)  # type: ignore[no-any-return]
    except (urllib.error.URLError, OSError) as e:
        raise FetchError(f"download failed for {url}: {e}") from e


def safe_out_dir(out: Path, base: Path) -> Path:
    base_path = Path(os.path.abspath(base.resolve()))
    target = Path(os.path.abspath(base_path / out))
    if target == base_path or base_path not in target.parents:
        raise FetchError(f"--out {out} is outside {base_path}, use a folder inside it")
    current = base_path
    for part in target.relative_to(base_path).parts:
        current = current / part
        if current.is_symlink():
            raise FetchError(f"--out goes through a symlink: {current}")
    if current.exists() and not current.is_dir():
        raise FetchError(f"--out is not a folder: {current}")
    current.mkdir(parents=True, exist_ok=True)
    return current


def check_members(
    zf: zipfile.ZipFile,
    member_cap: int = MAX_MEMBER_BYTES,
    total_cap: int = MAX_TOTAL_BYTES,
    max_members: int = MAX_MEMBERS,
) -> None:
    infos = zf.infolist()
    if len(infos) > max_members:
        raise FetchError(f"zip has more than {max_members} members")
    total = 0
    for info in infos:
        name = info.filename
        if not MEMBER_NAME.fullmatch(name) or ".." in name:
            raise FetchError(f"refused zip member name {name!r}")
        if info.file_size > member_cap:
            raise FetchError(f"zip member {name!r} is larger than {member_cap} bytes")
        total += info.file_size
    if total > total_cap:
        raise FetchError(f"zip members together are larger than {total_cap} bytes")


def read_lines(
    path: Path,
    member_cap: int = MAX_MEMBER_BYTES,
    total_cap: int = MAX_TOTAL_BYTES,
) -> Iterator[bytes]:
    total = 0
    with zipfile.ZipFile(path) as zf:
        check_members(zf, member_cap, total_cap)
        for info in zf.infolist():
            if not info.filename.lower().endswith(".txt"):
                continue
            seen = 0
            with zf.open(info) as member:
                while line := member.readline(MAX_LINE):
                    seen += len(line)
                    total += len(line)
                    if seen > member_cap:
                        raise FetchError(f"zip member over {member_cap} bytes")
                    if total > total_cap:
                        raise FetchError(f"zip members together over {total_cap} bytes")
                    yield line


def gate_file(year: int, path: Path) -> nbi.YearReport:
    return nbi.check_year(year, read_lines(path))


def parse_years(text: str) -> list[int]:
    years: set[int] = set()
    for piece in text.split(","):
        match = re.fullmatch(r"(\d{4})(?:-(\d{4}))?", piece.strip())
        if match is None:
            raise FetchError(f"bad years {text!r}, use 2000-2025 or 2003,2005")
        low = int(match.group(1))
        high = int(match.group(2) or low)
        if low > high or low < FIRST_YEAR or high > LAST_YEAR:
            raise FetchError(
                f"years must be {FIRST_YEAR} to {LAST_YEAR}, got {piece!r}"
            )
        years.update(range(low, high + 1))
    return sorted(years)


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _check_zip(path: Path) -> None:
    try:
        with zipfile.ZipFile(path) as zf:
            check_members(zf)
    except zipfile.BadZipFile as e:
        raise FetchError(f"{path.name} is not a zip file") from e


def _no_symlink(path: Path) -> None:
    if path.is_symlink():
        raise FetchError(f"refusing to write through a symlink: {path}")


def _download(source: Source, folder: Path, opener: Opener) -> FetchedFile:
    final = folder / f"{source.year}.zip"
    part = folder / f"{source.year}.zip.part"
    _no_symlink(final)
    _no_symlink(part)
    if final.exists() and _sha256_of(final) == source.sha256:
        _check_zip(final)
        return FetchedFile(source.year, final, source.sha256, final.stat().st_size)
    check_url(source.url)
    h = hashlib.sha256()
    size = 0
    try:
        with opener(source.url) as response, part.open("wb") as f:
            while chunk := response.read(CHUNK):
                size += len(chunk)
                if size > MAX_ZIP_BYTES:
                    raise FetchError(
                        f"{source.url} is larger than {MAX_ZIP_BYTES} bytes"
                    )
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != source.sha256:
            raise HashMismatch(source.year, source.sha256, h.hexdigest())
        _check_zip(part)
        os.replace(part, final)
    finally:
        part.unlink(missing_ok=True)
    return FetchedFile(source.year, final, source.sha256, size)


def fetch(
    years: Sequence[int],
    out: Path,
    sources: Mapping[int, Source] | None = None,
    opener: Opener | None = None,
    base: Path | None = None,
) -> list[FetchedFile]:
    pins = sources if sources is not None else load_sources()
    open_one = opener if opener is not None else open_url
    folder = safe_out_dir(out, base if base is not None else Path.cwd())
    done = []
    for year in years:
        if year not in pins:
            raise FetchError(f"no pinned source for {year}")
        done.append(_download(pins[year], folder, open_one))
    return done
