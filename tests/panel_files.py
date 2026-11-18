from pathlib import Path

from nbi_fixtures import bridge_line, make_line, write_zip


def write_all(files: dict[int, list[str]], folder: Path) -> dict[int, Path]:
    raw = {}
    for year, texts in files.items():
        raw[year] = folder / f"{year}.zip"
        write_zip(raw[year], texts)
    return raw


def messy() -> dict[int, list[str]]:
    return {
        2018: [
            bridge_line("1", "0616", "6"),
            bridge_line("1", "0616", "5"),
            bridge_line("2", "0616", "7", culvert="4"),
            bridge_line("3", "0616", "7", deck=" "),
            make_line(300, record_type="2"),
            make_line(300),
            bridge_line("4", "0616", "6", deck="X"),
        ],
        2019: [
            bridge_line("1", "0616", "4"),
            bridge_line("1", "0618", "6"),
            bridge_line("2", "0616", "X", deck="X"),
            bridge_line("5", "0119", "6", year_built="1999"),
            bridge_line("6", "0119", "N", deck="N", superstructure="N"),
        ],
        2020: [
            bridge_line("1", "0618", "6"),
            bridge_line("1", "0620", "9"),
            bridge_line("1", "0620", "X", deck="X"),
            bridge_line("5", "0119", "6", reconstructed="2005"),
            bridge_line("7", "0125", "6"),
            bridge_line("7", "0620", "2"),
            bridge_line("2", "0616", "5", deck="X"),
        ],
    }
