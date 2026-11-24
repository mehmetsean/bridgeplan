"""Read the FHWA unit cost page and write or check the CSV.

Usage:
  python scripts/make_unit_costs.py build PAGE.html [--out PATH]
  python scripts/make_unit_costs.py check PAGE.html [--csv PATH]

PAGE.html is a saved copy of https://www.fhwa.dot.gov/bridge/nbi/sd2025.cfm.
The page is read as text only. check needs the saved page, which the repo
does not hold, so CI runs only the fixture test.
"""

import argparse
import csv
import io
import sys
from collections.abc import Sequence
from html.parser import HTMLParser
from pathlib import Path

FIPS = {
    "Alabama": "01", "Alaska": "02", "Arizona": "04", "Arkansas": "05",
    "California": "06", "Colorado": "08", "Connecticut": "09", "Delaware": "10",
    "District of Columbia": "11", "Florida": "12", "Georgia": "13", "Hawaii": "15",
    "Idaho": "16", "Illinois": "17", "Indiana": "18", "Iowa": "19", "Kansas": "20",
    "Kentucky": "21", "Louisiana": "22", "Maine": "23", "Maryland": "24",
    "Massachusetts": "25", "Michigan": "26", "Minnesota": "27", "Mississippi": "28",
    "Missouri": "29", "Montana": "30", "Nebraska": "31", "Nevada": "32",
    "New Hampshire": "33", "New Jersey": "34", "New Mexico": "35", "New York": "36",
    "North Carolina": "37", "North Dakota": "38", "Ohio": "39", "Oklahoma": "40",
    "Oregon": "41", "Pennsylvania": "42", "Rhode Island": "44",
    "South Carolina": "45", "South Dakota": "46", "Tennessee": "47", "Texas": "48",
    "Utah": "49", "Vermont": "50", "Virginia": "51", "Washington": "53",
    "West Virginia": "54", "Wisconsin": "55", "Wyoming": "56", "Puerto Rico": "72",
}  # fmt: skip
HEADER = ["fips", "state", "nhs_usd_per_sqft", "non_nhs_usd_per_sqft"]
TOLERANCE = 0.03


class Tables(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tables: dict[str, list[list[str]]] = {}
        self.name = ""
        self.row: list[str] | None = None
        self.cell: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self.name = dict(attrs).get("id") or ""
            self.tables[self.name] = []
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = ""

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self.cell is not None and self.row is not None:
            self.row.append(" ".join(self.cell.replace("\xa0", " ").split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.tables[self.name].append(self.row)
            self.row = None

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.cell += data


def number(text: str) -> int:
    return int(text.replace(",", ""))


def used_costs(rows: list[list[str]], table: str) -> dict[str, int]:
    out: dict[str, int] = {}
    body = [r for r in rows if len(r) == 9]
    if not body or body[-1][0] != "Totals":
        raise ValueError(f"table {table}: no Totals row")
    for r in body[:-1]:
        name = r[0].replace("Of", "of")
        if name not in FIPS:
            raise ValueError(f"table {table}: unknown state {r[0]!r}")
        used, area, total = r[6], r[2], r[7]
        if not (used and area and total):
            raise ValueError(f"table {table}: {name} has an empty cell")
        ratio = number(used) * number(area) / number(total)
        if abs(ratio - 1) > TOLERANCE:
            raise ValueError(f"table {table}: {name} cost times area is off by {ratio}")
        out[name] = number(used)
    return out


def parse_page(text: str) -> list[list[str]]:
    parser = Tables()
    parser.feed(text)
    nhs = used_costs(parser.tables.get("a", []), "a")
    non = used_costs(parser.tables.get("b", []), "b")
    if set(nhs) != set(non):
        raise ValueError("tables a and b list different states")
    names = sorted(nhs, key=lambda n: FIPS[n])
    return [[FIPS[n], n, str(nhs[n]), str(non[n])] for n in names]


def to_csv(rows: list[list[str]]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(rows)
    return out.getvalue()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "check"])
    ap.add_argument("page", type=Path)
    ap.add_argument("--out", "--csv", dest="csv", type=Path)
    args = ap.parse_args(argv)
    default = Path(__file__).resolve().parent.parent
    path = args.csv or default / "src/bridgeplan/data/fhwa_unit_costs_2025.csv"
    try:
        text = to_csv(parse_page(args.page.read_text(encoding="utf-8")))
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.mode == "build":
        path.write_text(text, encoding="utf-8")
        return 0
    if path.read_text(encoding="utf-8") != text:
        print(f"error: {path} differs from the page", file=sys.stderr)
        return 1
    print("csv matches the page")
    return 0


if __name__ == "__main__":
    sys.exit(main())
