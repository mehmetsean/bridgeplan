import re
from pathlib import Path
from typing import Any

DOC = (Path(__file__).resolve().parent.parent / "docs" / "benchmark.md").read_text(
    encoding="utf-8"
)
HEAD = re.compile(r"^(.+), level (\S+): (\d+) bridges", re.M)
OPTIONS = re.compile(r"^  options (\d+) before pruning, (\d+) after", re.M)
MILP = re.compile(
    r"^  MILP status (\S+), (\S+) s \(includes the LP\), gap (\S+), step (\S+),"
    r" heuristic (yes|no)$",
    re.M,
)
METHOD = re.compile(
    r"^  (worst_first|worst_first_menu|greedy_ratio|milp) +(\S+) +(\S+) +(\S+) +(\S+)$",
    re.M,
)


def record() -> str:
    start = DOC.index("## Record")
    first = DOC.index("```", start)
    last = DOC.index("```", first + 3)
    return DOC[first:last]


def blocks() -> list[dict[str, Any]]:
    text = record()
    spots = [m.start() for m in HEAD.finditer(text)]
    out = []
    for a, b in zip(spots, [*spots[1:], len(text)], strict=True):
        part = text[a:b]
        milp = MILP.search(part)
        options = OPTIONS.search(part)
        assert milp is not None and options is not None
        rows = {
            m.group(1): (float(m.group(3)), float(m.group(4)))
            for m in METHOD.finditer(part)
        }
        out.append(
            {
                "status": milp.group(1),
                "gap": float(milp.group(3)),
                "heuristic": milp.group(5),
                "before": int(options.group(1)),
                "after": int(options.group(2)),
                "rows": rows,
            }
        )
    return out


def test_the_record_has_the_seven_runs_and_every_method_row() -> None:
    found = blocks()
    assert len(found) == 7
    for b in found:
        assert list(b["rows"]) == [
            "worst_first",
            "worst_first_menu",
            "greedy_ratio",
            "milp",
        ]


def test_every_share_in_the_record_is_its_objective_over_the_milp_objective() -> None:
    for b in blocks():
        best = b["rows"]["milp"][0]
        assert best > 0
        for objective, share in b["rows"].values():
            assert abs(objective / best - share) < 1e-4


def test_the_status_counts_and_gap_range_quoted_in_the_page_match_the_record() -> None:
    found = blocks()
    limited = [b for b in found if b["status"] == "time_limit"]
    assert len(limited) == 6
    assert [b["status"] for b in found].count("optimal") == 1
    assert all(b["heuristic"] == "yes" for b in limited)
    assert all(b["gap"] > 0 for b in limited)
    assert "Six of the seven runs stopped at the 60 second limit" in DOC
    gaps = [b["gap"] for b in limited]
    quoted = re.search(r"their gaps are (\S+) to (\S+)\.", DOC)
    assert quoted is not None
    assert float(quoted.group(1)) == min(gaps)
    assert float(quoted.group(2)) == max(gaps)
    done = next(b for b in found if b["status"] == "optimal")
    assert f"gap {done['gap']:.4g}" in DOC
    assert done["heuristic"] == "no"


def test_the_share_ranges_quoted_in_the_page_match_the_record() -> None:
    found = blocks()
    line = next(x for x in DOC.splitlines() if x.startswith("- The greedy ratio plan"))
    for name, label in (
        ("greedy_ratio", "The greedy ratio plan reached"),
        ("worst_first_menu", "worst-first-menu"),
        ("worst_first", "and worst-first"),
    ):
        shares = [b["rows"][name][1] for b in found]
        assert f"{label} {min(shares):.4f} to {max(shares):.4f}" in line


def test_the_pruning_range_quoted_in_the_page_matches_the_record() -> None:
    cuts = [100 * (1 - b["after"] / b["before"]) for b in blocks()]
    assert f"Pruning removed {min(cuts):.2f} to {max(cuts):.2f} percent" in DOC
