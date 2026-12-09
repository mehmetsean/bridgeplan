import json
from pathlib import Path
from typing import Any

import pytest

from bridgeplan import measured
from bridgeplan.markov import EmControl

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
SMALL = measured.Settings(
    kappas=(0.0, 50.0),
    control=EmControl(tol=None, max_steps=15),
    draws=30,
    origins=(2022,),
    multi_origins=(2016,),
)


@pytest.fixture(scope="module")
def block() -> dict[str, Any]:
    return measured.compute(measured.read_examples(EXAMPLES), SMALL)


def test_examples_panel_matches_the_manifest() -> None:
    manifest = json.loads((EXAMPLES / "manifest.json").read_text(encoding="ascii"))
    data = measured.read_examples(EXAMPLES)
    assert len(data) == manifest["rows"]
    assert data.n_bridges == manifest["bridges"]
    assert data.sample == manifest["sample"]


def test_sections_and_settings(block: dict[str, Any]) -> None:
    assert set(block) == {"schema", "settings", "panel", "baselines", "chain"}
    assert block["settings"]["em"] == {"steps": "fixed", "max_steps": 15}
    assert block["settings"]["origins"] == [2022]
    assert set(block["panel"]["transitions"]) == set(measured.RULES)
    assert block["panel"]["rows"] == 22417


def test_models_are_split_by_whether_they_need_em(block: dict[str, Any]) -> None:
    win = "2022"
    assert set(block["baselines"]["windows"][win]["models"]) == {
        "persistence",
        "empirical",
    }
    assert set(block["chain"]["windows"][win]["models"]) == {"pooled", "cohort"}
    assert block["chain"]["windows"][win]["kappa"] in SMALL.kappas
    boot = block["baselines"]["windows"][win]["bootstrap"]
    assert set(boot["vs"]["persistence"]) == {"empirical"}
    assert set(boot["vs"]["empirical"]) == {"persistence"}
    cboot = block["chain"]["windows"][win]["bootstrap"]
    assert set(cboot["vs"]["persistence"]) == {"pooled", "cohort"}
    assert set(cboot["vs_states"]["empirical"]) == {"pooled", "cohort"}
    assert cboot["n_states"] > 10


def test_sensitivity_rows_have_scores_and_no_intervals(
    block: dict[str, Any],
) -> None:
    for rule in ("any_rise", "items_only"):
        row = block["chain"]["sensitivity"][rule]["2022"]
        assert "bootstrap" not in row
        assert row["models"]["cohort"]["main"]["n"] > 0
    main_work = block["panel"]["transitions"]["main"]["work"]
    assert block["panel"]["transitions"]["any_rise"]["work"] >= main_work
    assert block["panel"]["transitions"]["items_only"]["work"] <= main_work


def test_multistep_rows(block: dict[str, Any]) -> None:
    res = block["chain"]["multistep"]["2016"]
    assert set(res["rows"]) == {"no_work", "all"}
    assert res["rows"]["all"]["n"] >= res["rows"]["no_work"]["n"] > 0
    assert 0 <= res["rows"]["all"]["auc"] <= 1


def test_compute_is_repeatable(block: dict[str, Any]) -> None:
    again = measured.compute(measured.read_examples(EXAMPLES), SMALL)
    assert measured.compare_blocks(block, again) == []


def test_describe_for_converging_em() -> None:
    assert measured.FULL_SETTINGS.describe()["em"]["steps"] == "until converged"
    assert measured.CI_SETTINGS.describe()["em"] == {
        "steps": "fixed",
        "max_steps": 500,
    }


def write_csv(folder: Path, text: str) -> None:
    (folder / measured.CSV_NAME).write_text(text, encoding="ascii")


def test_read_examples_errors(tmp_path: Path) -> None:
    with pytest.raises(measured.MeasuredError, match="is missing"):
        measured.read_examples(tmp_path)
    write_csv(tmp_path, "a,b\n1,2\n")
    with pytest.raises(measured.MeasuredError, match="not a bridgeplan"):
        measured.read_examples(tmp_path)
    header = (EXAMPLES / measured.CSV_NAME).read_text(encoding="ascii").split("\n")[0]
    write_csv(tmp_path, header + "\n")
    with pytest.raises(measured.MeasuredError, match="no rows"):
        measured.read_examples(tmp_path)
    write_csv(tmp_path, header + "\n014,000296,x,2,6,1,1925,0,24,8,64,0,73,0,2000\n")
    with pytest.raises(measured.MeasuredError, match="not a bridgeplan"):
        measured.read_examples(tmp_path)


def test_auc_gets_room_for_one_tied_pair() -> None:
    near = {"auc": 0.8635592321561141}
    moved = {"auc": 0.8635486265775798}
    assert measured.compare(near, moved, 1e-6) == []
    assert measured.compare({"auc": 0.86}, {"auc": 0.8602}, 1e-6) != []
    assert measured.compare({"brier": 0.02}, {"brier": 0.02001}, 1e-6) != []
    assert measured.compare({"auc": 0.5}, {"auc": 0.6}, 0.5) == []


def test_compare_rules() -> None:
    assert measured.compare({"a": 1.0}, {"a": 1.0 + 1e-10}, 1e-9) == []
    assert measured.compare({"a": 1.0}, {"a": 1.0 + 1e-8}, 1e-9) != []
    assert measured.compare({"a": 3}, {"a": 4}, 1.0) != []
    assert measured.compare({"a": 3}, {"a": 3}, 0.0) == []
    assert measured.compare({"a": True}, {"a": 1}, 0.0) != []
    assert measured.compare({"a": "x"}, {"a": "y"}, 0.0) == ["/a is 'y', expected 'x'"]
    assert measured.compare({"a": [1.0, 2.0]}, {"a": [1.0]}, 1e-9) != []
    assert measured.compare([1.0, 2.0], [1.0, 2.5], 1e-9) == [
        "[1] is 2.5, expected 2.0 within 1e-09"
    ]
    assert measured.compare({"a": 1}, {"b": 1}, 0.0) == ["/a is missing", "/b is new"]


def test_tolerances_differ_by_section() -> None:
    old = {"schema": 1, "settings": {}, "panel": {"x": 1.0}, "baselines": {"x": 1.0}}
    old["chain"] = {"x": 1.0}
    new = {**old, "chain": {"x": 1.0 + 1e-7}}
    assert measured.compare_blocks(old, new) == []
    new = {**old, "baselines": {"x": 1.0 + 1e-7}}
    assert measured.compare_blocks(old, new) != []
    new = {**old, "settings": {"a": 1}}
    assert measured.compare_blocks(old, new) != []


def test_load_packaged(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"ci": {"schema": 1}}), encoding="ascii")
    assert measured.load_packaged(path) == {"schema": 1}
    path.write_text("{", encoding="ascii")
    with pytest.raises(measured.MeasuredError, match="not readable"):
        measured.load_packaged(path)
    path.write_text(json.dumps({"ci": 3}), encoding="ascii")
    with pytest.raises(measured.MeasuredError, match="no ci block"):
        measured.load_packaged(path)
    with pytest.raises(measured.MeasuredError, match="not readable"):
        measured.load_packaged(tmp_path / "none.json")


def test_dump_is_sorted_and_ends_with_newline() -> None:
    text = measured.dump({"b": 1, "a": 2})
    assert text.endswith("\n")
    assert text.index('"a"') < text.index('"b"')
    with pytest.raises(ValueError, match="Out of range"):
        measured.dump({"a": float("nan")})
