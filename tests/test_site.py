import json
import re
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

import pytest

from bridgeplan import outputs
from bridgeplan.safe_text import HIDDEN
from test_make_site_data import structure_ids

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
DASHES = (chr(0x2013), chr(0x2014))
SVG_NAMESPACE = "http://www.w3.org/2000/svg"
CSP = {
    "default-src": "'none'",
    "connect-src": "'self'",
    "img-src": "'self' data:",
    "style-src": "'self'",
    "script-src": "'self'",
}


class Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str]]] = []
        self.text: dict[str, str] = {}
        self.open: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        found = {k: v or "" for k, v in attrs}
        self.tags.append((tag, found))
        self.open.append(found.get("id", ""))

    def handle_endtag(self, tag: str) -> None:
        if self.open:
            self.open.pop()

    def handle_data(self, data: str) -> None:
        for name in self.open:
            if name:
                self.text[name] = self.text.get(name, "") + data


def parse() -> Page:
    page = Page()
    page.feed((SITE / "index.html").read_text(encoding="utf-8"))
    return page


def site_files() -> list[Path]:
    found = sorted(p for p in SITE.iterdir() if p.is_file())
    assert {p.name for p in found} == {"index.html", "style.css", "app.js", "data.json"}
    return found


def test_csp_blocks_everything_but_the_own_site() -> None:
    page = parse()
    metas = [a for t, a in page.tags if t == "meta" and "http-equiv" in a]
    assert len(metas) == 1
    assert metas[0]["http-equiv"] == "Content-Security-Policy"
    rules = {}
    for part in metas[0]["content"].split(";"):
        name, _, value = part.strip().partition(" ")
        rules[name] = value
    for name, value in CSP.items():
        assert rules[name] == value
    assert "unsafe" not in metas[0]["content"]
    assert "*" not in metas[0]["content"]


def test_no_external_url_is_loaded_or_linked() -> None:
    page = parse()
    checked = 0
    for tag, attrs in page.tags:
        for name in ("src", "href", "action", "srcset", "poster"):
            if name in attrs:
                checked += 1
                assert not re.match(r"(?i)\s*(https?:)?//", attrs[name]), (tag, name)
                assert ":" not in attrs[name].split("#")[0], (tag, name)
    assert checked >= 3
    css = (SITE / "style.css").read_text(encoding="utf-8")
    assert "http" not in css
    assert "@import" not in css
    js = (SITE / "app.js").read_text(encoding="utf-8")
    assert js.count("http") == 1
    assert SVG_NAMESPACE in js
    assert "XMLHttpRequest" not in js
    assert "document.cookie" not in js
    assert "localStorage" not in js
    assert "innerHTML" not in js
    assert js.count("fetch(") == 1
    assert 'fetch("data.json"' in js


def test_the_page_carries_no_inline_script_or_style() -> None:
    page = parse()
    for tag, attrs in page.tags:
        assert "style" not in attrs, tag
        assert not any(k.startswith("on") for k in attrs), tag
        if tag == "script":
            assert attrs.get("src") == "app.js"
    assert [t for t, _ in page.tags].count("script") == 1


def test_every_control_has_a_label() -> None:
    page = parse()
    labels = {a["for"] for t, a in page.tags if t == "label"}
    controls = [a for t, a in page.tags if t in ("input", "select", "textarea")]
    assert len(controls) == 2
    for attrs in controls:
        assert attrs["id"] in labels
    assert all(t != "button" for t, _ in page.tags)


def test_page_basics() -> None:
    page = parse()
    html = next(a for t, a in page.tags if t == "html")
    assert html["lang"] == "en"
    skip = next(a for t, a in page.tags if t == "a" and a.get("class") == "skip")
    assert skip["href"] == "#main"
    assert any(a.get("id") == "main" for _, a in page.tags)
    viewport = [a for t, a in page.tags if t == "meta" and a.get("name") == "viewport"]
    assert viewport[0]["content"] == "width=device-width, initial-scale=1"


def test_wide_tables_scroll_in_a_labeled_focusable_box() -> None:
    page = parse()
    boxes = [a for t, a in page.tags if a.get("class") == "scroll"]
    tables = [a for t, a in page.tags if t == "table"]
    assert len(boxes) == len(tables) == 9
    for attrs in boxes:
        assert attrs["tabindex"] == "0"
        assert attrs["role"] == "region"
        assert attrs["aria-label"].strip()


def test_every_id_the_script_uses_is_in_the_page() -> None:
    page = parse()
    ids = {a["id"] for _, a in page.tags if "id" in a}
    js = (SITE / "app.js").read_text(encoding="utf-8")
    used = set(re.findall(r'getElementById\("([^"]+)"\)', js))
    assert len(used) >= 15
    assert used <= ids


def spec_footer() -> str:
    spec = (ROOT / "docs" / "spec.md").read_text(encoding="utf-8")
    found = re.search(r'the demo footer (?:is planned to )?says?: "([^"]+)"', spec)
    assert found
    return found.group(1)


def test_footer_text_is_the_spec_liability_text() -> None:
    page = parse()
    footer = page.text["disclaimer"].strip()
    assert footer == spec_footer()
    assert footer == outputs.DISCLAIMER
    assert page.text["license"].strip() == outputs.NOTICE


def test_source_label_names_the_sample() -> None:
    text = parse().text["source"]
    assert "0.25 percent" in text
    assert "regression values" in text
    assert "not results for the whole country" in text


def finds_bridge(text: str, pairs: set[tuple[str, str]]) -> bool:
    for _, structure in pairs:
        pattern = rf"(?<![0-9A-Za-z#.\-_]){structure}(?![0-9A-Za-z\-_])"
        if re.search(pattern, text):
            return True
    return False


def test_the_site_names_no_bridge() -> None:
    pairs = structure_ids()
    assert len(pairs) > 2000
    for path in site_files():
        if path.name != "data.json":
            assert not finds_bridge(path.read_text(encoding="utf-8"), pairs), path.name


def test_the_bridge_scan_finds_a_planted_id() -> None:
    pairs = {("014", "000296"), ("014", "8594")}
    assert finds_bridge("<td>000296</td>", pairs)
    assert finds_bridge("bridge 8594.", pairs)
    assert not finds_bridge("color: #8594ab; 0.0002960", pairs)


def test_site_text_follows_the_writing_rules() -> None:
    for path in site_files():
        text = path.read_text(encoding="utf-8")
        assert not [c for c in text if unicodedata.category(c) in HIDDEN and c != "\n"]
        assert not [c for c in text if c in DASHES], path.name
        assert not re.search(r"\bwill\b", text, re.I), path.name
        assert text.isascii(), path.name


@pytest.mark.parametrize("name", ["index.html", "style.css", "app.js"])
def test_files_are_small(name: str) -> None:
    assert (SITE / name).stat().st_size < 30_000


def test_data_file_is_small() -> None:
    assert (SITE / "data.json").stat().st_size < 120_000


def test_demo_milp_equals_greedy_at_every_level_and_the_readme_says_so() -> None:
    data = json.loads((SITE / "data.json").read_text(encoding="utf-8"))
    levels = data["plans"]["by_level"]
    assert len(levels) == 5
    for level in levels.values():
        assert level["methods"]["milp"] == level["methods"]["greedy_ratio"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    demo = readme.split("## Demo\n")[1].split("\n## ")[0]
    assert "the MILP plan has the same values as the greedy ratio plan" in demo
    assert "set to a wider target gap than the full run" in demo
    assert "the page shows the gap of each level" in demo
    full = (ROOT / "src" / "bridgeplan" / "measured.json").read_text(encoding="utf-8")
    shown = {
        float(x["value"]) for x in data["plans"]["assumptions"] if x["name"] == "gap"
    }
    assert min(shown) > json.loads(full)["full"]["plan"]["gap"]
