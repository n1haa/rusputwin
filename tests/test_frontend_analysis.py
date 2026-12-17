"""Контракт формы пользовательского анализа без браузерных зависимостей."""

from html.parser import HTMLParser

from rusputwin.backend.analysis import DEFAULT_THRESHOLD, FILE_FIELDS
from rusputwin.utils.paths import project_root


class AnalysisPage(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.elements = {}
        self.links = []
        self.scripts = []
        self.inputs = {}

    def handle_starttag(self, tag, attrs) -> None:
        attributes = dict(attrs)
        if "id" in attributes:
            element_id = attributes["id"]
            assert element_id not in self.elements, f"Повторяющийся id: {element_id}"
            self.elements[element_id] = (tag, attributes)
        if tag == "input" and "name" in attributes:
            self.inputs[attributes["name"]] = attributes
        if tag == "a":
            self.links.append(attributes.get("href"))
        if tag == "script":
            self.scripts.append(attributes.get("src"))


def test_analysis_form_matches_backend_contract() -> None:
    frontend = project_root() / "frontend"
    page = AnalysisPage()
    page.feed((frontend / "index.html").read_text(encoding="utf-8"))
    assert {"parks", "stats", "analysis"} <= page.elements.keys()
    assert "#analysis" in page.links
    tag, form = page.elements["analysis-form"]
    assert tag == "form"
    assert form["action"] == "/api/analyses"
    assert form["method"] == "post"
    assert form["enctype"] == "multipart/form-data"
    files = {name: attrs for name, attrs in page.inputs.items() if attrs["type"] == "file"}
    assert set(files) == set(FILE_FIELDS)
    assert {name for name, attrs in files.items() if "required" in attrs} == {"B04", "B08"}
    assert all(attrs["accept"] == ".tif,.tiff" for attrs in files.values())
    assert "analysis.js" in page.scripts
    assert (frontend / "analysis.js").is_file()
    assert "hidden" in page.elements["analysis-result"][1]


def test_ndvi_sliders_match_threshold_contract() -> None:
    frontend = project_root() / "frontend"
    page = AnalysisPage()
    page.feed((frontend / "index.html").read_text(encoding="utf-8"))
    for slider_id in ("park-threshold", "analysis-threshold", "result-threshold"):
        tag, threshold = page.elements[slider_id]
        assert tag == "input"
        assert threshold["type"] == "range"
        assert (threshold["min"], threshold["max"], threshold["step"]) == ("0", "1", "0.05")
        assert float(threshold["value"]) == DEFAULT_THRESHOLD
    assert page.elements["park-recalculation"][0] == "form"
    assert page.elements["analysis-recalculation"][0] == "form"
    assert page.scripts.index("threshold.js") < page.scripts.index("script.js")
