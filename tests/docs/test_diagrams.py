"""Check the published diagrams and optional Excalidraw exports against their specs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from docs.diagrams.render import build_scene, render_diagrams

DIAGRAMS = Path(__file__).resolve().parents[2] / "docs" / "diagrams"
SPECS = DIAGRAMS / "specs"
PREVIEWS = DIAGRAMS / "previews"


def test_svg_previews_and_editable_exports_match_specs(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    generated = tmp_path / "previews"
    editable = tmp_path / "editable"
    render_diagrams(SPECS, generated, excalidraw_dir=editable)
    stems = {p.name.removesuffix(".spec.json") for p in SPECS.glob("*.spec.json")}
    assert stems
    assert {p.stem for p in PREVIEWS.glob("*.svg")} == stems
    for stem in sorted(stems):
        with subtests.test(diagram=stem):
            expected = (PREVIEWS / f"{stem}.svg").read_text(encoding="utf-8")
            assert (generated / f"{stem}.svg").read_text(encoding="utf-8") == expected
            scene = json.loads((editable / f"{stem}.excalidraw").read_text(encoding="utf-8"))
            assert scene["type"] == "excalidraw"
            element_ids = [element["id"] for element in scene["elements"]]
            assert len(element_ids) == len(set(element_ids))


def test_text_stays_inside_nodes_and_notes() -> None:
    for path in sorted(SPECS.glob("*.spec.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        elements = {element["id"]: element for element in build_scene(spec)["elements"]}
        for node in [*spec["nodes"], *spec.get("notes", [])]:
            for suffix in ("title", "formula", "detail", "text"):
                text = elements.get(f"{node['id']}-{suffix}")
                if text is None:
                    continue
                for x in (text["x"], text["x"] + text["width"]):
                    for y in (text["y"], text["y"] + text["height"]):
                        if node.get("shape") == "diamond":
                            assert (
                                abs(x - node["x"] - node["w"] / 2) / (node["w"] / 2)
                                + abs(y - node["y"] - node["h"] / 2) / (node["h"] / 2)
                            ) <= 0.94, (path.name, node["id"])
                        else:
                            assert node["x"] + 7 <= x <= node["x"] + node["w"] - 7
                            assert node["y"] + 7 <= y <= node["y"] + node["h"] - 7
