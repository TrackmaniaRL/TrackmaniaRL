from __future__ import annotations

import json
import runpy
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
DIAGRAMS = ROOT / "docs" / "diagrams"
EXPECTED_STEMS = (
    "camera-policy",
    "checkpoint-resume",
    "demonstration-timing",
    "distributed-security",
    "imitation-learning",
    "model-composition",
    "replay-sequence",
    "reward-decomposition",
    "runtime-architecture",
    "trackmania-integration",
)
with patch.object(sys, "path", [str(ROOT), *sys.path]):
    RENDERER = runpy.run_module("docs.diagrams.render", run_name="diagram_renderer")
BUILD_SCENE = cast(Callable[[dict[str, Any]], dict[str, Any]], RENDERER["build_scene"])
RENDER_SVG = cast(Callable[[dict[str, Any]], str], RENDERER["render_svg"])
PREVIEW_DOCUMENT = cast(
    Callable[[dict[str, Any], str, dict[str, Any], str], object], RENDERER["PreviewDocument"]
)
RENDER_HTML = cast(Callable[[object], str], RENDERER["render_html"])


def _spec(stem: str) -> dict[str, Any]:
    return cast(
        dict[str, Any],
        json.loads((DIAGRAMS / f"{stem}.spec.json").read_text(encoding="utf-8")),
    )


def _assert_previews_match_spec(stem: str) -> None:
    spec = _spec(stem)
    scene = BUILD_SCENE(spec)
    svg = RENDER_SVG(spec)

    assert json.loads((DIAGRAMS / f"{stem}.excalidraw").read_text(encoding="utf-8")) == scene
    assert (DIAGRAMS / f"{stem}-preview.svg").read_text(encoding="utf-8") == svg
    preview = PREVIEW_DOCUMENT(spec, svg, scene, stem)
    assert (DIAGRAMS / f"{stem}-preview.html").read_text(encoding="utf-8") == RENDER_HTML(preview)
    element_ids = [element["id"] for element in scene["elements"]]
    assert len(element_ids) == len(set(element_ids))


def test_committed_editable_and_web_previews_match_specs() -> None:
    for stem in EXPECTED_STEMS:
        _assert_previews_match_spec(stem)


def test_text_stays_inside_nodes_and_notes() -> None:
    for stem in EXPECTED_STEMS:
        spec = _spec(stem)
        elements = {element["id"]: element for element in BUILD_SCENE(spec)["elements"]}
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
                            ) <= 0.94, (stem, node["id"])
                        else:
                            assert node["x"] + 7 <= x <= node["x"] + node["w"] - 7
                            assert node["y"] + 7 <= y <= node["y"] + node["h"] - 7
