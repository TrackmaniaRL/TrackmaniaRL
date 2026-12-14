"""Render the repository's architecture diagram specifications."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from docs.diagrams.render_common import PALETTE, Bounds, TextLayout, node_content_layouts
from docs.diagrams.render_common import edge_label_position as _edge_label_position
from docs.diagrams.render_common import edge_points as _edge_points
from docs.diagrams.render_common import wrap as _wrap
from docs.diagrams.render_preview import render_svg

ROOT = Path(__file__).resolve().parent
ELEMENT_STYLE_DEFAULTS: dict[str, Any] = {
    "angle": 0,
    "strokeColor": "#1f2937",
    "backgroundColor": "transparent",
    "fillStyle": "solid",
    "strokeWidth": 2,
    "strokeStyle": "solid",
    "roughness": 0,
    "opacity": 100,
}


def _nonce(item_id: str, purpose: str) -> int:
    digest = hashlib.sha256(f"{item_id}:{purpose}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % 2_147_483_646 + 1


def _base(kind: str, item_id: str, bounds: Bounds) -> dict[str, Any]:
    return {
        "id": item_id,
        "type": kind,
        "x": bounds.x,
        "y": bounds.y,
        "width": bounds.width,
        "height": bounds.height,
        **ELEMENT_STYLE_DEFAULTS,
        "groupIds": [],
        "frameId": None,
        "roundness": {"type": 3},
        "seed": _nonce(item_id, "seed"),
        "version": 1,
        "versionNonce": _nonce(item_id, "version"),
        "isDeleted": False,
        "boundElements": [],
        "updated": 1,
        "link": None,
        "locked": False,
    }


def _text(item_id: str, label: str, layout: TextLayout) -> dict[str, Any]:
    wrapped = _wrap(label, layout.width, layout.size)
    lines = wrapped.count("\n") + 1
    bounds = Bounds(layout.x, layout.y, layout.width, lines * layout.size * 1.25)
    element = _base("text", item_id, bounds)
    element.update(_text_properties(label, wrapped, layout))
    return element


def _text_properties(label: str, wrapped: str, layout: TextLayout) -> dict[str, Any]:
    return {
        "strokeColor": layout.color,
        "fontSize": layout.size,
        "fontFamily": 2,
        "text": wrapped,
        "textAlign": layout.align,
        "verticalAlign": "middle",
        "containerId": None,
        "originalText": label,
        "autoResize": False,
        "lineHeight": 1.25,
    }


def _zone_frame(zone: dict[str, Any]) -> dict[str, Any]:
    bounds = Bounds(zone["x"], zone["y"], zone["w"], zone["h"])
    frame = _base("rectangle", f"zone-{zone['id']}", bounds)
    frame.update(
        {
            "strokeStyle": "solid",
            "strokeWidth": 0,
            "strokeColor": "transparent",
            "backgroundColor": "#f3f5f7",
            "opacity": 100,
        }
    )
    return frame


def _zone_elements(zone: dict[str, Any]) -> list[dict[str, Any]]:
    stroke = PALETTE[zone["color"]][0]
    layout = TextLayout(
        zone["x"] + 24,
        zone["y"] + 20,
        zone["w"] - 48,
        18,
        stroke,
        "left",
    )
    title = _text(f"zone-{zone['id']}-label", zone["label"], layout)
    return [_zone_frame(zone), title]


def _node_box(node: dict[str, Any], stroke: str, fill: str) -> dict[str, Any]:
    bounds = Bounds(node["x"], node["y"], node["w"], node["h"])
    box = _base(node.get("shape", "rectangle"), node["id"], bounds)
    box.update(
        {
            "strokeColor": stroke if node.get("shape") == "diamond" else "#cdd7e2",
            "backgroundColor": fill if node.get("shape") == "diamond" else "#ffffff",
            "strokeWidth": 1.5,
        }
    )
    return box


def _node_elements(node: dict[str, Any]) -> list[dict[str, Any]]:
    stroke, fill = PALETTE[node["color"]]
    elements = [_node_box(node, stroke, fill)]
    for suffix, label, layout in node_content_layouts(node):
        elements.append(_text(f"{node['id']}-{suffix}", label, layout))
    return elements


def _arrow_element(edge: dict[str, Any], points: list[list[float]], stroke: str) -> dict[str, Any]:
    start_x, start_y = points[0]
    relative = [[x - start_x, y - start_y] for x, y in points]
    # Linear elements keep their origin at the first point, but their dimensions
    # cover every bend, including routes that travel left or back upwards.
    xs, ys = zip(*points, strict=True)
    bounds = Bounds(start_x, start_y, max(xs) - min(xs), max(ys) - min(ys))
    arrow = _base("arrow", edge["id"], bounds)
    arrow.update(
        {
            "strokeColor": stroke,
            "strokeWidth": 1.75,
            "strokeStyle": edge.get("style", "solid"),
            "points": relative,
            "lastCommittedPoint": None,
            "startBinding": None,
            "endBinding": None,
            "startArrowhead": None,
            "endArrowhead": "arrow",
        }
    )
    return arrow


def _edge_label(
    edge: dict[str, Any], points: list[list[float]], stroke: str
) -> list[dict[str, Any]]:
    label = edge.get("label")
    if not label:
        return []
    label_x, label_y = edge.get("label_at", _edge_label_position(points))
    layout = TextLayout(label_x - 90, label_y - 28, 180, 18, stroke, "center")
    return [_text(f"{edge['id']}-label", label, layout)]


def _edge_elements(edge: dict[str, Any], nodes: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    points = _edge_points(edge, nodes)
    stroke = PALETTE[edge.get("color", "slate")][0]
    return [_arrow_element(edge, points, stroke), *_edge_label(edge, points, stroke)]


def _note_elements(note: dict[str, Any]) -> list[dict[str, Any]]:
    fill = PALETTE[note.get("color", "slate")][1]
    bounds = Bounds(note["x"], note["y"], note["w"], note["h"])
    box = _base("rectangle", note["id"], bounds)
    box.update({"strokeColor": "transparent", "backgroundColor": fill, "strokeWidth": 0})
    layout = TextLayout(note["x"] + 20, note["y"] + 16, note["w"] - 40, 18, "#1f2937", "left")
    return [
        box,
        _text(f"{note['id']}-text", note["text"], layout),
    ]


def _scene_elements(spec: dict[str, Any], nodes: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    elements: list[dict[str, Any]] = []
    title_layout = TextLayout(40, 57, spec["width"] - 80, 34, "#152b43", "left")
    subtitle_layout = TextLayout(40, 113, spec["width"] - 80, 18, "#536579", "left")
    elements.extend(
        [
            _text(
                "eyebrow",
                spec.get("eyebrow", "TRACKMANIARL / SYSTEM GUIDE"),
                TextLayout(40, 20, spec["width"] - 80, 18, "#087d74", "left"),
            ),
            _text("title", spec["title"], title_layout),
            _text("subtitle", spec["subtitle"], subtitle_layout),
        ]
    )
    for zone in spec["zones"]:
        elements.extend(_zone_elements(zone))
    for edge in spec["edges"]:
        elements.extend(_edge_elements(edge, nodes))
    for node in spec["nodes"]:
        elements.extend(_node_elements(node))
    for note in spec.get("notes", []):
        elements.extend(_note_elements(note))
    return elements


def build_scene(spec: dict[str, Any]) -> dict[str, Any]:
    nodes = {node["id"]: node for node in spec["nodes"]}
    return {
        "type": "excalidraw",
        "version": 2,
        "source": "https://excalidraw.com",
        "elements": _scene_elements(spec, nodes),
        "appState": {"gridSize": None, "viewBackgroundColor": "#ffffff"},
        "files": {},
    }


def render_diagrams(specs: Path, previews: Path, *, excalidraw_dir: Path | None = None) -> None:
    """Render each spec to SVG and optionally export editable Excalidraw scenes."""
    previews.mkdir(parents=True, exist_ok=True)
    if excalidraw_dir is not None:
        excalidraw_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(specs.glob("*.spec.json")):
        spec = json.loads(path.read_text(encoding="utf-8"))
        stem = path.name.removesuffix(".spec.json")
        (previews / f"{stem}.svg").write_text(render_svg(spec), encoding="utf-8")
        if excalidraw_dir is not None:
            scene = json.dumps(build_scene(spec), ensure_ascii=False, indent=2)
            (excalidraw_dir / f"{stem}.excalidraw").write_text(scene + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--excalidraw-dir", type=Path, help="Also write editable scenes here.")
    args = parser.parse_args()
    render_diagrams(ROOT / "specs", ROOT / "previews", excalidraw_dir=args.excalidraw_dir)


if __name__ == "__main__":
    main()
