from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from trackmaniarl.core.runtime import resolve_run, validate_resolved_run
from trackmaniarl.core.spec import (
    RunSpec,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "readme" / "examples"
ALL_MARKDOWN_FILES = (
    ROOT / "README.md",
    ROOT / "CHANGELOG.md",
    ROOT / "CONTRIBUTING.md",
    ROOT / "SECURITY.md",
    *sorted((ROOT / "readme").rglob("*.md")),
    *sorted((ROOT / "docs").rglob("*.md")),
    *sorted((ROOT / "benchmarks").rglob("*.md")),
    *sorted((ROOT / "examples").rglob("*.md")),
    *sorted((ROOT / "openplanet").rglob("*.md")),
)
YAML_EXAMPLES = tuple(sorted((*EXAMPLES.glob("*.yaml"), *EXAMPLES.glob("*.yml"))))
FULL_RUN_EXAMPLES = tuple(path for path in YAML_EXAMPLES if ".fragment." not in path.name)
INLINE_LINK = re.compile(r"!?\[[^]]*]\(\s*(<[^>]+>|[^)\s]+)")
REFERENCE_LINK = re.compile(r"^\s{0,3}\[[^]]+]:\s*(<[^>]+>|\S+)")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$")
FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


@dataclass(frozen=True, slots=True)
class _MarkdownDestination:
    value: str
    line: int


def _example_id(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def _content_lines(markdown: str) -> list[tuple[int, str]]:
    content: list[tuple[int, str]] = []
    fence_marker = ""
    for line_number, line in enumerate(markdown.splitlines(), start=1):
        match = FENCE.match(line)
        if match is not None:
            marker = match.group(1)[0]
            if not fence_marker:
                fence_marker = marker
            elif marker == fence_marker:
                fence_marker = ""
            continue
        if not fence_marker:
            content.append((line_number, line))
    return content


def _markdown_destinations(markdown: str) -> tuple[_MarkdownDestination, ...]:
    destinations: list[_MarkdownDestination] = []
    for line_number, line in _content_lines(markdown):
        for match in INLINE_LINK.finditer(line):
            destinations.append(_MarkdownDestination(match.group(1).strip("<>"), line_number))
        reference = REFERENCE_LINK.match(line)
        if reference is not None:
            destinations.append(_MarkdownDestination(reference.group(1).strip("<>"), line_number))
    return tuple(destinations)


def _heading_slug(heading: str) -> str:
    text = re.sub(r"!?\[([^]]*)]\([^)]+\)", r"\1", heading)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text).replace("`", "")
    text = re.sub(r"\s+#+\s*$", "", text)
    text = "".join(
        character for character in text.lower() if character.isalnum() or character in " _-"
    )
    return re.sub(r"\s", "-", text)


def _markdown_anchors(path: Path) -> frozenset[str]:
    counts: dict[str, int] = {}
    anchors: set[str] = set()
    for _, line in _content_lines(path.read_text(encoding="utf-8")):
        match = HEADING.match(line)
        if match is None:
            continue
        base = _heading_slug(match.group(1))
        duplicate = counts.get(base, 0)
        counts[base] = duplicate + 1
        anchors.add(base if duplicate == 0 else f"{base}-{duplicate}")
    return frozenset(anchors)


def _has_exact_case(path: Path) -> bool:
    cursor = ROOT
    for part in path.relative_to(ROOT).parts:
        if part not in {child.name for child in cursor.iterdir()}:
            return False
        cursor /= part
    return True


def _check_destination(source: Path, destination: _MarkdownDestination) -> str | None:
    parsed = urlsplit(destination.value)
    if parsed.scheme or parsed.netloc:
        return None
    relative_path = unquote(parsed.path)
    target = source if not relative_path else (source.parent / relative_path).resolve()
    label = f"{source.relative_to(ROOT).as_posix()}:{destination.line}"
    if not target.is_relative_to(ROOT):
        return f"{label}: link escapes the repository: {destination.value}"
    if not target.exists() or not _has_exact_case(target):
        return f"{label}: missing or case-mismatched target: {destination.value}"
    if parsed.fragment and target.suffix.lower() == ".md":
        anchor = unquote(parsed.fragment)
        if anchor not in _markdown_anchors(target):
            return f"{label}: missing Markdown anchor #{anchor} in {target.relative_to(ROOT)}"
    return None


@pytest.mark.parametrize("path", FULL_RUN_EXAMPLES, ids=_example_id)
def test_full_yaml_example_resolves_and_completes_validation(path: Path, tmp_path: Path) -> None:
    spec = RunSpec.from_yaml(path)
    isolated = spec.model_copy(update={"artifacts_dir": tmp_path / "artifacts"})
    run = resolve_run(isolated, base_dir=path.parent)
    try:
        metrics = validate_resolved_run(run)
    finally:
        run.logger.close()

    assert metrics
    assert all(isinstance(value, float) for value in metrics.values())


def test_repository_relative_markdown_links_and_anchors_resolve() -> None:
    failures = [
        failure
        for source in ALL_MARKDOWN_FILES
        for destination in _markdown_destinations(source.read_text(encoding="utf-8"))
        if (failure := _check_destination(source, destination)) is not None
    ]

    assert not failures, "\n" + "\n".join(failures)


def test_pypi_readme_uses_absolute_links_independent_of_release_tags() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # PyPI needs absolute URLs. Using main avoids 404s between a version bump
    # and publication of its tag; local targets are checked before publication.
    expected_blob_prefix = "/TrackmaniaRL/TrackmaniaRL/blob/main/"
    expected_raw_prefix = "/TrackmaniaRL/TrackmaniaRL/main/"
    failures: list[str] = []

    for destination in _markdown_destinations(readme):
        parsed = urlsplit(destination.value)
        label = f"README.md:{destination.line}"
        if not parsed.scheme and not parsed.netloc and parsed.path:
            failures.append(f"{label}: PyPI cannot resolve relative link {destination.value}")
        elif parsed.hostname == "github.com" and parsed.path.startswith(
            "/TrackmaniaRL/TrackmaniaRL/"
        ):
            if parsed.path in {
                "/TrackmaniaRL/TrackmaniaRL/releases/latest",
                "/TrackmaniaRL/TrackmaniaRL/tags",
            }:
                continue
            if not parsed.path.startswith(expected_blob_prefix):
                failures.append(f"{label}: repository link depends on a tag: {destination.value}")
            else:
                target = ROOT / unquote(parsed.path.removeprefix(expected_blob_prefix))
                if not target.is_file():
                    failures.append(f"{label}: repository target does not exist: {target}")
        elif parsed.hostname == "raw.githubusercontent.com" and parsed.path.startswith(
            "/TrackmaniaRL/TrackmaniaRL/"
        ):
            if not parsed.path.startswith(expected_raw_prefix):
                failures.append(f"{label}: raw media link depends on a tag: {destination.value}")
            else:
                target = ROOT / unquote(parsed.path.removeprefix(expected_raw_prefix))
                if not target.is_file():
                    failures.append(f"{label}: media target does not exist: {target}")

    assert not failures, "\n" + "\n".join(failures)


def test_benchmark_documentation_does_not_expose_private_wandb_links() -> None:
    benchmark = (ROOT / "docs/benchmarks/2026-09-05-v106b-policy199840-30-trial.md").read_text(
        encoding="utf-8"
    )

    assert "wandb.ai/dsc-pjatk-warsaw/my-trackmania-agent/runs" not in benchmark
    assert "`il7rr7dx`" in benchmark
    assert "`66se3dlg`" in benchmark
    assert "https://willdabney.com/publication/r2d2/" in benchmark
    assert "https://doi.org/10.1038/s41586-021-04357-7" in benchmark
