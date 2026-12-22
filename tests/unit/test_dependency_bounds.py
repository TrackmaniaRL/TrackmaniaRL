from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from trackmaniarl.project.scaffold_templates import _pyproject

ROOT = Path(__file__).resolve().parents[2]


def test_dependency_bounds_cover_every_locked_version(subtests: pytest.Subtests) -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    dependencies = {
        **project["project"]["optional-dependencies"],
        "core": project["project"]["dependencies"],
        "dev": project["dependency-groups"]["dev"],
    }
    cases = (
        ("grpcio", ("distributed", "all", "dev"), ("1.82.1", "1.84.0"), ("1.84.1",)),
        (
            "certifi",
            ("wandb", "orchestrator", "all", "dev"),
            ("2026.2.25", "2026.10.18"),
            ("2026.10.19",),
        ),
        ("urllib3", ("wandb", "orchestrator", "all", "dev"), ("2.6.3", "2.7.0"), ("2.8.0",)),
        ("pydantic", ("core",), ("2.0.0", "2.3.0"), ("2.4.0", "2.12.5")),
        (
            "protobuf",
            ("distributed", "all", "dev"),
            ("5.27.0", "5.29.5", "6.30.0", "6.31.1", "6.32.0", "6.33.4", "6.33.4.post1"),
            ("5.29.6", "6.33.5", "7.0.0"),
        ),
        ("mamba-ssm", ("mamba", "all"), ("2.2.0", "2.2.6"), ("2.3.0", "2.3.2.post1")),
        ("setuptools", ("core",), ("84.0.0",), ("84.1.0",)),
    )
    for package, groups, blocked, allowed in cases:
        versions = {item["version"] for item in lock["package"] if item["name"] == package}
        for group in groups:
            with subtests.test(package=package, group=group):
                requirements = {r.name: r.specifier for r in map(Requirement, dependencies[group])}
                specifier = requirements[package]
                assert versions
                assert all(version not in specifier for version in blocked)
                assert all(version in specifier for version in (*allowed, *versions))


def test_build_and_torch_requirements_for_each_project(subtests: pytest.Subtests) -> None:
    for source in ("package", "starter", "trackmania"):
        with subtests.test(project=source):
            content = (
                (ROOT / "pyproject.toml").read_text(encoding="utf-8")
                if source == "package"
                else _pyproject("agent", template=source)
            )
            project = tomllib.loads(content)
            runtime = {
                r.name: r.specifier for r in map(Requirement, project["project"]["dependencies"])
            }
            build = {
                r.name: r.specifier for r in map(Requirement, project["build-system"]["requires"])
            }
            assert "2.13.0+cpu" in runtime["torch"]
            assert "2.12.1+cu132" not in runtime["torch"]
            assert "2.14.1+cu128" not in runtime["torch"]
            assert "84.0.0" not in build["setuptools"]
            assert "84.1.0" in build["setuptools"]
