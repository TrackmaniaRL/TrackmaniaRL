from __future__ import annotations

import json
import re
import tomllib
from email.message import Message
from pathlib import Path
from typing import cast

import pytest
import yaml

from scripts.release import check_distribution, check_sdist, check_starter_lock

REPOSITORY = Path(__file__).resolve().parents[2]
PINNED_ACTION = re.compile(r"[^@]+@[0-9a-f]{40}")


def test_archive_validator_accepts_every_declared_public_extra() -> None:
    project = tomllib.loads((REPOSITORY / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    assert frozenset(extras) == check_distribution.PUBLIC_EXTRAS
    assert set(extras["all"]) == {
        item for key, group in extras.items() if key != "all" for item in group
    }
    for model in ("stack", "gru"):
        filename = f"camera-{model}-iqn.yaml"
        assert (REPOSITORY / "examples" / filename).read_text() == (
            REPOSITORY / "trackmaniarl/recipes" / filename
        ).read_text()


def _workflow() -> dict[str, object]:
    return yaml.safe_load(
        (REPOSITORY / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    )


def _commands(job: dict[str, object]) -> str:
    steps = job["steps"]
    assert isinstance(steps, list)
    return "\n".join(str(step.get("run", "")) for step in steps)


def _jobs() -> dict[str, dict[str, object]]:
    return cast(dict[str, dict[str, object]], _workflow()["jobs"])


def _step_named(job: dict[str, object], name: str) -> dict[str, object]:
    steps = cast(list[dict[str, object]], job["steps"])
    return next(step for step in steps if step.get("name") == name)


def test_distribution_contains_current_packaging_sources() -> None:
    scaffold_modules = {
        "trackmaniarl/project/scaffold.py",
        "trackmaniarl/project/scaffold_run_templates.py",
        "trackmaniarl/project/scaffold_templates.py",
    }
    wheel_members = check_distribution._wheel_required_members("2.0.0")
    sdist_members = check_distribution._sdist_required_members("trackmaniarl-2.0.0")
    assert scaffold_modules <= wheel_members
    assert {
        path.relative_to(REPOSITORY).as_posix()
        for path in (REPOSITORY / "trackmaniarl").rglob("*.py")
    } <= wheel_members
    assert {f"trackmaniarl-2.0.0/{name}" for name in scaffold_modules} <= sdist_members
    for path in sdist_members:
        relative = path.split("/", maxsplit=1)[1]
        assert (REPOSITORY / relative).is_file(), relative
    assert {
        f"trackmaniarl-2.0.0/{path}"
        for path in (
            ".github/workflows/ci.yml",
            ".github/workflows/release.yml",
            "docs/diagrams/arial-widths.json",
            "docs/diagrams/specs/runtime-architecture.spec.json",
            "docs/diagrams/previews/runtime-architecture.svg",
            "scripts/study/__main__.py",
            "scripts/release/check_distribution.py",
            "scripts/release/check_starter_lock.py",
            "scripts/release/distribution_sbom.py",
            "scripts/release/check_sdist.py",
            "readme/bc-transfer.md",
        )
    } <= sdist_members


def _assert_release_workflow_uploads_archives_and_spdx_sbom() -> None:
    jobs = _jobs()
    build = jobs["build"]
    build_steps = cast(list[dict[str, object]], build["steps"])
    artifact = next(
        step for step in build_steps if "actions/upload-artifact@" in str(step.get("uses", ""))
    )
    sbom = next(step for step in build_steps if "anchore/sbom-action@" in str(step.get("uses", "")))
    assert artifact["with"]["name"] == "release-dist"
    files = artifact["with"]["path"].splitlines()
    version = "${{ steps.validated.outputs.version }}"
    assert files == [
        f"dist/trackmaniarl-{version}-py3-none-any.whl",
        f"dist/trackmaniarl-{version}.tar.gz",
        "dist/trackmaniarl-release.spdx.json",
        "dist/SHA256SUMS",
    ]
    assert "--write-checksums --sbom-root sbom-root" in _commands(build)
    release = _commands(jobs["github-release"])
    assert "dist/*" not in release
    assert "SHA256SUMS.media" in release
    verify = _commands(jobs["verify-dist"])
    assert verify.count("scripts/release/check_starter_lock.py") == 2
    assert "Set-Content -Path $project" not in verify
    assert sbom["with"]["path"] == "sbom-root"
    assert sbom["with"]["format"] == "spdx-json"
    assert sbom["with"]["output-file"] == "dist/trackmaniarl-release.spdx.json"
    staging = str(_step_named(build, "Stage wheel and dependency metadata for the SBOM")["run"])
    assert '--with "torch==$TORCH_CPU_VERSION"' in staging
    assert "--with ./dist/*.whl" in staging
    assert "from importlib.metadata import distributions" in staging


def _assert_release_workflow_attests_archives_and_sbom() -> None:
    publish = _jobs()["attest-publish"]
    publish_steps = cast(list[dict[str, object]], publish["steps"])
    attestations = [
        step for step in publish_steps if str(step.get("uses", "")).startswith("actions/attest@")
    ]
    pep740 = next(
        step
        for step in publish_steps
        if str(step.get("uses", "")).startswith("astral-sh/attest-action@")
    )
    assert len(attestations) == 2
    assert any("sbom-path" in step["with"] for step in attestations)
    assert "dist/*.whl" in pep740["with"]["paths"]


def _assert_release_workflow_publishes_without_rebuilding() -> None:
    publish = _jobs()["attest-publish"]
    commands = _commands(publish)
    assert "uv build" not in commands
    # Let uv discover adjacent `.publish.attestation` files for each archive.
    assert _step_named(publish, "Publish the attested release to PyPI")["run"] == "uv publish"
    assert publish["environment"] == "pypi"
    assert publish["permissions"] == {
        "contents": "read",
        "id-token": "write",
        "attestations": "write",
        "artifact-metadata": "write",
    }
    assert "gh attestation verify" in commands
    assert "--predicate-type https://spdx.dev/Document/v2.3" in commands
    assert "pypi-attestations==0.0.30" in commands
    assert "pypi-attestations verify attestation" in commands


def _assert_pinned_actions(workflow: dict[str, object]) -> None:
    jobs = workflow["jobs"]
    for job in jobs.values():
        for step in job["steps"]:
            action = step.get("uses")
            if action is None:
                continue
            assert PINNED_ACTION.fullmatch(action), action
            if action.startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False
            if action.startswith("astral-sh/setup-uv@"):
                assert step["with"]["version"] == "${{ env.UV_VERSION }}"


def _assert_ci_workflow_uses_least_privilege_and_pinned_actions() -> None:
    workflow = yaml.safe_load(
        (REPOSITORY / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    assert workflow["permissions"] == {"contents": "read"}
    assert (
        workflow["concurrency"]["cancel-in-progress"]
        == "${{ github.event_name == 'pull_request' }}"
    )
    for job in (workflow["jobs"]["package"], _jobs()["verify-dist"]):
        commands = _commands(job)
        assert commands.index("scripts/release/check_distribution.py") < commands.index(
            "scripts/release/check_sdist.py"
        )
        assert "scripts/release/check_sdist.py dist/*.tar.gz" in commands
        assert commands.index("uv lock --directory") < commands.index(
            "scripts/release/check_starter_lock.py"
        )
    ci = _commands(workflow["jobs"]["package"])
    assert ci.index("sha256sum -- *.whl > SHA256SUMS") < ci.index("trackmaniarl init")
    assert "verify-dist" in _jobs()["attest-publish"]["needs"]
    _assert_pinned_actions(workflow)


def test_release_workflow_secures_and_publishes_canonical_artifacts() -> None:
    _assert_release_workflow_uploads_archives_and_spdx_sbom()
    _assert_release_workflow_attests_archives_and_sbom()
    _assert_release_workflow_publishes_without_rebuilding()
    _assert_pinned_actions(_workflow())
    _assert_ci_workflow_uses_least_privilege_and_pinned_actions()


def _assert_release_checksums_cover_exactly_archives_and_sbom(tmp_path: Path) -> None:
    subjects = tuple(tmp_path / name for name in ("package.whl", "package.tar.gz", "sbom.json"))
    for index, subject in enumerate(subjects):
        subject.write_bytes(f"subject-{index}".encode())
    checksums = tmp_path / "SHA256SUMS"
    check_distribution._write_checksums(subjects, checksums)
    check_distribution._verify_checksums(subjects, checksums)

    subjects[0].write_bytes(b"mutated")
    with pytest.raises(RuntimeError, match=r"Checksum mismatch: package\.whl"):
        check_distribution._verify_checksums(subjects, checksums)


def _assert_release_checksums_reject_unlisted_subjects(tmp_path: Path) -> None:
    subjects = (tmp_path / "package.whl",)
    subjects[0].write_bytes(b"wheel")
    checksums = tmp_path / "SHA256SUMS"
    check_distribution._write_checksums(subjects, checksums)
    checksums.write_text(
        checksums.read_text(encoding="utf-8") + f"{'0' * 64}  unexpected.txt\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="exactly the release subjects"):
        check_distribution._verify_checksums(subjects, checksums)


def test_release_checksums_bind_the_exact_subject_set(tmp_path: Path) -> None:
    _assert_release_checksums_cover_exactly_archives_and_sbom(tmp_path)
    _assert_release_checksums_reject_unlisted_subjects(tmp_path)
    _check_starter(tmp_path)
    _check_test_source_equivalence(tmp_path)


def _check_starter(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    wheel, sdist, sbom = check_distribution._release_subjects("1.5.0", dist)
    wheel.write_bytes(b"selected candidate")
    sdist.write_bytes(b"source")
    sbom.write_bytes(b"sbom")
    check_distribution._write_checksums((wheel, sdist, sbom), dist / "SHA256SUMS")
    check_distribution._validate_archive_set(wheel, sdist)
    (dist / "build.log").touch()
    with pytest.raises(RuntimeError, match=r"build\.log"):
        check_distribution._validate_archive_set(wheel, sdist)

    project = tmp_path / "agent"
    project.mkdir()
    lock = project / "uv.lock"
    source = (
        '[[package]]\nname="trackmaniarl"\nversion="1.5.0"\n'
        'source = { registry = "../dist" }\n'
        f'wheels = [{{ path = "{wheel.name}" }}]\n'
    )
    lock.write_text(source)
    check_starter_lock.verify_starter_lock(project, wheel)
    absolute = source.replace("../dist", dist.as_posix()).replace(wheel.name, wheel.as_posix())
    lock.write_text(absolute)
    check_starter_lock.verify_starter_lock(project, wheel)
    lock.write_text(absolute.replace(wheel.as_posix(), (project / wheel.name).as_posix()))
    with pytest.raises(RuntimeError, match="local release wheel"):
        check_starter_lock.verify_starter_lock(project, wheel)
    alternative = dist / wheel.name.replace("1.5.0", "1.5.1")
    alternative.write_bytes(b"second candidate")
    lock.write_text(source.replace("1.5.0", "1.5.1"))
    with pytest.raises(RuntimeError, match="different TrackmaniaRL version"):
        check_starter_lock.verify_starter_lock(project, wheel)
    lock.write_text(source.replace("../dist", "https://example.invalid"))
    with pytest.raises(RuntimeError, match="local release wheel"):
        check_starter_lock.verify_starter_lock(project, wheel)
    lock.write_text(source.replace("}]", ', hash = "sha256:' + "0" * 64 + '" }]'))
    with pytest.raises(RuntimeError, match="SHA256"):
        check_starter_lock.verify_starter_lock(project, wheel)
    lock.write_text(source)
    wheel.write_bytes(b"mutated")
    with pytest.raises(RuntimeError, match="SHA256"):
        check_starter_lock.verify_starter_lock(project, wheel)


def _check_test_source_equivalence(tmp_path: Path) -> None:
    checkout = tmp_path / "tree"
    artifact = tmp_path / "artifact"
    for directory in (checkout, artifact):
        (directory / "tests").mkdir(parents=True)
    name = "tests/test_axis.py"
    source = b"def test_axis():\n    for case in ('equal', 'asymmetric'):\n        assert case\n"
    (checkout / name).write_bytes(source.replace(b"\n", b"\r\n"))
    (artifact / name).write_bytes(source)
    check_sdist._compare_test_sources(checkout, artifact)
    (artifact / name).write_bytes(source.replace(b"'asymmetric'", b""))
    with pytest.raises(RuntimeError, match="test_axis"):
        check_sdist._compare_test_sources(checkout, artifact)


# Independent of the wheel metadata parser so a dropped edge is observable.
_DEPENDENCIES = {
    "gymnasium": "1.2",
    "numpy": "2.3",
    "pydantic": "2.12",
    "pyyaml": "6.0",
    "packaging": "26.0",
    "torch": "2.13.0+cpu",
    "zstandard": "0.25",
    "setuptools": "84.1.0",
}


def _valid_sbom() -> dict[str, object]:
    packages = [{"name": "trackmaniarl", "versionInfo": "2.0.0", "SPDXID": "SPDXRef-trackmaniarl"}]
    packages.extend(
        {"name": name, "versionInfo": version, "SPDXID": f"SPDXRef-{name}"}
        for name, version in _DEPENDENCIES.items()
    )
    relationships = [
        {
            "spdxElementId": f"SPDXRef-{name}",
            "relatedSpdxElement": "SPDXRef-trackmaniarl",
            "relationshipType": "DEPENDENCY_OF",
        }
        for name in _DEPENDENCIES
    ]
    return {"spdxVersion": "SPDX-2.3", "packages": packages, "relationships": relationships}


def test_release_sbom_requires_trackmaniarl_and_dependency_relationships(tmp_path: Path) -> None:
    project = tomllib.loads((REPOSITORY / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    metadata = Message()
    metadata["Version"] = "2.0.0"
    for dependency in project["dependencies"]:
        metadata["Requires-Dist"] = dependency
    metadata["Requires-Dist"] = 'ignored-win; sys_platform == "win32"'
    metadata["Requires-Dist"] = 'ignored-extra; extra == "vision"'
    sbom = tmp_path / "release.spdx.json"
    sbom.write_text(json.dumps(_valid_sbom()))
    for name, version in _DEPENDENCIES.items():
        info = tmp_path / f"{name}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n\n")
    check_distribution._validate_sbom(sbom, metadata, tmp_path)
    invalid = _valid_sbom()
    invalid["relationships"] = []
    sbom.write_text(json.dumps(invalid))
    with pytest.raises(RuntimeError, match="dependency relationships"):
        check_distribution._validate_sbom(sbom, metadata)

    for value, error in (
        (None, "relationships"),
        ("", "missing"),
        ("1", "satisfy"),
        ("99", "staged"),
    ):
        invalid = _valid_sbom()
        packages = cast(list[dict[str, str]], invalid["packages"])
        package = next(item for item in packages if item["name"] == "setuptools")
        if value is None:
            packages.remove(package)
        elif not value:
            del package["versionInfo"]
        else:
            package["versionInfo"] = value
        sbom.write_text(json.dumps(invalid))
        with pytest.raises(RuntimeError, match=error):
            check_distribution._validate_sbom(sbom, metadata, tmp_path)

    sbom.write_text(json.dumps({"spdxVersion": "SPDX-2.2", "packages": []}))
    with pytest.raises(RuntimeError, match=r"not an SPDX 2\.3 JSON document"):
        check_distribution._validate_sbom(sbom, metadata)
