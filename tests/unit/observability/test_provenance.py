"""Source identities must distinguish dirty code and be recoverable."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from trackmaniarl.observability import provenance
from trackmaniarl.observability.provenance import capture_source_snapshot, validate_source_snapshot


def _git(root: Path, *arguments: str) -> None:
    subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True)


@pytest.fixture
def source_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    # Some Windows data volumes assign a different owner to temporary directories.
    # Trust only this newly created fixture, and only for this test's subprocesses.
    config_count = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
    monkeypatch.setenv(f"GIT_CONFIG_KEY_{config_count}", "safe.directory")
    monkeypatch.setenv(f"GIT_CONFIG_VALUE_{config_count}", root.as_posix())
    monkeypatch.setenv("GIT_CONFIG_COUNT", str(config_count + 1))
    _git(root, "init")
    (root / "model.py").write_text("parameter = 1\n", encoding="utf-8")
    (root / ".gitignore").write_text("artifacts/\n.env\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(
        root,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-m",
        "base",
    )
    return root


def test_dirty_and_untracked_bytes_are_archived_without_touching_originals(
    source_tree: Path,
) -> None:
    destination = source_tree / "artifacts" / "provenance"
    clean = capture_source_snapshot(destination, root=source_tree)
    (source_tree / "model.py").write_text("parameter = 2\n", encoding="utf-8")
    (source_tree / "new_encoder.py").write_text("new = True\n", encoding="utf-8")
    (source_tree / ".env").write_text("private\n", encoding="utf-8")
    dirty = capture_source_snapshot(destination, root=source_tree)
    assert dirty["git_revision"] == clean["git_revision"]
    assert clean["dirty"] is False
    assert dirty["dirty"] is True
    assert dirty["snapshot_id"] != clean["snapshot_id"]
    with zipfile.ZipFile(dirty["archive_path"]) as archive:
        assert archive.read("model.py") == (source_tree / "model.py").read_bytes()
        assert archive.read("new_encoder.py") == (source_tree / "new_encoder.py").read_bytes()
        assert ".env" not in archive.namelist()
    assert Path(clean["archive_path"]).exists()
    assert (source_tree / "new_encoder.py").read_text(encoding="utf-8") == "new = True\n"
    assert (
        capture_source_snapshot(destination, root=source_tree)["snapshot_id"]
        == dirty["snapshot_id"]
    )


def test_deleted_files_and_tampered_archives_are_explicit(source_tree: Path) -> None:
    destination = source_tree / "artifacts"
    (source_tree / "model.py").unlink()
    snapshot = capture_source_snapshot(destination, root=source_tree)
    assert {"path": "model.py", "deleted": True, "tracked": True} in snapshot["files"]
    Path(snapshot["archive_path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="integrity check"):
        capture_source_snapshot(destination, root=source_tree)


def test_installed_source_without_git_has_content_identity(tmp_path: Path) -> None:
    package = tmp_path / "installed"
    package.mkdir()
    (package / "__init__.py").write_text('"""Installed code."""\n', encoding="utf-8")
    snapshot = capture_source_snapshot(tmp_path / "snapshots", root=package)
    assert snapshot["git_revision"] is None
    assert snapshot["dirty"] is None
    assert (
        snapshot["archive_sha256"]
        == hashlib.sha256(Path(snapshot["archive_path"]).read_bytes()).hexdigest()
    )


def test_validation_uses_relocated_bundle_and_rejects_forged_identity(source_tree: Path) -> None:
    source = capture_source_snapshot(source_tree / "artifacts", root=source_tree)
    directory = Path(source["archive_path"]).parent
    copied = source_tree / "artifacts" / "copied"
    shutil.copytree(directory, copied)
    manifest = copied / "manifest.json"
    validated = validate_source_snapshot(manifest)
    assert Path(validated["archive_path"]) == copied / "source.zip"
    (copied / "source.zip").write_bytes(b"corrupt copied archive")
    with pytest.raises(ValueError, match="integrity check"):
        validate_source_snapshot(manifest)
    assert validate_source_snapshot(directory / "manifest.json")["status"] == "captured"
    payload = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    payload["snapshot_id"] = "forged"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="identity failed"):
        validate_source_snapshot(manifest)


def test_matching_archive_hash_does_not_excuse_invalid_zip(source_tree: Path) -> None:
    snapshot = capture_source_snapshot(source_tree / "artifacts", root=source_tree)
    archive = Path(snapshot["archive_path"])
    archive.write_bytes(b"not a zip")
    snapshot["archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest = archive.parent / "manifest.json"
    manifest.write_text(json.dumps(snapshot), encoding="utf-8")
    with pytest.raises(ValueError, match="valid ZIP"):
        validate_source_snapshot(manifest)


def test_unversioned_snapshot_rejects_files_added_during_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "installed"
    source.mkdir()
    (source / "model.py").write_bytes(b"value = 1\n")
    collect = provenance._collect_sources

    def mutate(tree: provenance._SourceTree, destination: Path) -> tuple:
        result = collect(tree, destination)
        (source / "new_encoder.py").write_bytes(b"new = True\n")
        return result

    monkeypatch.setattr(provenance, "_collect_sources", mutate)
    with pytest.raises(RuntimeError, match="File set changed"):
        capture_source_snapshot(tmp_path / "snapshots", root=source)
