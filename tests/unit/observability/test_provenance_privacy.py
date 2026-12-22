from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from trackmaniarl.observability import artifacts, provenance
from trackmaniarl.observability.provenance import capture_source_snapshot, validate_source_snapshot


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_snapshot_excludes_private_files_and_tracks_deletions(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "core.autocrlf", "false")
    files = {
        "safe[1].py": "value = 1  # SYNTHETIC_REMOVED_SECRET\n",
        "removed.py": "removed = True\n",
        "renamed.py": "renamed = True\n",
        "private.pem": "old\n",
        ".env.local.json": "old\n",
        "credentials.json": "old\n",
    }
    for name, content in files.items():
        (root / name).write_text(content, encoding="utf-8")
    _git(root, "add", "--all")
    _git(
        root,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-qm",
        "initial",
    )
    (root / "safe[1].py").write_text("value = 2\n", encoding="utf-8")
    for name in ("private.pem", ".env.local.json", "credentials.json"):
        (root / name).write_text("SYNTHETIC_PRIVATE_MARKER\n", encoding="utf-8")
    _git(root, "rm", "removed.py")
    _git(root, "mv", "renamed.py", "new-name.py")

    result = capture_source_snapshot(tmp_path / "snapshots", root=root)
    assert validate_source_snapshot(Path(result["archive_path"]).parent / "manifest.json")
    with zipfile.ZipFile(result["archive_path"]) as archive:
        assert set(archive.namelist()) == {"safe[1].py", "new-name.py"}
        assert archive.read("safe[1].py") == (root / "safe[1].py").read_bytes()
    assert any(item["path"] == "removed.py" and item.get("deleted") for item in result["files"])


def test_snapshot_rejects_known_private_content_without_echoing_it(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    cases = [
        ("run.yaml", "credential token", b"wandb_" + b"v1_" + b"a" * 20),
        ("main.py", "private key", b"-----BEGIN " + b"PRIVATE KEY-----"),
        ("pyproject.toml", "URL credentials", b"https://account" + b":password@example.invalid/"),
        ("run.yaml", "credential assignment", b"WANDB_API_KEY=" + b"example-value" * 4 + b"\n"),
        (
            "settings.json",
            "credential assignment",
            b'{"wandb_api_key": "' + b"example-value" * 4 + b'"}',
        ),
    ]
    for index, (name, category, content) in enumerate(cases):
        with subtests.test(filename=name, category=category):
            root = tmp_path / f"project-{index}"
            root.mkdir()
            path = root / name
            path.write_bytes(content)

            with pytest.raises(ValueError, match=category) as failure:
                capture_source_snapshot(tmp_path / "snapshots", root=root)

            assert content.decode() not in str(failure.value)
            assert path.name not in str(failure.value)


def test_explicit_project_root_excludes_siblings_in_a_git_repository(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    project = repo / "project"
    sibling = repo / "sibling"
    project.mkdir(parents=True)
    sibling.mkdir()
    _git(repo, "init", "-q")
    (project / "main.py").write_text("value = 1\n", encoding="utf-8")
    _git(repo, "add", "--all")
    _git(
        repo,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-qm",
        "initial",
    )
    (project / "main.py").write_text("value = 2\n", encoding="utf-8")
    (sibling / "notes.txt").write_text("SYNTHETIC_SIBLING_DATA", encoding="utf-8")
    result = capture_source_snapshot(tmp_path / "snapshots", root=project)
    with zipfile.ZipFile(result["archive_path"]) as archive:
        assert archive.namelist() == ["project/main.py"]
        assert archive.read("project/main.py") == (project / "main.py").read_bytes()
    assert validate_source_snapshot(Path(result["archive_path"]).parent / "manifest.json")


def test_failed_snapshot_does_not_log_private_filename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "library" / "trackmaniarl"
    observability = package / "observability"
    observability.mkdir(parents=True)
    token = "ghp_" + "a" * 36
    (package / f"{token}.py").write_text("value = 1\n", encoding="utf-8")
    monkeypatch.setattr(provenance, "__file__", str(observability / "provenance.py"))
    monkeypatch.setattr(artifacts, "_environment_snapshot", lambda _run: {"environment": {}})
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    artifacts._append_environment_snapshot(SimpleNamespace(base_dir=package, run_dir=run_dir))

    attempt_path = run_dir / "manifest-attempts.jsonl"
    contents = attempt_path.read_text(encoding="utf-8")
    attempt = json.loads(contents)
    assert token not in contents
    assert attempt["source_provenance"] == {
        "status": "unavailable",
        "reason": "source snapshot unavailable",
    }


def test_snapshot_rejects_valid_but_substituted_cache_entry(tmp_path: Path) -> None:
    expected = tmp_path / "expected"
    substituted = tmp_path / "substituted"
    for root, content in ((expected, "value = 1\n"), (substituted, "value = 2\n")):
        root.mkdir()
        (root / "main.py").write_text(content, encoding="utf-8")
    snapshots = tmp_path / "snapshots"
    expected_result = capture_source_snapshot(snapshots, root=expected)
    substituted_result = capture_source_snapshot(snapshots, root=substituted)
    expected_directory = Path(expected_result["archive_path"]).parent
    substituted_directory = Path(substituted_result["archive_path"]).parent

    for name in ("source.zip", "manifest.json"):
        (expected_directory / name).write_bytes((substituted_directory / name).read_bytes())

    with pytest.raises(ValueError, match="cache identity conflicts"):
        capture_source_snapshot(snapshots, root=expected)
