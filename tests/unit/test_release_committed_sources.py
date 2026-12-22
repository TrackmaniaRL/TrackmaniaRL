from __future__ import annotations

import base64
import csv
import hashlib
import io
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts.release import check_distribution


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def committed_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, dict[str, tuple[str, bool]]]:
    monkeypatch.chdir(tmp_path)
    _git("init", "-q")
    _git("config", "user.name", "Release Test")
    _git("config", "user.email", "release-test@example.invalid")
    Path("trackmaniarl").mkdir()
    Path("trackmaniarl/module.py").write_bytes(b"committed\n")
    Path("LICENSE").write_bytes(b"license\n")
    Path("NOTICE").write_bytes(b"notice\n")
    Path(".gitattributes").write_bytes(b"/trackmaniarl/frozen.txt -text\n")
    Path("trackmaniarl/frozen.txt").write_bytes(b"frozen\n")
    Path("trackmaniarl/binary.bin").write_bytes(b"binary\x00\n")
    Path(".gitignore").write_bytes(b"ignored.py\n")
    _git("add", ".")
    _git("commit", "-qm", "release test")
    commit = _git("rev-parse", "HEAD")
    resolved, files = check_distribution._release_tree(commit)
    assert resolved == commit
    return commit, files


def _archives(  # noqa: PLR0913
    tmp_path: Path,
    *,
    source: bytes = b"committed\n",
    extra_sdist: dict[str, bytes] | None = None,
    extra_wheel: dict[str, bytes] | None = None,
) -> tuple[Path, Path]:
    wheel, sdist = tmp_path / "test.whl", tmp_path / "test.tar.gz"
    sources = {"trackmaniarl/module.py": source, **(extra_sdist or {})}
    with tarfile.open(sdist, "w:gz") as archive:
        for path, value in sources.items():
            member = tarfile.TarInfo(f"trackmaniarl-2.0.0/{path}")
            member.size = len(value)
            archive.addfile(member, io.BytesIO(value))
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("trackmaniarl/module.py", source)
        for path, value in (extra_wheel or {}).items():
            archive.writestr(path, value)
    return wheel, sdist


def test_release_checks_membership_against_commit_even_when_checkout_differs(
    committed_checkout: tuple[str, dict[str, tuple[str, bool]]],
    tmp_path: Path,
    subtests: pytest.Subtests,
) -> None:
    _, files = committed_checkout
    Path("trackmaniarl/private.py").write_bytes(b"untracked\n")
    Path("trackmaniarl/module.py").unlink()
    for kind in ("wheel", "sdist"):
        with subtests.test(kind=kind, case="extra"):
            kwargs = {"extra_" + kind: {"trackmaniarl/private.py": b"untracked\n"}}
            wheel, sdist = _archives(tmp_path, **kwargs)
            with pytest.raises(RuntimeError, match="not a committed regular file"):
                check_distribution._validate_release_sources(wheel, sdist, "2.0.0", files)

        with subtests.test(kind=kind, case="missing"):
            wheel, sdist = _archives(tmp_path)
            if kind == "wheel":
                with zipfile.ZipFile(wheel, "w"):
                    pass
            else:
                with tarfile.open(sdist, "w:gz"):
                    pass
            with pytest.raises(RuntimeError, match=r"is missing: trackmaniarl/module\.py"):
                check_distribution._validate_release_sources(wheel, sdist, "2.0.0", files)


def test_release_accepts_only_committed_content_with_allowed_text_conversions(
    committed_checkout: tuple[str, dict[str, tuple[str, bool]]],
    tmp_path: Path,
    subtests: pytest.Subtests,
) -> None:
    _, files = committed_checkout
    module = Path("trackmaniarl/module.py")
    with subtests.test(case="modified source matches checkout"):
        module.write_bytes(b"modified\n")
        wheel, sdist = _archives(tmp_path, source=module.read_bytes())
        with pytest.raises(RuntimeError, match="differs from the release commit"):
            check_distribution._validate_release_sources(wheel, sdist, "2.0.0", files)

    with subtests.test(case="Windows text checkout"):
        module.write_bytes(b"committed\r\n")
        wheel, sdist = _archives(tmp_path, source=module.read_bytes())
        check_distribution._validate_release_sources(wheel, sdist, "2.0.0", files)

    for path, changed in (
        ("trackmaniarl/frozen.txt", b"frozen\r\n"),
        ("trackmaniarl/binary.bin", b"binary\x00\r\n"),
    ):
        with (
            subtests.test(path=path),
            pytest.raises(RuntimeError, match="differs from the release commit"),
        ):
            check_distribution._validate_committed_member(
                path, changed, files, tmp_path / "test.whl"
            )


def _metadata_archives(tmp_path: Path, changed: str | None = None) -> tuple[Path, Path]:
    tmp_path.mkdir()
    root = "trackmaniarl-2.0.0/"
    dist = "trackmaniarl-2.0.0.dist-info/"
    sdist_data = {
        "PKG-INFO": b"metadata\n",
        "setup.cfg": b"[egg_info]\n",
        **{
            "TrackmaniaRL.egg-info/" + name: b"generated\n"
            for name in (
                "PKG-INFO",
                "SOURCES.txt",
                "dependency_links.txt",
                "entry_points.txt",
                "requires.txt",
                "top_level.txt",
            )
        },
    }
    wheel_data = {
        dist + name: b"generated\n"
        for name in ("METADATA", "WHEEL", "entry_points.txt", "top_level.txt")
    }
    if changed and changed.startswith("sdist:"):
        sdist_data[changed.removeprefix("sdist:")] = b"unapproved\n"
    if changed and changed.startswith("wheel:"):
        wheel_data[dist + changed.removeprefix("wheel:")] = b"unapproved\n"
    wheel, sdist = tmp_path / "test.whl", tmp_path / "test.tar.gz"
    with tarfile.open(sdist, "w:gz") as package:
        for name, content in sdist_data.items():
            member = tarfile.TarInfo(root + name)
            member.size = len(content)
            package.addfile(member, io.BytesIO(content))
    record = dist + "RECORD"
    record_buffer = io.StringIO(newline="")
    writer = csv.writer(record_buffer, lineterminator="\n")
    for name, content in wheel_data.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=")
        writer.writerow([name, "sha256=" + digest.decode("ascii"), str(len(content))])
    writer.writerow([record, "", ""])
    with zipfile.ZipFile(wheel, "w") as package:
        for name, content in wheel_data.items():
            package.writestr(name, content)
        package.writestr(record, record_buffer.getvalue())
    return wheel, sdist


def test_release_generated_metadata_and_record_match_reference(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    expected_wheel, expected_sdist = _metadata_archives(tmp_path / "expected")
    wheel, sdist = _metadata_archives(tmp_path / "clean")
    check_distribution._validate_generated_metadata(
        wheel, sdist, expected_wheel, expected_sdist, "2.0.0"
    )
    for changed in ("sdist:setup.cfg", "wheel:METADATA"):
        with subtests.test(changed=changed):
            wheel, sdist = _metadata_archives(tmp_path / changed.split(":")[0], changed)
            with pytest.raises(
                RuntimeError, match=r"generated metadata .* differs from the commit"
            ):
                check_distribution._validate_generated_metadata(
                    wheel, sdist, expected_wheel, expected_sdist, "2.0.0"
                )
