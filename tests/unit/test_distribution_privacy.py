from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from scripts.release.distribution_privacy import validate_archive_privacy, validate_member


def test_distribution_member_privacy(subtests: pytest.Subtests) -> None:
    for name in (".env.production", "a/.aws/config", "x/model.pt", "../outside.txt"):
        with subtests.test(path=name), pytest.raises(RuntimeError):
            validate_member(name, b"")
    token = "ghp_" + "a" * 36
    private = b"C:" + b"/Users/" + b"example-account/private"
    content = b"WANDB_API_KEY=" + b"example-value" * 4 + b"\n"
    for name, value, reason, redacted in (
        ("guide.md", private, "personal home path", "example-account"),
        ("settings.yaml", content, "credential assignment", "example-value"),
        (f"{token}.py", b"safe", "credential token", token),
    ):
        with subtests.test(reason=reason):
            with pytest.raises(RuntimeError, match=reason) as failure:
                validate_member(name, value)
            assert redacted not in str(failure.value)

    for name, template in (
        (".env-example", b"WANDB_API_KEY=\n"),
        ("settings.yaml", b"WANDB_API_KEY=${WANDB_API_KEY}\n"),
        ("workflow.yml", b"GH_TOKEN: ${{ github.token }}\n"),
    ):
        with subtests.test(template=name):
            validate_member(name, template)


def _check_archive_links(tmp_path: Path) -> None:
    archive = tmp_path / "linked.tar.gz"
    with tarfile.open(archive, "w:gz") as sdist:
        member = tarfile.TarInfo("package/link")
        member.type = tarfile.SYMTYPE
        member.linkname = "../../outside"
        sdist.addfile(member)
    with pytest.raises(RuntimeError, match="links"):
        validate_archive_privacy(archive)


def test_archive_privacy_rejects_links_sensitive_metadata_and_collisions(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    with subtests.test(kind="sdist", case="link"):
        _check_archive_links(tmp_path)
    for kind in ("wheel", "sdist"):
        archive = tmp_path / kind
        with subtests.test(kind=kind, case="metadata"):
            # Construct a fake value so the fixture itself never contains a complete credential.
            value = b"ghp_" + b"a" * 36 if kind == "wheel" else b"wandb_" + b"v1_" + b"a" * 77
            name = "package-1.0.dist-info/METADATA"
            if kind == "wheel":
                with zipfile.ZipFile(archive, "w") as wheel:
                    wheel.writestr(name, value)
            else:
                with tarfile.open(archive, "w:gz") as sdist:
                    member = tarfile.TarInfo(name)
                    member.size = len(value)
                    sdist.addfile(member, io.BytesIO(value))
            with pytest.raises(RuntimeError, match="credential token") as failure:
                validate_archive_privacy(archive)
            assert value.decode() not in str(failure.value)

        with subtests.test(kind=kind, case="collision"):
            if kind == "wheel":
                with zipfile.ZipFile(archive, "w") as package:
                    package.writestr("root/name", b"")
                    package.writestr("root/name/", b"")
            else:
                with tarfile.open(archive, "w:gz") as package:
                    package.addfile(tarfile.TarInfo("root/name"), io.BytesIO())
                    directory = tarfile.TarInfo("root/name")
                    directory.type = tarfile.DIRTYPE
                    package.addfile(directory)
            with pytest.raises(RuntimeError, match="Duplicate"):
                validate_archive_privacy(archive)
