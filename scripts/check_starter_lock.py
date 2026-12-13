"""Verify which local wheel a freshly generated starter actually resolved."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from .check_distribution import CHECKSUMS_NAME, _read_checksums, _sha256
else:
    from check_distribution import CHECKSUMS_NAME, _read_checksums, _sha256


def verify_starter_lock(project: Path, wheel: Path) -> None:
    lock = tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))
    packages = [item for item in lock["package"] if item["name"] == "trackmaniarl"]
    if len(packages) != 1:
        raise RuntimeError("Expected exactly one TrackmaniaRL release candidate in uv.lock")
    package = packages[0]
    if wheel.name != f"trackmaniarl-{package['version']}-py3-none-any.whl":
        raise RuntimeError("Generated starter resolved a different TrackmaniaRL version")
    registry = package["source"].get("registry")
    wheels = package.get("wheels", [])
    if (
        not isinstance(registry, str)
        or "://" in registry
        or (project / registry).resolve() != wheel.parent.resolve()
        or len(wheels) != 1
        # uv can record the filename or the full path for an absolute --find-links.
        or wheels[0].get("path") not in (wheel.name, wheel.absolute().as_posix())
        or wheel.is_symlink()
    ):
        raise RuntimeError("Generated starter did not select the local release wheel")
    # uv omits hashes from local --find-links entries. Verify the selected
    # bytes against the signed-off build manifest even when the lock omits one.
    digest = _sha256(wheel)
    expected = _read_checksums(wheel.parent / CHECKSUMS_NAME).get(wheel.name)
    recorded = wheels[0].get("hash", f"sha256:{digest}")
    if expected != digest or recorded != f"sha256:{digest}":
        raise RuntimeError("Generated starter wheel SHA256 mismatch")


if __name__ == "__main__":
    project_dir, candidate = sys.argv[1:]
    verify_starter_lock(Path(project_dir), Path(candidate))
