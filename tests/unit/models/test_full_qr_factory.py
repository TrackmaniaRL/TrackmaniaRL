"""Verify the manifest and the bytes of each referenced asset."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from trackmaniarl.experiments.full_qr.runtime_profile import ASSET_SCHEMA, PROFILE, PROTOCOL
from trackmaniarl.trackmania.native_headless.full_qr.factory import verify_bound_assets


def assets(tmp_path: Path) -> tuple[SimpleNamespace, Path]:
    root = tmp_path / "runtime"
    root.mkdir()
    records = {}
    roles = {name: name + ".bin" for name in ("server", "driver", "shim", "map", "tape")}
    for name in roles.values():
        path = root / name
        path.write_bytes(b"synthetic fixture only: " + name.encode())
        records[name] = {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    manifest = {
        "schema": ASSET_SCHEMA,
        "profile": PROFILE,
        "runtime_root": str(root),
        "roles": roles,
        "assets": records,
    }
    path = root / "assets.json"
    path.write_text(json.dumps(manifest))
    return (
        SimpleNamespace(protocol_profile=PROTOCOL, runtime_root=root, asset_manifest=path),
        path,
    )


def test_manifest_pin_and_actual_asset_bytes_both_remain_required(tmp_path: Path) -> None:
    settings, path = assets(tmp_path)
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    verified = verify_bound_assets(settings, expected)
    with pytest.raises(TypeError):
        verified.paths["server"] = tmp_path
    with pytest.raises(ValueError, match="manifest changed"):
        verify_bound_assets(settings, "0" * 64)
    verified.paths["map"].write_bytes(b"changed actual bytes")
    with pytest.raises(ValueError, match="asset differs"):
        verify_bound_assets(settings, expected)
