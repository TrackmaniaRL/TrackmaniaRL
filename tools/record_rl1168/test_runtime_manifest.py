"""An asset manifest cannot be replaced after native qualification."""

import hashlib
import json
from collections import namedtuple

import pytest

from tools.record_rl1168 import runtime


def test_training_requires_the_qualified_manifest_sha(tmp_path, monkeypatch, subtests):
    disk_usage = namedtuple("DiskUsage", "total used free")
    monkeypatch.setattr(runtime.shutil, "disk_usage", lambda _: disk_usage(10**12, 0, 10**12))
    source = tmp_path / "source"
    server = source / "server" / "server-bin"
    server.parent.mkdir(parents=True)
    server.write_bytes(b"native engine")
    manifest = tmp_path / "asset-manifest.json"
    original = {
        "runtime_root": str(source),
        "roles": {"server": "server/server-bin"},
        "assets": {
            "server/server-bin": {"sha256": hashlib.sha256(server.read_bytes()).hexdigest()}
        },
    }
    manifest.write_text(json.dumps(original), encoding="utf-8")
    config = {
        "runtime_root": str(source),
        "manifest": str(manifest),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
    qualification = tmp_path / "qualification"
    qualification.mkdir()
    qualified = runtime.isolate_runtime(config, qualification)
    assert (
        qualified["manifest_sha256"]
        == hashlib.sha256((qualification / "assets.json").read_bytes()).hexdigest()
    )
    unpinned = config.copy()
    del unpinned["manifest_sha256"]
    for case, settings, data in (
        ("missing hash", unpinned, original),
        ("modified manifest", config, {**original, "new_metadata": True}),
    ):
        with subtests.test(case=case):
            manifest.write_text(json.dumps(data), encoding="utf-8")
            training = tmp_path / case
            training.mkdir()
            with pytest.raises(ValueError, match="source asset manifest SHA mismatch"):
                runtime.isolate_runtime(settings, training)
            assert not (training / "runtime").exists()
            assert not (training / "assets.json").exists()
