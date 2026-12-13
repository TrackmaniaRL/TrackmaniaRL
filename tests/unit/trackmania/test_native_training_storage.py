"""Owned storage fault tests; no game or native engine is launched."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from trackmaniarl.trackmania.native_headless import training_storage as storage

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Linux native no-follow directory I/O")


def test_torch_zip_budget_failure_keeps_old_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "latest.pt"
    path.write_bytes(b"known prior checkpoint")
    with pytest.raises(storage.TrainingStorageError, match="byte limit"):
        storage.atomic_checkpoint(path, {"rows": list(range(100))}, max_bytes=1)
    assert path.read_bytes() == b"known prior checkpoint"
    assert all(stage.stat().st_size <= 1 for stage in tmp_path.glob(".latest.pt.stage-*"))


def test_atomic_target_cannot_follow_a_symlink(tmp_path: Path) -> None:
    foreign = tmp_path / "foreign.json"
    foreign.write_bytes(b"foreign evidence")
    path = tmp_path / "report.json"
    path.symlink_to(foreign)
    with pytest.raises(storage.TrainingStorageError, match="symlink"):
        storage.atomic_json(path, {"must": "not publish"})
    assert foreign.read_bytes() == b"foreign evidence"
    assert list(tmp_path.glob(".report.json.stage-*")) == []
