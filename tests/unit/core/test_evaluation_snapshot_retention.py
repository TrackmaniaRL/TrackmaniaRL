from __future__ import annotations

import json
from pathlib import Path

import pytest

from trackmaniarl.core.checkpoints.evaluation import (
    create_evaluation_snapshot,
    prune_evaluation_snapshots,
)
from trackmaniarl.core.checkpoints.milestones import CheckpointProgress, preserve_milestones
from trackmaniarl.core.checkpoints.schema import prune_checkpoint_family
from trackmaniarl.core.config.spec import TrainingSpec


def _snapshot(run_dir: Path, checkpoint: Path, keep: int | None) -> Path:
    snapshot = create_evaluation_snapshot(checkpoint, run_dir, keep)
    prune_evaluation_snapshots(snapshot, keep)
    return snapshot


def test_default_retention_bounds_new_snapshots_and_preserves_current(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    keep = TrainingSpec().evaluation_snapshot_retention
    snapshots = [_snapshot(tmp_path, checkpoint, keep) for _ in range(4)]
    assert not snapshots[0].exists()
    assert not snapshots[1].exists()
    assert snapshots[2].is_file()
    assert snapshots[3].is_file()
    assert snapshots[3].read_bytes() == b"checkpoint"


def test_corrupt_exemption_record_does_not_delete_snapshots(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"checkpoint")
    saved = _snapshot(tmp_path, checkpoint, 2)
    (saved.parent / "retention-exempt.json").write_text(json.dumps({"snapshots": "bad"}))
    with pytest.raises(ValueError, match="exemption"):
        create_evaluation_snapshot(checkpoint, tmp_path, 2)
    assert saved.is_file()


def test_milestone_copies_survive_rotation_and_recovery_file_rewrites(tmp_path: Path) -> None:
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    first = directory / "distributed-update-00000001.pt"
    first.write_bytes(b"first complete snapshot")
    milestones = preserve_milestones(first, (10, 20), CheckpointProgress(0, 12, 1))
    assert len(milestones) == 1
    metadata = json.loads(milestones[0].with_suffix(".json").read_text())
    assert metadata["requested_transitions"] == 10
    assert metadata["transitions"] == 12
    first.write_bytes(b"replacement recovery state")
    second = directory / "distributed-update-00000002.pt"
    second.write_bytes(b"next complete snapshot")
    prune_checkpoint_family(second, directory, 1)
    assert not first.exists()
    assert milestones[0].read_bytes() == b"first complete snapshot"
    assert preserve_milestones(second, (10,), CheckpointProgress(0, 22, 2)) == ()
