"""Policy extraction is lossless and cannot be mistaken for a full resume."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.checkpoints.schema import (
    validate_checkpoint_v2,
    validate_policy_checkpoint_v2,
)
from trackmaniarl.core.policy.export import export_policy_checkpoint


def test_export_preserves_source_weights_and_architecture_but_rejects_resume(
    tmp_path: Path,
) -> None:
    codec = TorchCheckpointCodec()
    source, target = tmp_path / "source.pt", tmp_path / "policy.pt"
    tensor = torch.tensor([[1.0, -2.0]], dtype=torch.float32)
    learner = {
        "schema_version": "2.0",
        "architecture_fingerprint": "original-architecture",
        "runtime": {"value_rescaling": True},
        "online": {"encoder": {"weight": tensor}, "temporal": {}, "head": {}, "strategy": {}},
        "optimizers": {"unused": torch.ones(3)},
    }
    codec.save({"schema_version": "2.0", "learner": learner, "replay_store": [1, 2]}, source)
    original = source.read_bytes()
    report = export_policy_checkpoint(source, target)
    exported = codec.load(target)
    validate_policy_checkpoint_v2(exported["learner"])
    assert exported["learner"]["architecture_fingerprint"] == "original-architecture"
    assert torch.equal(exported["learner"]["online"]["encoder"]["weight"], tensor)
    assert exported["learner"]["runtime"]["value_rescaling"] is True
    assert "optimizers" not in exported["learner"]
    assert "replay_store" not in exported
    assert report["resume_supported"] is False
    assert source.read_bytes() == original
    with pytest.raises(ValueError, match="keys differ"):
        validate_checkpoint_v2(exported["learner"])
    with pytest.raises(FileExistsError):
        export_policy_checkpoint(source, source)
    with pytest.raises(FileExistsError):
        export_policy_checkpoint(source, target)
