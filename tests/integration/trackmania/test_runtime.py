"""Save and recover compressed checkpoints without leaving partial writes."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import trackmaniarl.core.checkpoints.codecs as core_builtins
from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec


def test_torch_checkpoints_are_zstd_streamed_and_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    codec = TorchCheckpointCodec()
    state = {"tensor": torch.zeros(1024, dtype=torch.float32), "counter": 3}
    codec.save(state, path)
    restored = codec.load(path)
    assert path.read_bytes()[:4] == b"\x28\xb5\x2f\xfd"
    assert path.stat().st_size < state["tensor"].numel() * state["tensor"].element_size()
    assert torch.equal(restored["tensor"], state["tensor"])
    assert restored["counter"] == 3


def test_torch_checkpoint_removes_temporary_after_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "checkpoint.pt"

    def fail_write(state: object, destination: Path) -> None:
        del state
        destination.write_bytes(b"incomplete")
        raise OSError("injected write failure")

    monkeypatch.setattr(core_builtins, "_write_zstd_checkpoint", fail_write)

    with pytest.raises(OSError, match="injected write failure"):
        TorchCheckpointCodec().save({}, path)

    assert not path.exists()
    assert list(tmp_path.iterdir()) == []
