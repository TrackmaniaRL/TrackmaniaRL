from __future__ import annotations

import os
import pickle
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from trackmaniarl.core.checkpoints import codecs
from trackmaniarl.core.checkpoints.codecs import JsonCheckpointCodec, TorchCheckpointCodec


def _mark_execution(path: str) -> None:
    Path(path).touch()


class _ExecutablePayload:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> Any:
        return _mark_execution, (str(self.marker),)


def test_torch_checkpoint_rejects_executable_pickle_and_cleans_up(tmp_path: Path) -> None:
    codec = TorchCheckpointCodec()
    target = tmp_path / "untrusted.checkpoint"
    marker = tmp_path / "executed"
    codec.save({"payload": _ExecutablePayload(marker)}, target)
    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        codec.load(target)
    assert not marker.exists()
    assert list(tmp_path.iterdir()) == [target]


def test_torch_checkpoint_rejects_unsupported_versions_before_deserializing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    def unexpected_load(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Unsafe version reached deserialization")

    monkeypatch.setattr(torch, "load", unexpected_load)
    for version in ("2.12.1+cpu", "2.14.1+cu128"):
        with subtests.test(version=version):
            monkeypatch.setattr(torch, "__version__", version)
            with pytest.raises(
                RuntimeError, match="Cannot load a checkpoint with this PyTorch version"
            ):
                codecs._load_torch_checkpoint(tmp_path / "checkpoint")


def test_checkpoint_atomicity_under_interruption_and_overlapping_retries(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for codec in (JsonCheckpointCodec(), TorchCheckpointCodec()):
        name = type(codec).__name__
        with subtests.test(codec=name), pytest.MonkeyPatch.context() as monkeypatch:
            case = tmp_path / name
            case.mkdir()
            _check_atomicity(case, monkeypatch, codec)


def _check_atomicity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    codec: JsonCheckpointCodec | TorchCheckpointCodec,
) -> None:
    target = tmp_path / "state.checkpoint"
    codec.save({"updates": 7}, target)
    replace = os.replace

    def interrupt(source: Path, destination: Path) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        codec.save({"updates": 8}, target)
    assert codec.load(target) == {"updates": 7}
    assert list(tmp_path.iterdir()) == [target]

    # Both retries must see a clean staging area and the original saved checkpoint.
    barrier = threading.Barrier(2, timeout=10)

    def overlap(source: Path, destination: Path) -> None:
        barrier.wait()
        replace(source, destination)

    monkeypatch.setattr(os, "replace", overlap)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(codec.save, {"updates": value}, target) for value in (8, 9)]
        completed = 0
        for future in futures:
            try:
                future.result(timeout=20)
                completed += 1
            except PermissionError:
                # Windows can reject replacing the target during the other writer's fsync.
                # This must remain an explicit failure, never a corrupt successful save.
                assert sys.platform == "win32"
    assert completed >= 1
    assert codec.load(target) in ({"updates": 8}, {"updates": 9})
    assert list(tmp_path.iterdir()) == [target]
    if isinstance(codec, TorchCheckpointCodec):
        output = tmp_path / "policy.pt"
        if os.name == "nt":
            # Exclusive rename works even on Windows filesystems without hard links.
            monkeypatch.setattr(os, "link", lambda *_: pytest.fail("unexpected hard link"))
        codec.save({"version": 1}, output, overwrite=False)
        with pytest.raises(FileExistsError):
            codec.save({"version": 2}, output, overwrite=False)
        assert codec.load(output) == {"version": 1}
        assert set(tmp_path.iterdir()) == {target, output}


def test_checkpoint_preserves_different_dtype_views_of_one_storage(tmp_path: Path) -> None:
    array = np.arange(6, dtype=np.float32)
    path = tmp_path / "views.pt"
    codec = TorchCheckpointCodec()
    codec.save(
        {"floats": array, "bytes": array.view(np.uint8), "tensor": torch.from_numpy(array)}, path
    )
    loaded = codec.load(path)
    np.testing.assert_array_equal(loaded["floats"], array)
    np.testing.assert_array_equal(loaded["bytes"], array.view(np.uint8))
    assert torch.equal(loaded["tensor"], torch.from_numpy(array))
