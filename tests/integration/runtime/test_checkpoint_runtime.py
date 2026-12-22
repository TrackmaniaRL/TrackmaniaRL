"""Checkpoint, resume, and artifact tests for the isolated runtime."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.integration.runtime.core_runtime_support import ppo_spec, runtime_spec
from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.data import Transition
from trackmaniarl.core.runtime.resolution import ResolvedRun, resolve_run
from trackmaniarl.core.training.support import TrainingCounters
from trackmaniarl.core.training.trainer import Trainer


def _initialized_run(run: ResolvedRun) -> ResolvedRun:
    learner = run.spec.components.learner.model_copy(
        update={"kwargs": {"model_initialization_checkpoint": "historic.pt"}}
    )
    components = run.spec.components.model_copy(update={"learner": learner})
    return replace(run, spec=run.spec.model_copy(update={"components": components}))


def _add_warm_start(path: Path) -> None:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["warm_start"] = {"source": "historic.pt", "matched": ["encoder"]}
    manifest["torch_execution"] = {"resolved": True, "backend": "cpu"}
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def _partial_transition() -> Transition:
    return Transition(
        observation=torch.zeros(33),
        action=torch.zeros(2),
        reward=1.0,
        next_observation=torch.ones(33),
        terminated=False,
        truncated=False,
        episode_id="episode-00000000",
        step=0,
    )


def _checkpoint_partial_replay(spec: RunSpec) -> Mapping[str, Any]:
    source = resolve_run(spec)
    source.learner.setup({"seed": spec.seed, "model_factory": source.model_factory})
    source.replay_store.append(_partial_transition())
    counters = TrainingCounters(transitions=1, updates=0, episodes=0, fractional_updates=0.0)
    try:
        checkpoint = Trainer(source)._write_checkpoint(counters)
        return source.checkpoint_codec.load(checkpoint)
    finally:
        source.logger.close()


def _restore_partial_replay(spec: RunSpec, state: Mapping[str, Any]) -> None:
    restored = resolve_run(spec)
    restored.learner.setup({"seed": spec.seed, "model_factory": restored.model_factory})
    try:
        Trainer(restored)._restore_checkpoint(state)
    finally:
        restored.logger.close()


def test_manifest_allows_resume_without_the_original_warm_start(tmp_path: Path) -> None:
    from trackmaniarl.observability import artifacts

    run = resolve_run(runtime_spec(tmp_path))
    try:
        first = artifacts.write_run_manifest(_initialized_run(run))
        _add_warm_start(first)
        second = artifacts.write_run_manifest(run)
    finally:
        run.logger.close()
    assert first == second


def test_resume_checks_schema_training_identity_and_hyperparameters(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    spec = ppo_spec(tmp_path)
    checkpoint = _checkpoint_partial_replay(spec)
    training = spec.training.model_copy(update={"gamma": 0.5})
    with (
        subtests.test("changed discount"),
        pytest.raises(ValueError, match=r"run fingerprint mismatch.*section:training"),
    ):
        _restore_partial_replay(spec.model_copy(update={"training": training}), checkpoint)
    with (
        subtests.test("outdated schema"),
        pytest.raises(ValueError, match="Unsupported training checkpoint schema"),
    ):
        _restore_partial_replay(spec, {**checkpoint, "schema_version": "1.0"})
    with subtests.test("mislabeled seed"), pytest.raises(ValueError, match="training_seed"):
        _restore_partial_replay(spec, {**checkpoint, "training_seed": spec.training_seed + 1})


def test_checkpoint_decompression_has_a_configured_limit(tmp_path: Path) -> None:
    path = tmp_path / "limited.pt"
    TorchCheckpointCodec().save({"tensor": torch.zeros(256)}, path)
    with pytest.raises(ValueError, match="decompressed checkpoint exceeds"):
        TorchCheckpointCodec(max_decompressed_bytes=64).load(path)


def test_checkpoint_rejects_damaged_or_unchecked_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    import zstandard

    # Exercise multiple input and output chunks, including a split checksum.
    monkeypatch.setattr("trackmaniarl.core.checkpoints.codecs._CHECKPOINT_COPY_CHUNK_BYTES", 4096)
    codec = TorchCheckpointCodec()
    path = tmp_path / "checkpoint.pt"
    tensor = torch.randint(
        0, 256, (285000,), generator=torch.Generator().manual_seed(7), dtype=torch.uint8
    )
    codec.save({"online": tensor}, path)
    raw = path.read_bytes()
    assert zstandard.get_frame_parameters(raw).has_checksum
    assert torch.equal(codec.load(path)["online"], tensor)
    damaged = bytearray(raw)
    damaged[len(raw) // 2] ^= 64
    for invalid in (damaged, raw[:-1], raw[:-4], raw + b"x", raw + b"extra", raw + raw):
        path.write_bytes(invalid)
        with pytest.raises(ValueError, match="zstd"):
            codec.load(path)
        assert not list(tmp_path.glob(".*.tmp"))
    legacy = io.BytesIO()
    torch.save({"online": tensor}, legacy)
    path.write_bytes(zstandard.ZstdCompressor(write_checksum=False).compress(legacy.getvalue()))
    with pytest.raises(ValueError, match="checksum"):
        codec.load(path)
