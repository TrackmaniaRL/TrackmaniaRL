from __future__ import annotations

import os
import random
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch
from torch import nn

import trackmaniarl as tm
from trackmaniarl.cli import entrypoint
from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.checkpoints.schema import prune_checkpoint_family
from trackmaniarl.core.config.fingerprint import run_fingerprint
from trackmaniarl.core.contracts import ReplicablePolicy
from trackmaniarl.core.data import Transition
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.recipes.cpu import CueEnvironment

if TYPE_CHECKING:
    from trackmaniarl.distributed.coordinator.service import Coordinator


class NarrowEncoder(nn.Module):
    output_dim = 7

    def __init__(self) -> None:
        super().__init__()
        self.project = nn.Linear(3, self.output_dim)

    def forward(self, cues: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.project(cues))


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tm.FitResult:
    config = tmp_path_factory.mktemp("cpu-training") / "run.yaml"
    config.write_text(tm.cpu_dqn().to_yaml(), encoding="utf-8")
    return tm.fit(config)


def test_cpu_learning_improves_the_baseline(trained: tm.FitResult) -> None:
    baseline = tm.evaluate(tm.initial_policy(tm.cpu_dqn()), CueEnvironment())
    assert baseline["score"] < 24
    assert (trained.updates, trained.evaluation) == (180, {"score": 24.0, "trials": 4.0})


def test_checkpoint_discovery_returns_the_last_local_save(trained: tm.FitResult) -> None:
    assert trained.last_checkpoint
    assert tm.checkpoint_paths(trained.last_checkpoint.parent) == {
        "local": trained.last_checkpoint,
        "distributed": None,
        "best-eval": None,
        "fastest-eval": None,
    }


def test_export_preserves_learned_actions_without_replay(
    tmp_path: Path, trained: tm.FitResult
) -> None:
    assert trained.policy_path
    assert trained.last_checkpoint
    original = tm.load_policy(trained.policy_path)
    path = tm.export_policy(tm.cpu_dqn(), trained.last_checkpoint, tmp_path / "driver.pt")
    exported = tm.load_policy(path)
    for action, cue in enumerate(np.eye(3)):
        assert original.predict(cue) == exported.predict(cue) == action
    bundle = TorchCheckpointCodec().load(path)
    assert "replay_store" not in bundle
    assert bundle["policy_version"] == trained.updates


def test_exclusive_save_keeps_an_existing_artifact(tmp_path: Path) -> None:
    path = tmp_path / "driver.pt"
    path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        TorchCheckpointCodec().save({"rival": True}, path, overwrite=False)
    assert path.read_bytes() == b"original"
    assert not list(path.parent.glob(".driver.pt.*.tmp"))


def test_checkpoint_cannot_be_loaded_as_a_policy(trained: tm.FitResult) -> None:
    assert trained.last_checkpoint
    with pytest.raises(ValueError, match="inference policy"):
        tm.load_policy(trained.last_checkpoint)


def test_export_requires_matching_training_configuration_and_schema(
    tmp_path: Path, trained: tm.FitResult, subtests: pytest.Subtests
) -> None:
    assert trained.last_checkpoint
    with subtests.test(mismatch="configuration"):
        with pytest.raises(ValueError, match="original training"):
            tm.export_policy(tm.cpu_dqn(bonus=3), trained.last_checkpoint, tmp_path / "other.pt")
        assert not (tmp_path / "other.pt").exists()
    with subtests.test(mismatch="schema"):
        codec = TorchCheckpointCodec()
        state = codec.load(trained.last_checkpoint)
        checkpoint = tmp_path / "unsupported.pt"
        codec.save({**state, "schema_version": "unsupported"}, checkpoint)
        with pytest.raises(ValueError, match="unsupported training checkpoint schema"):
            tm.export_policy(tm.cpu_dqn(), checkpoint, tmp_path / "driver.pt")
        assert not (tmp_path / "driver.pt").exists()


def test_resuming_older_progress_requires_a_new_branch(
    tmp_path: Path, trained: tm.FitResult, subtests: pytest.Subtests
) -> None:
    with subtests.test(destination="original run"):
        _assert_rewind_rejected(tmp_path / "original", trained)
    with subtests.test(destination="new branch"):
        _assert_branch_reproduces_final_weights(tmp_path / "branch", trained)


def _assert_rewind_rejected(tmp_path: Path, trained: tm.FitResult) -> None:
    from shutil import copytree

    spec = tm.cpu_dqn()
    run_dir = copytree(trained.run_dir, tmp_path / spec.artifacts_dir / spec.run_id)
    attempts = run_dir / "manifest-attempts.jsonl"
    before = attempts.read_bytes()
    with pytest.raises(ValueError, match="Cannot rewind"):
        tm.fit(
            spec, directory=tmp_path, resume=run_dir / "checkpoints" / trained.checkpoints[0].name
        )
    assert attempts.read_bytes() == before


def _assert_branch_reproduces_final_weights(tmp_path: Path, trained: tm.FitResult) -> None:
    branch = tm.cpu_dqn().model_copy(update={"run_id": "continued"})
    resumed = tm.fit(branch, directory=tmp_path, resume=trained.checkpoints[0])
    assert resumed.run_dir != trained.run_dir
    assert resumed.training_run_id == trained.training_run_id
    assert resumed.evaluation == trained.evaluation
    assert resumed.policy_path
    assert trained.policy_path
    codec = TorchCheckpointCodec()
    before = codec.load(trained.policy_path)
    after = codec.load(resumed.policy_path)
    torch.testing.assert_close(before["policy"], after["policy"], rtol=0, atol=0)


def test_encoder_override_requires_a_portable_inference_contract(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    with subtests.test(encoder="script-local"):
        script_encoder = type("ScriptEncoder", (NarrowEncoder,), {"__module__": "__main__"})
        with pytest.raises(ValueError, match="importable top-level encoder"):
            tm.cpu_dqn(encoder=script_encoder)
    with subtests.test(encoder="importable"):
        _assert_encoder_inference_contract(tmp_path)


def _assert_encoder_inference_contract(tmp_path: Path) -> None:
    spec = tm.cpu_dqn(encoder=NarrowEncoder, bonus=3)
    result = tm.fit(spec, directory=tmp_path)
    assert result.policy_path
    assert result.evaluation == {"score": 36.0, "trials": 4.0}
    codec = TorchCheckpointCodec()
    state = dict(codec.load(result.policy_path))
    state["config"]["learner"]["kwargs"]["policy_action_ids"] = [0]
    codec.save(state, tmp_path / "changed.pt")
    with pytest.raises(ValueError, match="differ"):
        tm.load_policy(tmp_path / "changed.pt")


def test_fresh_fit_and_cli_attempts_keep_distinct_artifacts(tmp_path: Path) -> None:
    spec = tm.cpu_dqn()
    training = spec.training.model_copy(update={"total_transitions": 24})
    spec = spec.model_copy(update={"training": training})
    config = tmp_path / "run.yaml"
    config.write_text(spec.to_yaml(), encoding="utf-8")
    first = tm.fit(config)
    assert first.last_checkpoint
    before = first.last_checkpoint.read_bytes()
    second = tm.fit(spec, directory=tmp_path)
    assert second.last_checkpoint
    assert first.training_run_id != second.training_run_id
    assert second.run_dir == first.run_dir.with_name(f"{spec.run_id}-1")
    bundle = tm.export_policy(config, second.last_checkpoint, tmp_path / "second.pt")
    codec = TorchCheckpointCodec()
    assert codec.load(bundle)["training_run_id"] == second.training_run_id
    entrypoint(
        ["train", str(config), "--model-initialization-checkpoint", str(first.last_checkpoint)]
    )
    third = first.run_dir.with_name(f"{spec.run_id}-2")
    saved = tm.checkpoint_paths(third / "checkpoints")["local"]
    assert saved
    resumed = tm.fit(config, resume=saved)
    assert resumed.run_dir == third
    assert resumed.training_run_id == codec.load(saved)["training_run_id"]
    bundle = tm.export_policy(config, saved, tmp_path / "third.pt")
    assert codec.load(bundle)["training_run_id"] == resumed.training_run_id
    external = tmp_path / "external.pt"
    external.write_bytes(second.last_checkpoint.read_bytes())
    with pytest.raises(FileExistsError, match="external checkpoint"):
        tm.fit(config, resume=external)
    assert tm.export_policy(config, external, tmp_path / "external-policy.pt").exists()
    assert first.last_checkpoint.read_bytes() == before


def test_fit_rejects_invalid_requests_before_reserving_a_run(
    tmp_path: Path, trained: tm.FitResult, subtests: pytest.Subtests
) -> None:
    spec = tm.cpu_dqn()
    training = spec.training.model_copy(update={"offline_pretrain_updates": 1})
    seeded = tm.cpu_dqn()
    seeded.components.learner.kwargs["seed"] = True
    for name, request, error in (
        ("offline", spec.model_copy(update={"training": training}), "offline-pretrain"),
        ("name", spec.model_copy(update={"run_id": "invalid/name"}), "run_id"),
        ("seed", seeded, "learner seed"),
    ):
        with subtests.test(invalid=name):
            directory = tmp_path / name
            directory.mkdir()
            with pytest.raises(ValueError, match=error):
                tm.fit(request, directory=directory)
            assert not (directory / spec.artifacts_dir).exists()
    with subtests.test(invalid="existing stop file"):
        stop = tmp_path / "stop"
        stop.touch()
        with pytest.raises(ValueError, match="Stop file already exists"):
            tm.fit(spec, directory=tmp_path, stop_file=stop)
        assert not (tmp_path / spec.artifacts_dir).exists()
    with subtests.test(invalid="missing checkpoint", retry="same run ID"):
        directory = tmp_path / "retry"
        with pytest.raises(FileNotFoundError, match=r"missing\.pt"):
            tm.fit(spec, directory=directory, resume=tmp_path / "missing.pt")
        assert not (directory / spec.artifacts_dir).exists()
        assert trained.last_checkpoint
        resumed = tm.fit(spec, directory=directory, resume=trained.last_checkpoint)
        assert resumed.run_dir == directory / spec.artifacts_dir / spec.run_id
        assert resumed.training_run_id == trained.training_run_id


def test_cpu_inference_setup_preserves_process_state(monkeypatch: pytest.MonkeyPatch) -> None:
    python_rng, numpy_rng, torch_rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

    def forbid_accelerator_seed(seed: int) -> None:
        pytest.fail(f"CPU inference tried to change accelerator RNG to {seed}")

    monkeypatch.setattr(torch.cuda, "manual_seed_all", forbid_accelerator_seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        tm.initial_policy(tm.cpu_dqn())
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.is_deterministic_algorithms_warn_only_enabled()
        assert random.getstate() == python_rng
        np.testing.assert_equal(np.random.get_state(), numpy_rng)
        assert torch.equal(torch.get_rng_state(), torch_rng)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def test_later_promotion_wins_even_for_an_older_policy(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    families = ("best-eval", "fastest-eval")
    for family in families:
        first = directory / f"{family}-policy-00000008-at-update-00000012.pt"
        earlier_version = directory / f"{family}-policy-00000004-at-update-00000012.pt"
        first.touch()
        earlier_version.touch()
        os.utime(first, (1_500_000_000, 1_500_000_000))
    leaders = tm.checkpoint_paths(directory)
    for family in families:
        with subtests.test(family=family):
            better = leaders[family]
            assert better is not None
            assert better.name == f"{family}-policy-00000004-at-update-00000012.pt"
            removed = prune_checkpoint_family(better, directory, 1)
            assert removed.removed == (
                directory / f"{family}-policy-00000008-at-update-00000012.pt",
            )
            assert tm.checkpoint_paths(directory) == leaders


@pytest.fixture(scope="module")
def distributed_saves(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Mapping[str, Any]]:
    tmp_path = tmp_path_factory.mktemp("distributed-export")
    pytest.importorskip("grpc")
    from tests.integration.runtime.distributed_runtime_support import _DISTRIBUTED_TOKEN
    from trackmaniarl.distributed.coordinator.checkpoint import (
        EvaluatedPolicyCheckpoint,
        EvaluationCheckpointKind,
    )
    from trackmaniarl.distributed.coordinator.service import Coordinator
    from trackmaniarl.distributed.coordinator.types import CoordinatorConfig

    spec = tm.cpu_dqn().model_copy(update={"runtime": "async"})
    run = resolve_run(spec, base_dir=tmp_path)
    settings = CoordinatorConfig("127.0.0.1:0", _DISTRIBUTED_TOKEN, run_fingerprint(spec, tmp_path))
    coordinator = Coordinator(run, settings)
    with closing(run.logger):
        try:
            coordinator._prepare_training()
            policy = run.learner.policy()
            assert isinstance(policy, ReplicablePolicy)
            candidate = policy.export_state()
            _advance_learner(coordinator)
            leader = coordinator._checkpoint(
                EvaluatedPolicyCheckpoint(candidate, 0, EvaluationCheckpointKind.RELIABLE)
            )
            latest = coordinator._checkpoint()
        finally:
            coordinator._close_runtime()
    return leader, latest, candidate


def test_export_uses_exact_evaluated_weights_and_version_zero(
    tmp_path: Path, distributed_saves: tuple[Path, Path, Mapping[str, Any]]
) -> None:
    leader, latest, candidate = distributed_saves
    spec = tm.cpu_dqn().model_copy(update={"runtime": "async"})
    codec = TorchCheckpointCodec()
    evaluated = codec.load(
        tm.export_policy(spec, leader, tmp_path / "leader.pt", directory=tmp_path)
    )
    online = codec.load(tm.export_policy(spec, latest, tmp_path / "latest.pt", directory=tmp_path))
    assert evaluated["policy_version"] == 0
    assert online["policy_version"] == 1
    torch.testing.assert_close(evaluated["policy"], candidate, rtol=0, atol=0)
    assert any(not torch.equal(online["policy"][k], candidate[k]) for k in candidate)


def test_invalid_distributed_metadata_cannot_be_exported(
    tmp_path: Path,
    distributed_saves: tuple[Path, Path, Mapping[str, Any]],
    subtests: pytest.Subtests,
) -> None:
    leader, _, _ = distributed_saves
    spec = tm.cpu_dqn().model_copy(update={"runtime": "async"})
    codec = TorchCheckpointCodec()
    state = codec.load(leader)
    for index, (invalid, error) in enumerate(
        (
            ({"distributed": {"updates": True}}, "update count"),
            ({"distributed": {"updates": -1}}, "update count"),
            ({"evaluated_policy_version": 2}, "policy version"),
            ({"evaluated_policy_version": False}, "policy version"),
            ({"training_seed": 0}, "training_seed"),
        )
    ):
        with subtests.test(**invalid):
            checkpoint = tmp_path / f"bad-{index}.pt"
            output = tmp_path / f"invalid-{index}.pt"
            codec.save({**state, **invalid}, checkpoint)
            with pytest.raises(ValueError, match=error):
                tm.export_policy(spec, checkpoint, output, directory=tmp_path)
            assert not output.exists()


def _advance_learner(coordinator: Coordinator) -> None:
    run = coordinator.run
    for i in range(12):
        cue = torch.eye(3)[i % 3]
        run.replay_store.append(Transition(cue, i % 3, 2.0, cue, i == 11, False, {}, "episode", i))
    batch = run.sampler.sample(run.replay_store, run.spec.training.batch_request())
    run.learner.update(batch)
    coordinator.counters.transitions = 12
    coordinator.counters.updates = 1


def test_external_resume_reserves_the_destination_before_construction(tmp_path: Path) -> None:
    from trackmaniarl.core.runtime.attempts import checkpoint_attempt, reserve_attempt

    external = tmp_path / "source.pt"
    external.touch()
    spec = tm.cpu_dqn()
    assert checkpoint_attempt(spec, tmp_path, external) == spec
    assert reserve_attempt(spec, tmp_path).run_id != spec.run_id
    with pytest.raises(FileExistsError, match="external checkpoint"):
        checkpoint_attempt(spec, tmp_path, external)


def test_tied_promotions_cannot_be_ranked_by_policy_number(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for family in ("best-eval", "fastest-eval"):
        with subtests.test(family=family):
            _assert_tied_promotions(tmp_path / family / "checkpoints", family)


def _assert_tied_promotions(directory: Path, family: str) -> None:
    from trackmaniarl.core.checkpoints.schema import latest_full_checkpoint

    directory.mkdir(parents=True)
    full = directory / "distributed-update-00000012.pt"
    full.touch()
    for version in (8, 4):
        path = directory / f"{family}-policy-{version:08d}-at-update-00000012.pt"
        path.touch()
        os.utime(path, (1_500_000_000, 1_500_000_000))
    with pytest.raises(ValueError, match="Ambiguous checkpoint order"):
        tm.checkpoint_paths(directory)
    assert latest_full_checkpoint(directory, distributed=True) == full.resolve()
