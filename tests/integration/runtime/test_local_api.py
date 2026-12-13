from __future__ import annotations

import os
import random
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from torch import nn

import trackmaniarl as tm
from tests.integration.runtime._api_boundary_cases import (
    assert_counter_validation,
    assert_immutable_spec,
    assert_plugin_policy_roundtrip,
    assert_score_endings,
)
from trackmaniarl.cli import entrypoint
from trackmaniarl.core.builtins import TorchCheckpointCodec
from trackmaniarl.core.checkpoints import prune_checkpoint_family
from trackmaniarl.core.contracts import ReplicablePolicy
from trackmaniarl.core.data import Transition
from trackmaniarl.core.fingerprint import run_fingerprint
from trackmaniarl.core.runtime import resolve_run
from trackmaniarl.recipes.cpu import CueEnvironment

if TYPE_CHECKING:
    from trackmaniarl.distributed.coordinator import Coordinator


class NarrowEncoder(nn.Module):
    output_dim = 7

    def __init__(self) -> None:
        super().__init__()
        self.project = nn.Linear(3, self.output_dim)

    def forward(self, cues: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.project(cues))


def test_cpu_learning_resume_and_export(tmp_path: Path) -> None:
    spec = tm.cpu_dqn()
    baseline = tm.evaluate(tm.initial_policy(spec), CueEnvironment())
    config = tmp_path / "run.yaml"
    config.write_text(spec.to_yaml(), encoding="utf-8")
    trained = tm.fit(config)
    assert trained.updates == 180
    assert trained.last_checkpoint
    assert trained.policy_path
    assert trained.evaluation == {"score": 24.0, "trials": 4.0}
    assert baseline["score"] < 24
    assert tm.checkpoint_paths(trained.last_checkpoint.parent) == {
        "local": trained.last_checkpoint,
        "distributed": None,
        "best-eval": None,
        "fastest-eval": None,
    }
    original = tm.load_policy(trained.policy_path)
    assert_counter_validation(tmp_path, trained.last_checkpoint)
    assert_score_endings(original)
    path = tm.export_policy(config, trained.last_checkpoint, tmp_path / "driver.pt")
    exported = tm.load_policy(path)
    original_bytes = path.read_bytes()
    with pytest.raises(FileExistsError):
        TorchCheckpointCodec().save({"rival": True}, path, overwrite=False)
    assert path.read_bytes() == original_bytes
    assert not list(path.parent.glob(".driver.pt.*.tmp"))
    for action, cue in enumerate(np.eye(3)):
        assert original.predict(cue) == exported.predict(cue) == action
    with pytest.raises(ValueError, match="inference policy"):
        tm.load_policy(trained.last_checkpoint)
    with pytest.raises(ValueError, match="original training"):
        tm.export_policy(tm.cpu_dqn(bonus=3), trained.last_checkpoint, tmp_path / "other.pt")
    attempts = trained.run_dir / "manifest-attempts.jsonl"
    before_rewind = attempts.read_bytes()
    with pytest.raises(ValueError, match="Cannot rewind"):
        tm.fit(spec, directory=tmp_path, resume=trained.checkpoints[0])
    assert attempts.read_bytes() == before_rewind
    branch = spec.model_copy(update={"run_id": "continued"})
    resumed = tm.fit(branch, directory=tmp_path, resume=trained.checkpoints[0])
    assert resumed.run_dir != trained.run_dir
    assert resumed.training_run_id == trained.training_run_id
    assert resumed.evaluation == trained.evaluation
    assert resumed.policy_path
    codec = TorchCheckpointCodec()
    before = codec.load(path)
    assert "replay_store" not in before
    assert before["policy_version"] == 180
    after = codec.load(resumed.policy_path)
    torch.testing.assert_close(before["policy"], after["policy"], rtol=0, atol=0)


def test_encoder_override_and_inference_contract(tmp_path: Path) -> None:
    script_encoder = type("ScriptEncoder", (NarrowEncoder,), {"__module__": "__main__"})
    with pytest.raises(ValueError, match="importable top-level encoder"):
        tm.cpu_dqn(encoder=script_encoder)
    assert_plugin_policy_roundtrip(tmp_path)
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


def test_fit_rejects_unsupported_options_before_creating_a_run(tmp_path: Path) -> None:
    spec = tm.cpu_dqn()
    training = spec.training.model_copy(update={"offline_pretrain_updates": 1})
    with pytest.raises(ValueError, match="offline-pretrain"):
        tm.fit(spec.model_copy(update={"training": training}), directory=tmp_path)
    stop = tmp_path / "stop"
    stop.touch()
    with pytest.raises(ValueError, match="Stop file already exists"):
        tm.fit(spec, directory=tmp_path, stop_file=stop)
    assert not (tmp_path / spec.artifacts_dir).exists()
    assert_immutable_spec(tmp_path)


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


def test_export_uses_exact_evaluated_weights_and_version_zero(tmp_path: Path) -> None:
    pytest.importorskip("grpc")
    from tests.integration.runtime.distributed_runtime_support import _DISTRIBUTED_TOKEN
    from trackmaniarl.distributed.coordinator import Coordinator
    from trackmaniarl.distributed.coordinator_checkpoint import (
        EvaluatedPolicyCheckpoint,
        EvaluationCheckpointKind,
    )
    from trackmaniarl.distributed.coordinator_types import CoordinatorConfig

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
    codec = TorchCheckpointCodec()
    evaluated = codec.load(
        tm.export_policy(spec, leader, tmp_path / "leader.pt", directory=tmp_path)
    )
    online = codec.load(tm.export_policy(spec, latest, tmp_path / "latest.pt", directory=tmp_path))
    assert evaluated["policy_version"] == 0
    assert online["policy_version"] == 1
    torch.testing.assert_close(evaluated["policy"], candidate, rtol=0, atol=0)
    assert any(not torch.equal(online["policy"][k], candidate[k]) for k in candidate)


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
    from trackmaniarl.core.attempts import checkpoint_attempt, reserve_attempt

    external = tmp_path / "source.pt"
    external.touch()
    spec = tm.cpu_dqn()
    assert checkpoint_attempt(spec, tmp_path, external) == spec
    assert reserve_attempt(spec, tmp_path).run_id != spec.run_id
    with pytest.raises(FileExistsError, match="external checkpoint"):
        checkpoint_attempt(spec, tmp_path, external)


@pytest.mark.parametrize("family", ["best-eval", "fastest-eval"])
def test_tied_promotions_cannot_be_ranked_by_policy_number(tmp_path: Path, family: str) -> None:
    from trackmaniarl.core.checkpoints import latest_full_checkpoint

    directory = tmp_path / "checkpoints"
    directory.mkdir()
    full = directory / "distributed-update-00000012.pt"
    full.touch()
    for version in (8, 4):
        path = directory / f"{family}-policy-{version:08d}-at-update-00000012.pt"
        path.touch()
        os.utime(path, (1_500_000_000, 1_500_000_000))
    with pytest.raises(ValueError, match="Ambiguous checkpoint order"):
        tm.checkpoint_paths(directory)
    assert latest_full_checkpoint(directory, distributed=True) == full.resolve()
