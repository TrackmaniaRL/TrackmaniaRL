"""Exercise sampler admission through local training and durable actor ingest."""

from __future__ import annotations

import random
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from time import monotonic

import pytest

from tests.integration.runtime.core_runtime_support import runtime_spec
from tests.integration.runtime.distributed_runtime_support import _DISTRIBUTED_TOKEN
from trackmaniarl.core.config.spec import ComponentSpec, RunSpec, TrainingSpec
from trackmaniarl.core.data import Transition
from trackmaniarl.core.replay import (
    InMemoryReplayStore,
    SequenceSampler,
)
from trackmaniarl.core.replay.readiness import replay_ready, validate_replay
from trackmaniarl.core.runtime.resolution import resolve_run, validate_resolved_run
from trackmaniarl.core.training.trainer import Trainer
from trackmaniarl.distributed.coordinator.learning import ready_to_update
from trackmaniarl.distributed.coordinator.offline import _validate_offline_run
from trackmaniarl.distributed.coordinator.rpc import _policy_response
from trackmaniarl.distributed.coordinator.service import Coordinator
from trackmaniarl.distributed.coordinator.types import CoordinatorConfig
from trackmaniarl.distributed.protocol import PROTOCOL_VERSION, transition_to_wire


def test_eligibility_allows_overlapping_windows_and_terminal_horizons(tmp_path: Path) -> None:
    run = resolve_run(runtime_spec(tmp_path))
    try:
        store = InMemoryReplayStore(7)
        for index in range(7):
            store.append(
                Transition(index, 0, 1.0, index + 1, index == 6, False, episode_id="a", step=index)
            )
        training = TrainingSpec(batch_size=4, sequence_length=4, n_step=3, warmup_transitions=0)
        sampler = SequenceSampler(run.feature_pipeline, sequence_length=4)
        spec = run.spec.model_copy(update={"training": training})
        run = replace(run, spec=spec, sampler=sampler, replay_store=store)
        validate_replay(run, 7)
        assert replay_ready(run, 7)
        batch = sampler.sample(store, training.batch_request())
        assert batch.rewards.shape == (4, 4)
        assert set(batch.metadata["priority_transition_ids"]) == {3, 4, 5, 6}
    finally:
        run.logger.close()


def _local_spec(path: Path, **options: object) -> RunSpec:
    config = runtime_spec(path).model_dump(mode="json")
    config["seed"] = 71
    config["components"]["environment"] = {
        "class_path": "tests.integration.runtime.core_runtime_support:FakeEnvironmentFactory"
    }
    config["components"]["sampler"] = {
        "class_path": "trackmaniarl.core.replay:PrioritizedSampler",
        "kwargs": options,
    }
    config["training"] = {
        "batch_size": 2,
        "sequence_length": 4,
        "total_transitions": 8,
        "max_episode_steps": 6,
        "warmup_transitions": 0,
        "updates_per_transition": 1.0,
    }
    return RunSpec.model_validate(config)


def test_synthetic_experts_never_authorize_training(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    spec = _local_spec(tmp_path, expert_fraction=0.5, expert_demo_time_s=20)
    for stage in ("fresh", "after validation"):
        run = resolve_run(spec.model_copy(update={"run_id": stage.replace(" ", "-")}))
        with subtests.test(stage), closing(run.logger):
            if stage == "after validation":
                assert validate_resolved_run(run)["train/updates"] == 1
            assert run.learner.state_dict() == {"updates": 0}
            assert len(run.replay_store) == 0
            with pytest.raises(ValueError, match="eligible demonstrations"):
                Trainer(run).train()


def test_sampler_seed_injection_and_explicit_override(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    spec = runtime_spec(tmp_path).model_copy(update={"seed": 71})
    for name in ("PrioritizedSampler", "DemoMixSampler"):
        for override in (None, 29):
            with subtests.test(sampler=name, override=override):
                sampler = ComponentSpec(
                    class_path=f"trackmaniarl.core.replay:{name}",
                    kwargs={} if override is None else {"seed": override},
                )
                components = spec.components.model_copy(update={"sampler": sampler})
                run = resolve_run(spec.model_copy(update={"components": components}))
                with closing(run.logger):
                    seed = spec.seed if override is None else override
                    assert run.sampler.state_dict()["rng"] == random.Random(seed).getstate()


def test_credit_starvation_is_visible_and_padding_enables_updates(tmp_path: Path) -> None:
    spec = _local_spec(tmp_path)
    training = spec.training.model_copy(update={"max_episode_steps": 2})
    impossible = resolve_run(spec.model_copy(update={"training": training}))
    try:
        with pytest.raises(ValueError, match="max_episode_steps"):
            Trainer(impossible).train()
        assert len(impossible.replay_store) == 0
    finally:
        impossible.logger.close()
    run = resolve_run(_local_spec(tmp_path / "short"))
    try:
        with pytest.raises(RuntimeError, match="eligible=0, longest_episode=2, pending_credit=8"):
            Trainer(run).train()
        (saved,) = (run.run_dir / "checkpoints").glob("*.pt")
        state = run.checkpoint_codec.load(saved)
        assert not state["training_completed"]
        assert state["counters"]["updates"] == 0
        assert state["counters"]["transitions"] == state["counters"]["fractional_updates"] == 8
    finally:
        run.logger.close()
    padded = resolve_run(_local_spec(tmp_path / "padded", allow_padded_history=True))
    try:
        result = Trainer(padded).train()
        assert result.updates == 8
        assert padded.checkpoint_codec.load(result.checkpoints[-1])["training_completed"]
    finally:
        padded.logger.close()


def _fragment(coordinator: Coordinator, actor: str, offset: int) -> None:
    rows = [
        Transition(i, 0, 1.0, i + 1, False, False, episode_id=f"{actor}/{actor}/0", step=i)
        for i in range(offset, offset + 2)
    ]
    payload = coordinator.codec.encode(
        {
            "protocol_version": PROTOCOL_VERSION,
            "fingerprint": coordinator.fingerprint,
            "actor_id": actor,
            "session_id": actor,
            "sequence": offset // 2,
            "policy_version": 0,
            "transitions": [transition_to_wire(row) for row in rows],
            "episodes": [],
            "evaluations": [],
            "evaluation_snapshot": b"",
        }
    )
    row_id, inserted = coordinator.journal.append(actor, offset // 2, payload)
    assert inserted
    coordinator._rollouts.put((row_id, monotonic()))
    coordinator._last_heartbeats[actor] = monotonic()
    coordinator._drain_rollouts(64)


def test_strict_budget_tracks_complete_multi_actor_horizons(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    config = runtime_spec(tmp_path).model_dump(mode="json")
    config["training"] = {
        "batch_size": 4,
        "n_step": 3,
        "warmup_transitions": 0,
        "total_transitions": 100,
    }
    config["distributed"] = {
        "strict_update_budget": True,
        "rollout_chunk_transitions": 2,
        "max_update_credit": 2,
    }
    for name in ("UniformSampler", "PrioritizedSampler", "DemoMixSampler"):
        with subtests.test(sampler=name):
            config["run_id"] = name
            config["components"]["sampler"] = {"class_path": f"trackmaniarl.core.replay:{name}"}
            _check_horizon_admission(tmp_path, RunSpec.model_validate(config))


def _check_horizon_admission(tmp_path: Path, spec: RunSpec) -> None:
    run = resolve_run(spec)
    options = CoordinatorConfig(
        "127.0.0.1:0", _DISTRIBUTED_TOKEN, "test", demo_paths=(tmp_path / "demo",)
    )
    coordinator = Coordinator(run, options)
    try:
        rng = run.sampler.state_dict()["rng"]
        for actor, offset in [("A", 0), ("B", 0), ("C", 0), ("A", 2)]:
            _fragment(coordinator, actor, offset)
            assert _policy_response(coordinator, 0, -1)["collect_allowed"]
            assert not ready_to_update(coordinator)
            with pytest.raises(RuntimeError, match="cannot satisfy"):
                _validate_offline_run(coordinator)
        _fragment(coordinator, "B", 2)
        assert coordinator.counters.transitions == 10
        assert not _policy_response(coordinator, 0, -1)["collect_allowed"]
        assert ready_to_update(coordinator)
        _validate_offline_run(coordinator)
        assert run.sampler.state_dict()["rng"] == rng
        batch = run.sampler.sample(run.replay_store, run.spec.training.batch_request())
        assert len(batch.transition_ids) == 4
        assert set(batch.transition_ids) <= {0, 1, 2, 3}
    finally:
        coordinator._close_runtime()
        run.logger.close()
