"""Cross-check replay implementations using small, independent references."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from trackmaniarl.algorithms.value_based.batches import (
    FeatureInputs,
    ValueBatchView,
    objective_metadata,
)
from trackmaniarl.algorithms.value_based.objectives import (
    DemonstrationCrossEntropyObjective,
    DemonstrationMarginObjective,
    ValueObjectiveContext,
)
from trackmaniarl.core.config.spec import TrainingSpec
from trackmaniarl.core.data import BatchRequest, PriorityUpdate, Transition
from trackmaniarl.core.replay import (
    DemoMixSampler,
    InMemoryReplayStore,
    PrioritizedSampler,
    SequenceSampler,
    UniformSampler,
)
from trackmaniarl.core.replay.readiness import replay_ready, validate_replay
from trackmaniarl.core.runtime.components import IdentityFeaturePipeline
from trackmaniarl.core.runtime.validation import _populate_validation_replay


class _Plugin:
    """Minimal protocol, deliberately without incremental indexing."""

    def __init__(self) -> None:
        self.rows: list[Transition] = []

    def append(self, transition: Transition) -> int:
        self.rows.append(transition)
        return len(self.rows) - 1

    def get(self, transition_ids: list[int]) -> list[Transition]:
        return [self.rows[i] for i in transition_ids]

    def available_ids(self) -> list[int]:
        return list(range(len(self.rows)))

    def contains(self, transition_id: int) -> bool:
        return 0 <= transition_id < len(self.rows)

    def __len__(self) -> int:
        return len(self.rows)


def _row(i: int, *, demo: bool = False, end: bool = False) -> Transition:
    return Transition(
        float(i),
        0,
        float(i + 1),
        float(i + 1),
        end,
        False,
        {"is_demo": demo, "sampling/projected_lap_time_s": 12.0},
        "run",
        i,
    )


def assert_plugin_readiness() -> None:
    store = _Plugin()
    training = TrainingSpec(batch_size=2, sequence_length=4, warmup_transitions=0, n_step=1)
    sampler = SequenceSampler(IdentityFeaturePipeline(), 4)
    run = SimpleNamespace(
        spec=SimpleNamespace(training=training), replay_store=store, sampler=sampler
    )
    for count in range(9):
        assert replay_ready(cast(Any, run), count) is (count >= 5)
        if count < 5:
            with pytest.raises(RuntimeError, match="Need"):
                sampler.sample(store, training.batch_request())
        store.append(_row(count))


def assert_protected_history() -> None:
    replay = InMemoryReplayStore(11)
    sampler = PrioritizedSampler(
        IdentityFeaturePipeline(), expert_demo_time_s=20, expert_fraction=1
    )
    request = BatchRequest(1, sequence_length=4, n_step=2)
    for i in range(4):
        replay.append(replace(_row(i, demo=True, end=i == 3), episode_id="D"))
        replay.append(replace(_row(i, end=i == 3), episode_id="A"))
    for i in range(110):
        replay.append(_row(i))
        assert sampler.can_sample(replay, request), i
        assert sampler.sample(replay, request).rewards.flatten().tolist() == [1, 2, 3, 4]
    restored = InMemoryReplayStore(11)
    restored.load_state_dict(replay.state_dict())
    assert sampler.can_sample(restored, request)
    for i in range(110, 130):
        restored.append(_row(i))
        assert sampler.can_sample(restored, request)


def assert_protection_preflight() -> None:
    replay = InMemoryReplayStore(8)
    for i in range(4):
        replay.append(_row(i, demo=True))
    training = TrainingSpec(batch_size=4, warmup_transitions=0, total_transitions=5)
    run = SimpleNamespace(
        spec=SimpleNamespace(training=training), replay_store=replay, sampler=None
    )
    with pytest.raises(ValueError, match="protect demonstration"):
        validate_replay(cast(Any, run), 0)
    validate_replay(cast(Any, run), 1)
    for i in range(4, 8):
        replay.append(_row(i))
    names = replay.state_dict()["episode_names"]
    with pytest.raises(RuntimeError, match="protect demonstration"):
        replay.append(replace(_row(0), episode_id="rejected"))
    assert replay.state_dict()["episode_names"] == names


def assert_stratified_probabilities() -> None:
    for store in (_Plugin(), InMemoryReplayStore(8)):
        sampler = PrioritizedSampler(
            IdentityFeaturePipeline(),
            alpha=1,
            expert_demo_time_s=20,
            expert_fraction=0.5,
            uniform_mix=0.25,
            seed=1,
        )
        for i in range(4):
            store.append(_row(i, demo=i < 2))
        req = BatchRequest(4)
        sampler.sample(store, req)
        sampler.update_priorities(PriorityUpdate([0, 1, 2, 3], [1.0, 9.0, 10.0, 90.0]))
        for _ in range(6):
            batch = sampler.sample(store, req)
            expected = [(0.1, 0.4, 0.1, 0.4)[i] for i in batch.transition_ids]
            assert batch.metadata["sampling_probabilities"] == pytest.approx(expected, abs=1e-6)
        sampler.update_priorities(PriorityUpdate([3], [1.0]))
        store.append(_row(4))
        sampler.sample(store, req)
        state = sampler.state_dict()
        inherited = (
            state["fallback_priorities"][4]
            if isinstance(store, _Plugin)
            else state["priorities"][4]
        )
        assert inherited == pytest.approx(90 + sampler.priority_epsilon)


def assert_atomic_priorities() -> None:
    replay = InMemoryReplayStore(2)
    for i in range(2):
        replay.append(_row(i))
    sampler = PrioritizedSampler(IdentityFeaturePipeline(), alpha=2)
    req = BatchRequest(2)
    sampler.sample(replay, req)
    before = sampler.state_dict()
    with pytest.raises(ValueError, match="overflow"):
        sampler.update_priorities(PriorityUpdate([0, 1], [7.0, 1e200]))
    for changed in ({"priorities": np.full(2, 1e-200)}, {"slot_ids": np.array([1, 0])}):
        with pytest.raises(ValueError, match=r"sampling weight|slot identifiers"):
            sampler.load_state_dict({**before, **changed})
    after = sampler.state_dict()
    np.testing.assert_array_equal(before["priorities"], after["priorities"])
    assert before["maximum_priority"] == after["maximum_priority"]
    sampler.update_priorities(PriorityUpdate([0, 1], [9.0, 1.0]))
    larger = InMemoryReplayStore(4)
    larger.load_state_dict(replay.state_dict())
    unsafe = PrioritizedSampler(IdentityFeaturePipeline(), alpha=2)
    unsafe.load_state_dict({**before, "maximum_priority": 8e153})
    with pytest.raises(ValueError, match="sampling weight"):
        unsafe.sample(larger, req)
    restored = PrioritizedSampler(IdentityFeaturePipeline(), alpha=2)
    restored.load_state_dict(sampler.state_dict())
    restored.sample(larger, req)
    np.testing.assert_array_equal(
        restored.state_dict()["priorities"][:2], sampler.state_dict()["priorities"]
    )


def assert_wrapped_priority_resize() -> None:
    store = InMemoryReplayStore(3)
    sampler = PrioritizedSampler(IdentityFeaturePipeline())
    request = BatchRequest(1, n_step=2)
    for i in range(5):
        store.append(replace(_row(0, end=i in (0, 4)), episode_id=str(i)))
        sampler.can_sample(store, request)
    # ID 3 is ineligible, so its slot can still contain the old priority for ID 0.
    # Both ID 0 and the live ID 4 map to slot zero after growing the ring.
    sampler.update_priorities(PriorityUpdate([4], [0.25]))
    larger = InMemoryReplayStore(4)
    larger.load_state_dict(store.state_dict())
    restored = PrioritizedSampler(IdentityFeaturePipeline())
    restored.load_state_dict(sampler.state_dict())
    assert tuple(restored.sample(larger, request).transition_ids) == (4,)
    assert restored.state_dict()["priorities"][0] == pytest.approx(0.25 + sampler.priority_epsilon)


def assert_demo_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    store = InMemoryReplayStore(17)
    for i in range(14):
        store.append(_row(i, demo=i >= 11))
    sampler = DemoMixSampler(IdentityFeaturePipeline(), seed=13)
    request = BatchRequest(4, n_step=2)
    assert sampler.can_sample(store, request)
    with monkeypatch.context() as patch:
        patch.setattr(
            store, "eligible_transition_ids", lambda _: pytest.fail("redundant full scan")
        )
        for i in range(14, 50):
            assert sampler.can_sample(store, request)
            sampler.sample(store, request)
            store.append(_row(i))
    restored = DemoMixSampler(IdentityFeaturePipeline())
    restored.load_state_dict(sampler.state_dict())
    for n in (2, 1, 3):
        case = replace(request, n_step=n)
        assert (
            sampler.sample(store, case).transition_ids
            == restored.sample(store, case).transition_ids
        )


def assert_position_gradients(flags: tuple[bool, ...], burn_in: int) -> None:
    store = InMemoryReplayStore(8)
    for i, flag in enumerate(flags):
        store.append(_row(i, demo=flag, end=i == len(flags) - 1))
    sampler = PrioritizedSampler(
        IdentityFeaturePipeline(), expert_demo_time_s=20, allow_padded_history=len(flags) < 3
    )
    batch = sampler.sample(store, BatchRequest(1, sequence_length=3))
    expected = tuple(flags[i] for i in batch.transition_ids)
    assert batch.metadata["demo_flags"] == batch.metadata["expert_demo_flags"] == expected
    assert batch.metadata["anchor_demo_flags"] == (expected[-1],)
    view = ValueBatchView.from_batch(batch)
    positions = view.training_positions(burn_in)
    metadata = objective_metadata(FeatureInputs(view, positions), batch.metadata)
    valid = view.masks[:, positions]
    desired = valid & torch.tensor([expected])[:, positions]
    for objective in (DemonstrationCrossEntropyObjective(), DemonstrationMarginObjective()):
        logits = torch.zeros((*valid.shape, 2), requires_grad=True)
        loss = objective.loss(
            ValueObjectiveContext(logits, view.actions[:, positions], valid, metadata)
        )
        assert loss is not None
        gradient = torch.autograd.grad(loss, logits)[0]
        torch.testing.assert_close(gradient.abs().sum(-1) > 0, desired)


def assert_validation_capacity(capacity: int) -> None:
    store = InMemoryReplayStore(capacity)
    request = BatchRequest(batch_size=4)
    pipeline = IdentityFeaturePipeline()
    policy = SimpleNamespace(act=lambda _observation, mode: 0)
    run = SimpleNamespace(
        learner=SimpleNamespace(policy=lambda: policy),
        replay_store=store,
        feature_pipeline=pipeline,
        sampler=UniformSampler(pipeline),
    )
    _populate_validation_replay(cast(Any, run), request)
    assert not any(store.demo_flags(store.available_ids()))
    assert len(run.sampler.sample(store, request).transition_ids) == 4


def assert_rejected_restore() -> None:
    store = InMemoryReplayStore(3)
    store.append(_row(0))
    revision = store.changes_since(None)[0]
    source = InMemoryReplayStore(3)
    source.append(_row(0))
    source.append(_row(1, end=True))
    original = source.state_dict()
    bad_tree = {**original["observations"], "arrays": [np.zeros((2, 3))]}
    change: dict[str, Any]
    for change in (
        {"rewards": np.array([77.0])},
        {"rewards": np.array([77.0, 88.0, 99.0])},
        {"observations": bad_tree},
        {"next_index": 1},
        {"previous_ids": np.array([-1, 1], dtype=np.int64)},
        {"next_ids": np.array([1, 0], dtype=np.int64)},
        {"episode_names": {}},
        {"info": {1: {"is_demo": np.ones(2)}}},
    ):
        with pytest.raises(ValueError, match=r"(?i)replay"):
            store.load_state_dict({**original, **change})
        assert store.changes_since(revision) == (revision, [])
        assert store.available_ids() == [0]
        assert store.get([0])[0].reward == 1.0
