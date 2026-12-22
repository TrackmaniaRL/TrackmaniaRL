"""Replay admission, numerical stability and ownership across ring wraps."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
import torch

from tests.unit.core import _replay_boundary_cases as cases
from trackmaniarl.core.data import BatchRequest, PriorityUpdate, Transition
from trackmaniarl.core.replay import (
    DemoMixSampler,
    InMemoryReplayStore,
    PrioritizedSampler,
    SequenceSampler,
    UniformSampler,
)
from trackmaniarl.core.runtime.components import IdentityFeaturePipeline
from trackmaniarl.trackmania.vision.driving import DrivingVisionFeaturePipeline


def _step(index: int, episode: str = "run", *, demo: bool = False) -> Transition:
    return Transition(
        torch.tensor([index]),
        np.array([index]),
        float(index + 1),
        torch.tensor([index + 1]),
        False,
        False,
        {"is_demo": demo, "sampling/projected_lap_time_s": 12.0},
        episode,
        index,
    )


def test_demo_minimum_and_maximum_gate_sampling_without_advancing_rng(
    subtests: pytest.Subtests,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with subtests.test("demo cache across wraps and cold restore"):
        cases.assert_demo_cache(monkeypatch)
    with subtests.test("protected capacity budget"):
        cases.assert_protection_preflight()
    for capacity in (4, 7, 8):
        with subtests.test(validation_capacity=capacity):
            cases.assert_validation_capacity(capacity)
    sampler = DemoMixSampler(
        IdentityFeaturePipeline(), min_demo_fraction=0.25, max_demo_fraction=0.5
    )
    store = InMemoryReplayStore(32)
    request = BatchRequest(4)
    rng = sampler.state_dict()["rng"]
    for index in range(4):
        store.append(_step(index))
    assert not sampler.can_sample(store, request)
    with pytest.raises(ValueError, match="eligible demonstrations"):
        sampler.validate_expert_pool(store, request)
    store = InMemoryReplayStore(32)
    for index in range(4):
        store.append(_step(index, demo=True))
    store.append(_step(0, "online"))
    assert not sampler.can_sample(store, request)
    store.append(_step(1, "online"))
    assert sampler.can_sample(store, request)
    assert sampler.state_dict()["rng"] == rng
    assert sampler.sample(store, request).metadata["demo_fraction"] == 0.5

    # Binary float multiplication rounds these decimal boundaries in opposite directions.
    for quota in (14, 29):
        with subtests.test(demo_percent=quota):
            exact = DemoMixSampler(
                IdentityFeaturePipeline(),
                min_demo_fraction=quota / 100,
                max_demo_fraction=quota / 100,
            )
            pool = InMemoryReplayStore(100)
            for index in range(100):
                pool.append(_step(index, demo=index < quota))
            exact.validate_expert_pool(pool, BatchRequest(100))
            assert exact.can_sample(pool, BatchRequest(100))
            sample = exact.sample(pool, BatchRequest(100))
            assert sum(pool.demo_flags(list(sample.transition_ids))) == quota
            with pytest.raises(ValueError, match="No integer demo count"):
                exact.validate_expert_pool(pool, BatchRequest(3))
            assert not exact.can_sample(pool, BatchRequest(3))
            with pytest.raises(RuntimeError, match="No integer demo count"):
                exact.sample(pool, BatchRequest(3))


def test_per_mass_and_next_draw_survive_large_priority_decay(subtests: pytest.Subtests) -> None:
    with subtests.test("atomic feedback and resize"):
        cases.assert_atomic_priorities()
    with subtests.test("resize after eviction into an ineligible slot"):
        cases.assert_wrapped_priority_resize()
    store = InMemoryReplayStore(2)
    for index in range(4):
        store.append(_step(index))
    request = BatchRequest(1)
    for alpha, previous in ((0.6, [100.0, 1.0]), (1.0, [100.0, 100.0])):
        with subtests.test(alpha=alpha, previous=previous):
            sampler = PrioritizedSampler(IdentityFeaturePipeline(), seed=5742, alpha=alpha)
            sampler.sample(store, request)
            sampler.update_priorities(PriorityUpdate([2, 3], previous))
            sampler.update_priorities(PriorityUpdate([2, 3], [0.0, 0.0]))
            restored = PrioritizedSampler(IdentityFeaturePipeline(), alpha=alpha)
            restored.load_state_dict(sampler.state_dict())
            expected = sampler.sample(store, request)
            actual = restored.sample(store, request)
            assert actual.transition_ids == expected.transition_ids
            assert (
                expected.metadata["sampling_probabilities"]
                == actual.metadata["sampling_probabilities"]
                == (0.5,)
            )
            assert sampler._tree is not None
            assert sampler._tree.total == sampler._tree.leaves.sum() > 0

    with subtests.test(alpha=1.0, phase="partially filled ring"):
        partial = InMemoryReplayStore(32)
        partial.append(_step(0))
        sampler = PrioritizedSampler(IdentityFeaturePipeline(), alpha=1.0)
        sampler.sample(partial, request)
        with pytest.raises(ValueError, match="positive finite sampling weight"):
            sampler.update_priorities(PriorityUpdate([0], [1e307]))
        checkpoint = sampler.state_dict()
        assert checkpoint["maximum_priority"] == 1
        restored = PrioritizedSampler(IdentityFeaturePipeline(), alpha=1.0)
        restored.load_state_dict(checkpoint)
        checkpoint["priorities"][0] = 2
        with pytest.raises(ValueError, match="checkpoint priorities"):
            restored.load_state_dict(checkpoint)


def test_stale_feedback_cannot_raise_new_row_priority(subtests: pytest.Subtests) -> None:
    request = BatchRequest(1)
    for capacity in (1, 2):
        store = InMemoryReplayStore(capacity)
        sampler = PrioritizedSampler(IdentityFeaturePipeline())
        for index in range(capacity):
            store.append(_step(index))
        sampler.sample(store, request)
        store.append(_step(capacity))
        for phase in ("before synchronization", "after synchronization"):
            with subtests.test(capacity=capacity, phase=phase):
                sampler.update_priorities(PriorityUpdate([0], [10000.0]))
                batch = sampler.sample(store, request)
                assert batch.transition_ids[0] in store.available_ids()
                assert sampler.state_dict()["maximum_priority"] == 1
        store.append(_step(capacity + 1))
        sampler.sample(store, request)
        assert sampler.state_dict()["priorities"].tolist() == [1.0] * capacity


def test_quota_rounding_to_zero_restores_all_per_support() -> None:
    store = InMemoryReplayStore(10)
    request = BatchRequest(4)
    sampler = PrioritizedSampler(
        IdentityFeaturePipeline(), seed=7, expert_demo_time_s=20, expert_fraction=0.1
    )
    for index in range(4):
        store.append(_step(index, demo=index < 2))
    batch = sampler.sample(store, request)
    assert batch.metadata["sampling_probabilities"] == (0.25,) * 4
    assert sum(batch.metadata["demo_flags"]) > 0
    sampler = PrioritizedSampler(
        IdentityFeaturePipeline(), expert_demo_time_s=10, expert_fraction=0.5
    )
    assert not sampler.can_sample(store, request)
    with pytest.raises(RuntimeError, match="expert_fraction"):
        sampler.sample(store, request)


def test_per_reports_actual_probabilities_and_normalized_weights(subtests: pytest.Subtests) -> None:
    with subtests.test("uniform mixture within strata for both replay backends"):
        cases.assert_stratified_probabilities()
    store = InMemoryReplayStore(2)
    for index in range(2):
        store.append(_step(index))
    sampler = PrioritizedSampler(
        IdentityFeaturePipeline(), seed=17, alpha=1, beta=1, uniform_mix=0.2
    )
    request = BatchRequest(2)
    sampler.sample(store, request)
    sampler.update_priorities(PriorityUpdate([0, 1], [1.0, 9.0]))
    for _ in range(12):
        batch = sampler.sample(store, request)
        expected = [(0.18, 0.82)[item] for item in batch.transition_ids]
        assert batch.metadata["sampling_probabilities"] == pytest.approx(expected)
        assert batch.importance_weights is not None
        weights = [min(expected) / p for p in expected]
        assert batch.importance_weights.tolist() == pytest.approx(weights)
        if len(set(batch.transition_ids)) == 2:
            break
    else:
        pytest.fail("Seeded PER never drew both priorities together")


def test_rejected_shape_and_public_history_leave_ring_intact() -> None:
    store = InMemoryReplayStore(2)
    for index in range(2):
        store.append(_step(index))
    revision = store.changes_since(None)[0]
    for malformed in (
        replace(_step(2), info={"is_demo": np.array([True, False])}),
        replace(_step(2), step=cast(Any, 1.5)),
        replace(_step(2), reward=float("nan")),
        replace(_step(2), truncated=cast(Any, 1)),
    ):
        with pytest.raises(ValueError, match="Replay"):
            store.append(malformed)
        assert store.changes_since(revision) == (revision, [])
        assert store.contains(0)
        assert store.available_ids() == [0, 1]
    for item in store.next_history_observations(1, 1, 2):
        item.fill_(999)
    with pytest.raises(TypeError, match="leaf shape"):
        store.append(replace(_step(2), action=np.array([1, 2])))
    for truncated in (False, True):
        with pytest.raises(ValueError, match="next observation"):
            store.append(replace(_step(2), next_observation=None, truncated=truncated))
    assert store.available_ids() == [0, 1]
    assert [row.observation.item() for row in store.get([0, 1])] == [0, 1]
    assert [row.next_observation.item() for row in store.get([0, 1])] == [1, 2]
    for index in range(2, 102):
        store.append(_step(index))
    assert sum(map(len, store._episode_steps.values())) == 2
    assert store.history_ids(101, 2) == [100, 101]


def test_history_does_not_cross_a_terminal_out_of_order(subtests: pytest.Subtests) -> None:
    for anonymous in (True, False):
        with subtests.test(anonymous=anonymous):
            broken = InMemoryReplayStore(4)
            for i in (0, 7):
                broken.append(replace(_step(i), episode_id=None if anonymous else "A"))
            assert not broken.is_n_step_eligible(0, 2)
            with pytest.raises(RuntimeError, match="complete n-step"):
                broken.materialize_n_step([0], BatchRequest(1, n_step=2))
            features = IdentityFeaturePipeline()
            for sampler in (SequenceSampler(features, 2), PrioritizedSampler(features)):
                assert not sampler.can_sample(broken, BatchRequest(1, 2))
    with subtests.test("closed step"):
        closed = InMemoryReplayStore(4)
        terminal = replace(_step(0), terminated=True)
        closed.append(terminal)
        with pytest.raises(ValueError, match="duplicate replay episode step"):
            closed.append(terminal)
    with subtests.test("partial plugin replay"):
        cases.assert_plugin_readiness()
    with subtests.test("interleaved protected sequence on wrap"):
        cases.assert_protected_history()
    store = InMemoryReplayStore(8)
    for index in [1, 2]:
        store.append(replace(_step(index), terminated=True))
    request = BatchRequest(1, sequence_length=2)
    pipeline = IdentityFeaturePipeline()
    for sampler in (SequenceSampler(pipeline, 2), PrioritizedSampler(pipeline)):
        assert not sampler.can_sample(store, request)
        with pytest.raises(RuntimeError, match="Need"):
            sampler.sample(store, request)
    store.append(_step(0))
    assert store.history_ids(1, 2) == [1, 1]
    assert store.history_ids(0, 2) == [2, 0]


def test_multiactor_returns_use_actual_termination_and_truncation_discounts() -> None:
    store = InMemoryReplayStore(11)
    for index in range(4):
        store.append(replace(_step(index, "term"), terminated=index == 3))
        store.append(replace(_step(index, "trunc"), truncated=index == 3))
    sampler = UniformSampler(IdentityFeaturePipeline(), 37)
    batch = sampler.sample(store, BatchRequest(8, n_step=3, gamma=0.5))
    for row, item in enumerate(batch.transition_ids):
        step = item // 2
        length = min(3, 4 - step)
        assert batch.rewards[row] == sum(0.5**k * (step + k + 1) for k in range(length))
        assert batch.next_observations[row].item() == step + length
        terminal = item % 2 == 0 and step + length == 4
        assert bool(batch.terminated[row]) == terminal
        assert bool(batch.truncated[row]) == (item % 2 == 1 and step + length == 4)
        assert batch.bootstrap_discounts[row] == (0.0 if terminal else 0.5**length)


def test_camera_sequence_uses_one_owned_gather_with_independent_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryReplayStore(8)
    pipeline = DrivingVisionFeaturePipeline()
    observation = pipeline.transform_observation(pipeline.synthetic_observation())
    successor = {**observation, "images": torch.ones_like(observation["images"])}
    store.append(Transition(observation, 0, 1.0, successor, False, True, episode_id="a", step=0))
    sampler = PrioritizedSampler(pipeline, allow_padded_history=True)
    request = BatchRequest(1, sequence_length=4, n_step=2)
    assert sampler.can_sample(store, request)
    calls = []
    get = store.get

    def gather(ids: list[int]) -> list[Transition]:
        calls.append(ids)
        return get(ids)

    monkeypatch.setattr(store, "get", gather)
    batch = sampler.sample(store, request)
    assert calls == [[0, 0, 0, 0]]
    assert batch.masks is not None
    assert batch.masks.tolist() == [[False, False, False, True]]
    assert batch.metadata["next_observation_masks"].tolist() == [[False, False, True, True]]
    assert batch.next_observations["images"][0, -1].min() == 1
    batch.observations["images"][0, 0].fill_(9)
    assert not batch.observations["images"][0, 1:].any()
    assert not get([0])[0].observation["images"].any()
