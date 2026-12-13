"""Deterministic contract tests for interchangeable replay samplers."""

from __future__ import annotations

import pytest
import torch

from tests.unit.core._replay_sampler_support import (
    _behavior_store,
    _store,
)
from trackmaniarl.core.builtins import IdentityFeaturePipeline
from trackmaniarl.core.data import BatchRequest, PriorityUpdate, TrainingBatch
from trackmaniarl.core.replay import (
    InMemoryReplayStore,
    PrioritizedSampler,
    SequenceSampler,
)


def _assert_interleaved_sequence_batch(batch: TrainingBatch) -> None:
    windows = [batch.transition_ids[index : index + 3] for index in range(0, 12, 3)]
    assert {tuple(window) for window in windows} == {
        (0, 2, 4),
        (1, 3, 5),
        (2, 4, 6),
        (3, 5, 7),
    }
    assert batch.metadata["priority_transition_ids"] == tuple(window[-1] for window in windows)
    assert torch.equal(batch.masks, torch.ones((4, 3), dtype=torch.bool))
    for row, window in enumerate(windows):
        assert batch.rewards[row].tolist() == pytest.approx(
            [1.0, 1.0, 1.5 if window[-1] in {4, 5} else 1.0]
        )
        assert batch.bootstrap_discounts[row].tolist() == pytest.approx([0.5, 0.5, 0.0])


def test_prioritized_sampler_normalizes_weights_and_accepts_priority_feedback() -> None:
    store = _store()
    sampler = PrioritizedSampler(IdentityFeaturePipeline(), alpha=0.6, beta=0.5, seed=1)
    initial = sampler.sample(store, BatchRequest(batch_size=4))
    sampler.update_priorities(
        PriorityUpdate(transition_ids=initial.transition_ids, priorities=[100.0] * 4)
    )
    batch = sampler.sample(store, BatchRequest(batch_size=4))
    assert len(batch.transition_ids) == 4
    assert batch.importance_weights is not None
    assert max(batch.importance_weights) == 1.0
    assert min(batch.importance_weights) > 0.0


def test_prioritized_sampler_state_round_trips_current_schema() -> None:
    store = _store()
    source = PrioritizedSampler(IdentityFeaturePipeline(), seed=4)
    source.sample(store, BatchRequest(batch_size=4))
    state = source.state_dict()
    expected = source.sample(store, BatchRequest(batch_size=4)).transition_ids
    restored = PrioritizedSampler(IdentityFeaturePipeline(), seed=999)

    restored.load_state_dict(state)

    assert restored.sample(store, BatchRequest(batch_size=4)).transition_ids == expected
    sibling = PrioritizedSampler(IdentityFeaturePipeline())
    sibling.load_state_dict(state)
    sibling.sample(store, BatchRequest(batch_size=4))
    before = float(state["priorities"][0])
    restored.update_priorities(PriorityUpdate([0], [20.0]))
    assert state["priorities"][0] == sibling.state_dict()["priorities"][0] == before


def test_sequence_sampler_uses_linked_episode_windows_and_n_step_targets() -> None:
    source = _store(episodes=2, steps=4)
    transitions = source.get(source.available_ids())
    store = InMemoryReplayStore()
    for step in range(4):
        store.append(transitions[step])
        store.append(transitions[step + 4])

    batch = SequenceSampler(IdentityFeaturePipeline(), sequence_length=3, seed=1).sample(
        store, BatchRequest(batch_size=4, sequence_length=3, n_step=2, gamma=0.5)
    )
    _assert_interleaved_sequence_batch(batch)


def test_sequence_sampler_rng_resume_is_independent_of_derived_window_cache() -> None:
    store = _store(episodes=2, steps=8)
    sampler = SequenceSampler(IdentityFeaturePipeline(), sequence_length=3, seed=4)
    request = BatchRequest(batch_size=3, sequence_length=3)
    sampler.sample(store, request)
    state = sampler.state_dict()

    expected = sampler.sample(store, request).transition_ids
    restored = SequenceSampler(IdentityFeaturePipeline(), sequence_length=3, seed=999)
    restored.load_state_dict(state)

    assert restored.sample(store, request).transition_ids == expected


def test_sequence_sampler_preserves_ppo_behavior_statistics() -> None:
    store = _behavior_store()

    batch = SequenceSampler(IdentityFeaturePipeline(), sequence_length=3).sample(
        store, BatchRequest(batch_size=1, sequence_length=3)
    )

    assert torch.equal(
        batch.metadata["behavior_log_probabilities"], torch.tensor([[0.0, -1.0, -2.0]])
    )
    assert torch.equal(batch.metadata["behavior_values"], torch.tensor([[0.5, 1.5, 2.5]]))
    assert torch.equal(
        batch.metadata["behavior_latent_actions"],
        torch.tensor([[[0.0, 0.0], [1.0, -1.0], [2.0, -2.0]]]),
    )
