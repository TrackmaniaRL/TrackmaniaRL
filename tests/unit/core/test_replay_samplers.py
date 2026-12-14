"""Deterministic contract tests for interchangeable replay samplers."""

from __future__ import annotations

import pytest
import torch

from tests.unit.core._replay_sampler_support import (
    _behavior_store,
    _store,
)
from trackmaniarl.core.data import BatchRequest, PriorityUpdate, TrainingBatch
from trackmaniarl.core.replay import (
    InMemoryReplayStore,
    PrioritizedSampler,
    SequenceSampler,
)
from trackmaniarl.core.runtime.components import IdentityFeaturePipeline


def _assert_interleaved_sequence_batch(batch: TrainingBatch) -> None:
    windows = [batch.transition_ids[index : index + 3] for index in range(0, 12, 3)]
    assert {tuple(window) for window in windows} == {
        (0, 2, 4),
        (1, 3, 5),
        (2, 4, 6),
        (3, 5, 7),
    }
    assert batch.metadata["priority_transition_ids"] == tuple(window[-1] for window in windows)
    assert batch.masks is not None
    assert torch.equal(batch.masks, torch.ones((4, 3), dtype=torch.bool))
    for row, window in enumerate(windows):
        assert batch.rewards[row].tolist() == pytest.approx(
            [1.0, 1.0, 1.5 if window[-1] in {4, 5} else 1.0]
        )
        assert batch.bootstrap_discounts[row].tolist() == pytest.approx([0.5, 0.5, 0.0])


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


def test_interleaved_n_step_windows_and_next_draw_after_restore() -> None:
    source = _store(episodes=2, steps=4)
    transitions = source.get(source.available_ids())
    store = InMemoryReplayStore(capacity=8)
    for step in range(4):
        store.append(transitions[step])
        store.append(transitions[step + 4])

    sampler = SequenceSampler(IdentityFeaturePipeline(), sequence_length=3, seed=4)
    full = BatchRequest(batch_size=4, sequence_length=3, n_step=2, gamma=0.5)
    _assert_interleaved_sequence_batch(sampler.sample(store, full))

    # Restore a cold index and compare the next partial draw against the warm index.
    request = BatchRequest(batch_size=3, sequence_length=3, n_step=2, gamma=0.5)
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
