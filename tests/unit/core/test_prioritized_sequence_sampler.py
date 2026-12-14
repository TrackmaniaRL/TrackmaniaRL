"""Deterministic contract tests for interchangeable replay samplers."""

from __future__ import annotations

import pytest
import torch

from tests.unit.core._replay_boundary_cases import assert_position_gradients
from tests.unit.core._replay_sampler_support import (
    _EpisodeSpec,
    _paced_store,
    _ReplayOrigin,
    _store,
)
from trackmaniarl.core.data import BatchRequest, PriorityUpdate, TrainingBatch
from trackmaniarl.core.replay import (
    InMemoryReplayStore,
    OnPolicySequenceSampler,
    PrioritizedSampler,
)
from trackmaniarl.core.runtime.components import IdentityFeaturePipeline


def _assert_final_n_step_targets(store: InMemoryReplayStore, batch: TrainingBatch) -> None:
    priority_ids = batch.metadata["priority_transition_ids"]
    for row, transition_id in enumerate(priority_ids):
        horizon = store.n_step_ids(transition_id, 2)
        expected_discount = 0.0 if horizon[-1] == 5 else 0.25
        histories = store.history_ids(transition_id, 3)
        expected_history = (
            [item.observation for item in store.get(histories)]
            + [item.next_observation for item in store.get(horizon)]
        )[-3:]
        assert float(batch.bootstrap_discounts[row, -1]) == pytest.approx(expected_discount)
        assert batch.next_observations[row].tolist() == pytest.approx(expected_history)


def _assert_expert_sequences(store: InMemoryReplayStore, batch: TrainingBatch) -> None:
    priority_ids = batch.metadata["priority_transition_ids"]
    for row, expert in enumerate(batch.metadata["anchor_expert_demo_flags"]):
        if expert:
            history = batch.transition_ids[row * 3 : (row + 1) * 3]
            assert all(store.demo_flags(list(history)))
            assert store.sampling_pace_s(priority_ids[row]) <= 37.5


def _expert_sampler(fraction: float) -> PrioritizedSampler:
    return PrioritizedSampler(
        IdentityFeaturePipeline(),
        expert_demo_time_s=37.5,
        expert_fraction=fraction,
        seed=7,
    )


def _annealed_expert_sampler() -> PrioritizedSampler:
    return PrioritizedSampler(
        IdentityFeaturePipeline(),
        expert_demo_time_s=37.5,
        expert_fraction=0.5,
        expert_fraction_final=0.0,
        expert_fraction_anneal_transitions=16,
        seed=7,
    )


def _scheduled_batch(
    sampler: PrioritizedSampler, store: InMemoryReplayStore, transition_count: int
) -> TrainingBatch:
    request = BatchRequest(batch_size=8, sequence_length=3, transition_count=transition_count)
    return sampler.sample(store, request)


def _mixed_demo_store() -> InMemoryReplayStore:
    specs = (
        _EpisodeSpec("episode-0", 6, 36.0, _ReplayOrigin.DEMONSTRATION),
        _EpisodeSpec("episode-1", 6, 37.4, _ReplayOrigin.DEMONSTRATION),
        _EpisodeSpec("episode-2", 6, 42.0, _ReplayOrigin.DEMONSTRATION),
        _EpisodeSpec("episode-3", 6, 39.0, _ReplayOrigin.ONLINE),
    )
    return _paced_store(specs)


def test_on_policy_sampler_allows_episode_boundary_inside_rollout() -> None:
    store = _store(episodes=2, steps=3)

    batch = OnPolicySequenceSampler(IdentityFeaturePipeline()).sample(
        store, BatchRequest(batch_size=1, sequence_length=4)
    )

    assert batch.transition_ids == [2, 3, 4, 5]
    assert torch.equal(batch.terminated, torch.tensor([[True, False, False, True]]))


def test_prioritized_sampler_returns_episode_local_sequences_and_target_priorities() -> None:
    store = _store(episodes=2, steps=5)
    sampler = PrioritizedSampler(IdentityFeaturePipeline(), alpha=0.4, seed=3)
    batch = sampler.sample(
        store,
        BatchRequest(batch_size=3, sequence_length=3, n_step=1),
    )

    assert batch.observations.shape == (3, 3)
    assert batch.importance_weights is not None
    assert len(batch.importance_weights) == 3
    priority_ids = batch.metadata["priority_transition_ids"]
    assert len(priority_ids) == 3
    assert all(
        list(batch.transition_ids[offset : offset + 3])[-1] == priority_ids[offset // 3]
        for offset in range(0, 9, 3)
    )
    sampler.update_priorities(PriorityUpdate(priority_ids, [2.0, 3.0, 4.0]))


def test_prioritized_sequence_builds_full_n_step_return_only_on_the_final_step() -> None:
    store = _store(episodes=1, steps=6)
    sampler = PrioritizedSampler(IdentityFeaturePipeline(), seed=2)

    batch = sampler.sample(
        store, BatchRequest(batch_size=2, sequence_length=3, n_step=2, gamma=0.5)
    )

    assert torch.equal(batch.rewards[:, :-1], torch.ones((2, 2)))
    priority_ids = batch.metadata["priority_transition_ids"]
    expected = [1.0 if transition_id == 5 else 1.5 for transition_id in priority_ids]
    assert batch.rewards[:, -1].tolist() == pytest.approx(expected)
    assert batch.metadata["gamma"] == 0.5
    assert batch.metadata["n_step"] == 2
    torch.testing.assert_close(
        batch.bootstrap_discounts[:, :-1],
        torch.full((2, 2), 0.5),
    )
    _assert_final_n_step_targets(store, batch)


def test_expert_quotas_draw_only_eligible_sequences_across_annealing(
    subtests: pytest.Subtests,
) -> None:
    for flags in ((False, False, True), (True, True, False), (True,)):
        for burn_in in (0, 1):
            with subtests.test(flags=flags, burn_in=burn_in):
                assert_position_gradients(flags, burn_in)
    store = _mixed_demo_store()
    annealed = _annealed_expert_sampler()
    for sampler, step, fraction in (
        (_expert_sampler(0.25), 0, 0.25),
        (annealed, 0, 0.5),
        (annealed, 8, 0.25),
        (annealed, 16, 0.0),
    ):
        with subtests.test(step=step, target=fraction):
            batch = _scheduled_batch(sampler, store, step)
            assert batch.metadata["replay/expert_demo_target_fraction"] == fraction
            if fraction:
                assert sum(batch.metadata["anchor_expert_demo_flags"]) == 8 * fraction
                assert batch.metadata["replay/expert_demo_sample_fraction"] == fraction
                assert batch.metadata["replay/demo_sample_fraction"] >= fraction
            assert batch.importance_weights is not None
            assert max(batch.importance_weights) == pytest.approx(1.0)
            _assert_expert_sequences(store, batch)
