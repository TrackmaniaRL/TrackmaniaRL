"""A discarded lookahead must not consume RNG or retain aliases into replay."""

from types import SimpleNamespace

import pytest
import torch

from trackmaniarl.core.data import BatchRequest, Transition
from trackmaniarl.core.replay import InMemoryReplayStore, UniformSampler
from trackmaniarl.core.runtime.components import IdentityFeaturePipeline
from trackmaniarl.distributed.coordinator.support import _BatchPrefetcher
from trackmaniarl.experiments.full_qr.training_performance import PrefetchedUniformSampler


def _store() -> InMemoryReplayStore:
    store = InMemoryReplayStore(capacity=16)
    for step in range(16):
        store.append(
            Transition(
                observation=torch.tensor([float(step)]),
                action=step % 3,
                reward=float(step),
                next_observation=torch.tensor([float(step + 1)]),
                terminated=step == 15,
                truncated=False,
                episode_id="real-boundaries",
                step=step,
            )
        )
    return store


def test_lookahead_checkpoint_and_restore_preserve_uniform_draws() -> None:
    store = _store()
    baseline = UniformSampler(IdentityFeaturePipeline(), seed=17)
    sampler = PrefetchedUniformSampler(IdentityFeaturePipeline(), seed=17)
    restored = PrefetchedUniformSampler(IdentityFeaturePipeline(), seed=99)
    request = BatchRequest(8, n_step=3, gamma=0.995)
    try:
        for _ in range(4):
            actual, expected = sampler.sample(store, request), baseline.sample(store, request)
            assert actual.transition_ids == expected.transition_ids
            torch.testing.assert_close(actual.rewards, expected.rewards, rtol=0, atol=0)
            torch.testing.assert_close(actual.bootstrap_discounts, expected.bootstrap_discounts)
        state = sampler.state_dict()
        assert state == baseline.state_dict()
        restored.load_state_dict(state)
        for _ in range(3):
            assert (
                restored.sample(store, request).transition_ids
                == baseline.sample(store, request).transition_ids
            )
    finally:
        sampler.close_prefetch()
        restored.close_prefetch()


def test_prefetched_rows_survive_ring_overwrite_and_coordinator_closes_worker() -> None:
    store = _store()
    sampler = PrefetchedUniformSampler(IdentityFeaturePipeline(), seed=2)
    source = _BatchPrefetcher(SimpleNamespace(sampler=sampler))
    try:
        first = sampler.sample(store, BatchRequest(4))
        assert sampler._pending is not None
        ready = sampler._pending.result().batch
        expected = ready.observations.clone()
        for step in range(16):
            store.append(
                Transition(
                    observation=torch.tensor([-100.0]),
                    action=0,
                    reward=0.0,
                    next_observation=torch.tensor([-100.0]),
                    terminated=step == 15,
                    truncated=False,
                    episode_id="overwritten",
                    step=step,
                )
            )
        second = sampler.sample(store, BatchRequest(4))
        torch.testing.assert_close(second.observations, expected, rtol=0, atol=0)
        assert first.observations.min() >= 0
    finally:
        source.close()
    with pytest.raises(RuntimeError, match="closed"):
        sampler.sample(store, BatchRequest(4))
