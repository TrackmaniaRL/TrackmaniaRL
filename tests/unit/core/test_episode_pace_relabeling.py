"""Episode-level pace relabeling contracts for online replay."""

from __future__ import annotations

import pytest

from tests.unit.core._replay_sampler_support import (
    _append_paced_episode,
    _EpisodeSpec,
    _paced_store,
)
from trackmaniarl.core.data import BatchRequest, PriorityUpdate
from trackmaniarl.core.replay import InMemoryReplayStore, PrioritizedSampler
from trackmaniarl.core.runtime.components import IdentityFeaturePipeline


def _elite_sampler(seed: int, boost: float = 100.0) -> PrioritizedSampler:
    return PrioritizedSampler(
        IdentityFeaturePipeline(),
        alpha=1.0,
        elite_time_s=37.0,
        elite_priority_boost=boost,
        seed=seed,
    )


def test_store_and_prioritized_sampler_checkpoint_rebuilds_elite_index() -> None:
    store = _paced_store(
        [_EpisodeSpec("elite", 2, 50.0), _EpisodeSpec("regular", 2, 50.0)], capacity=4
    )
    assert store.label_episode_sampling_pace("elite", 36.5) == 2
    sampler = _elite_sampler(4)
    request = BatchRequest(batch_size=4)
    sampler.sample(store, request)
    sampler.update_priorities(PriorityUpdate([0, 1, 2, 3], [2.0, 3.0, 5.0, 7.0]))
    restored_store = InMemoryReplayStore(capacity=4)
    restored_store.load_state_dict(store.state_dict())
    restored_sampler = _elite_sampler(99)
    restored_sampler.load_state_dict(sampler.state_dict())
    expected = sampler.sample(store, request)
    actual = restored_sampler.sample(restored_store, request)

    assert actual.transition_ids == expected.transition_ids
    assert actual.importance_weights == pytest.approx(expected.importance_weights)
    assert actual.metadata["replay/elite_active_fraction"] == 0.5
    assert actual.metadata["replay/elite_sample_fraction"] > 0.0

    # The rebuilt index must stop boosting the old episode after ring wrap.
    for replay, index in ((store, sampler), (restored_store, restored_sampler)):
        _append_paced_episode(replay, _EpisodeSpec("replacement", 2, 50.0))
        batch = index.sample(replay, request)
        assert batch.metadata["replay/elite_active_fraction"] == 0.0
        assert replay.label_episode_sampling_pace("elite", 35.0) == 0
