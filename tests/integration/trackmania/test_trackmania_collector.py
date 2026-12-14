"""The TrackMania collector must work against a minimal Gymnasium-like adapter."""

from __future__ import annotations

from typing import Any

import pytest

from trackmaniarl.core.collection.collector import (
    FixedStepRolloutCollector,
    RolloutCollectionConfig,
)
from trackmaniarl.core.replay import InMemoryReplayStore
from trackmaniarl.core.runtime.components import IdentityFeaturePipeline, ZeroPolicy


class FakeTrackmania:
    def __init__(self) -> None:
        self.step_index = 0

    def reset(self, *, seed: int | None = None) -> tuple[dict[str, float], dict[str, Any]]:
        del seed
        self.step_index = 0
        return {"speed": 0.0}, {}

    def step(self, action: Any) -> tuple[dict[str, float], float, bool, bool, dict[str, Any]]:
        del action
        self.step_index += 1
        return (
            {"speed": float(self.step_index)},
            1.0,
            self.step_index == 2,
            False,
            {"observation_ref": f"frame-{self.step_index}"},
        )


def _collector(
    store: InMemoryReplayStore, environment: FakeTrackmania, **settings: Any
) -> FixedStepRolloutCollector:
    return FixedStepRolloutCollector(
        store,
        IdentityFeaturePipeline(),
        RolloutCollectionConfig(ZeroPolicy(), environment, max_episode_steps=10, **settings),
    )


def test_rollout_boundaries_continue_or_truncate_the_episode(subtests: pytest.Subtests) -> None:
    with subtests.test(boundary="continue by default"):
        store = InMemoryReplayStore()
        collector = _collector(store, FakeTrackmania())
        first = collector.collect(1, "rollout-0")
        second = collector.collect(2, "rollout-1")
        transitions = store.get(store.available_ids())
        assert first.transitions == 1
        assert second.transitions == 2
        episode_ids = ["episode-00000000", "episode-00000000", "episode-00000001"]
        assert [item.episode_id for item in transitions] == episode_ids
        assert [item.step for item in transitions] == [0, 1, 0]

    with subtests.test(boundary="truncate and release controls"):
        environment = FakeTrackmania()
        released = []
        environment.release_controls = lambda: released.append(True)
        store = InMemoryReplayStore()
        collector = _collector(store, environment, reset_at_rollout_end=True)
        collector.collect(1, "first")
        collector.collect(1, "second")
        transitions = store.get(store.available_ids())
        assert all(item.truncated and not item.terminated for item in transitions)
        assert all(item.info["termination_reason"] == "rollout_boundary" for item in transitions)
        assert [item.episode_id for item in transitions] == ["episode-00000000", "episode-00000001"]
        assert [item.step for item in transitions] == [0, 0]
        assert released == [True, True]
