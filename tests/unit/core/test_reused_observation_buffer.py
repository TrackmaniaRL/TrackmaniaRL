from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from trackmaniarl.core.collector import EpisodeCollector
from trackmaniarl.core.data import Transition
from trackmaniarl.core.replay.store import InMemoryReplayStore


class ReusingEnvironment:
    def __init__(self, *, tensor: bool) -> None:
        self.buffer = torch.zeros(1) if tensor else np.zeros(1, dtype=np.float32)

    def reset(self, *, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        self.buffer[...] = 0
        return self.buffer, {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        self.buffer[...] += 1
        return self.buffer, 1.0, False, False, {}


class IdentityPipeline:
    def transform_observation(self, value: Any) -> Any:
        return value


class ZeroPolicy:
    def act(self, observation: Any) -> int:
        return 0


def _assert_transition_values(transitions: list[Transition]) -> None:
    assert len(transitions) == 2
    for index, item in enumerate(transitions):
        assert float(item.observation[0]) == index
        assert float(item.next_observation[0]) == index + 1


@pytest.mark.parametrize("kind", ["numpy", "torch"])
def test_episode_collector_snapshots_before_environment_mutates_buffer(kind: str) -> None:
    store = InMemoryReplayStore(10)
    EpisodeCollector(store, IdentityPipeline(), ZeroPolicy()).collect(
        ReusingEnvironment(tensor=kind == "torch"), "episode", 2
    )
    _assert_transition_values(store.get(store.available_ids()))
