from __future__ import annotations

from typing import Any

import numpy as np
import torch

from trackmaniarl.core.builtins import IdentityFeaturePipeline
from trackmaniarl.core.collector import EpisodeCollector
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.replay.store import InMemoryReplayStore


class ReusingEnvironment:
    def __init__(self) -> None:
        self.buffer: dict[str, torch.Tensor | np.ndarray] = {
            "numpy": np.zeros(1, dtype=np.float32),
            "torch": torch.zeros(1),
        }

    def reset(self, *, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        for leaf in self.buffer.values():
            leaf[...] = 0
        return self.buffer, {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        for leaf in self.buffer.values():
            leaf += 1
        return self.buffer, 1.0, False, False, {}


class ZeroPolicy:
    def act(self, observation: Any, mode: PolicyMode = PolicyMode.ONLINE) -> int:
        return 0


def test_episode_collector_snapshots_before_environment_mutates_buffer() -> None:
    store = InMemoryReplayStore(2)
    environment = ReusingEnvironment()
    EpisodeCollector(store, IdentityFeaturePipeline(), ZeroPolicy()).collect(
        environment, "episode", 2
    )
    environment.reset()
    transitions = store.get(store.available_ids())
    assert len(transitions) == 2
    for index, item in enumerate(transitions):
        for kind in ("numpy", "torch"):
            assert float(item.observation[kind][0]) == index, kind
            assert float(item.next_observation[kind][0]) == index + 1, kind
