from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from trackmaniarl.core.collection.collector import EpisodeCollector
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.replay.store import InMemoryReplayStore
from trackmaniarl.core.runtime.components import IdentityFeaturePipeline


class ReusingEnvironment:
    def __init__(self, root: str) -> None:
        self.root = root
        self.buffer: dict[str, torch.Tensor | np.ndarray] = {
            "numpy": np.zeros(1, dtype=np.float32),
            "torch": torch.zeros(1),
        }

    def reset(self, *, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        for leaf in self.buffer.values():
            leaf[...] = 0
        return self.buffer.get(self.root, self.buffer), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        for leaf in self.buffer.values():
            leaf += 1
        return self.buffer.get(self.root, self.buffer), 1.0, False, False, {}


class ZeroPolicy:
    def act(self, observation: Any, mode: PolicyMode = PolicyMode.ONLINE) -> int:
        return 0


def test_episode_collector_snapshots_before_environment_mutates_buffer(
    subtests: pytest.Subtests,
) -> None:
    for root in ("numpy", "torch", "mapping"):
        with subtests.test(root=root):
            store = InMemoryReplayStore(2)
            environment = ReusingEnvironment(root)
            EpisodeCollector(store, IdentityFeaturePipeline(), ZeroPolicy()).collect(
                environment, "episode", 2
            )
            environment.reset()
            transitions = store.get(store.available_ids())
            assert len(transitions) == 2
            for index, item in enumerate(transitions):
                for values, expected in (
                    (item.observation, index),
                    (item.next_observation, index + 1),
                ):
                    leaves = values.values() if isinstance(values, dict) else (values,)
                    assert all(float(leaf[0]) == expected for leaf in leaves)
