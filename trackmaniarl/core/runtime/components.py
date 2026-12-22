"""Lightweight feature pipelines and smoke-test components."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.data import TrainingBatch, Transition


class IdentityFeaturePipeline:
    """Collates transitions into explicit lists without copying arbitrary PyTrees."""

    def transform_observation(self, observation: Any) -> Any:
        return observation

    def collate(self, transitions: list[Transition]) -> dict[str, Any]:
        return {
            "observations": [item.observation for item in transitions],
            "actions": [item.action for item in transitions],
            "rewards": [item.reward for item in transitions],
            "next_observations": [item.next_observation for item in transitions],
            "terminated": [item.terminated for item in transitions],
            "truncated": [item.truncated for item in transitions],
        }


class TensorFeaturePipeline:
    """Pass tensor observations through and let replay collate the standard fields.

    The resulting TrainingBatch has no duplicate raw lists in its data mapping.
    In particular, continuous actions returned as NumPy arrays are stacked once
    in batch.actions and reach Torch learners as tensors.
    """

    def transform_observation(self, observation: Any) -> Any:
        return observation

    def collate(self, transitions: list[Transition]) -> dict[str, Any]:
        return {}


class ZeroPolicy:
    """Safe policy used only by the synthetic validation path."""

    def act(self, observation: Any, mode: PolicyMode = PolicyMode.ONLINE) -> float:
        del observation, mode
        return 0.0


class SmokeLearner:
    """Minimal learner proving an extension implements the TrackmaniaRL contract."""

    def __init__(self) -> None:
        self._updates = 0
        self._policy = ZeroPolicy()

    def setup(self, context: Mapping[str, Any]) -> None:
        del context

    def update(self, batch: TrainingBatch) -> Mapping[str, float]:
        rewards = batch.data["rewards"]
        self._updates += 1
        return {
            "train/mean_reward": float(sum(rewards) / len(rewards)),
            "train/updates": self._updates,
        }

    def policy(self) -> ZeroPolicy:
        return self._policy

    def state_dict(self) -> Mapping[str, Any]:
        return {"updates": self._updates}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._updates = int(state["updates"])
