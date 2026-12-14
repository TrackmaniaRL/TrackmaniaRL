"""Validate replay rows before changing slots or accepting a durable submission."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np

from trackmaniarl.core.data import Transition
from trackmaniarl.core.replay.store_pace import validated_sampling_pace
from trackmaniarl.core.replay.store_support import _is_demo, _TreeColumns


def replay_index(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Replay {field} must be a nonnegative int64")
    number = int(value)
    if not 0 <= number <= np.iinfo(np.int64).max:
        raise ValueError(f"Replay {field} must be a nonnegative int64")
    return number


def validate_info(info: Mapping[str, Any]) -> bool:
    if not isinstance(info, Mapping):
        raise ValueError("Replay info must be a mapping")
    if "sampling/projected_lap_time_s" in info:
        pace = info["sampling/projected_lap_time_s"]
        if isinstance(pace, bool) or not isinstance(pace, (float, int, np.floating, np.integer)):
            raise ValueError("Invalid projected replay sampling pace")
        if pace != np.inf:
            validated_sampling_pace(float(pace))
    return _is_demo(info)


def validate_transition(transition: Transition) -> bool:
    if not isinstance(transition.terminated, (bool, np.bool_)) or not isinstance(
        transition.truncated, (bool, np.bool_)
    ):
        raise ValueError("Replay terminated and truncated must be boolean")
    if transition.next_observation is None and not transition.terminated:
        raise ValueError("Nonterminal replay transitions require a next observation")
    if transition.step is not None:
        replay_index(transition.step, "step")
    if transition.episode_id is not None and not isinstance(transition.episode_id, str):
        raise ValueError("Replay episode_id must be a string or None")
    if (
        isinstance(transition.reward, bool)
        or not isinstance(transition.reward, (float, int, np.floating, np.integer))
        or not isfinite(transition.reward)
    ):
        raise ValueError("Replay reward must be a finite number")
    return validate_info(transition.info)


@dataclass(frozen=True, slots=True)
class ReplaySchema:
    """Zero-row schemas for checking a stream without mutating live replay."""

    observations: _TreeColumns
    actions: _TreeColumns

    @classmethod
    def from_transition(cls, transition: Transition) -> ReplaySchema:
        schema = cls(_TreeColumns(0, transition.observation), _TreeColumns(0, transition.action))
        schema.validate(transition)
        return schema

    def validate(self, transition: Transition) -> None:
        validate_transition(transition)
        self.observations.prepare(transition.observation)
        self.actions.prepare(transition.action)
        if transition.next_observation is not None:
            self.observations.prepare(transition.next_observation)
