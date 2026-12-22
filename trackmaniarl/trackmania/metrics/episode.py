"""Observation and reward diagnostics for one driving episode."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Self

from trackmaniarl.trackmania.metrics.controls import ControlUsageTracker, StartDiagnostics
from trackmaniarl.trackmania.metrics.progress import (
    ProgressBinDiagnostics,
    ProgressDiagnosticRecord,
)

REWARD_FIELDS = (
    "reward_time",
    "reward_pbrs",
    "reward_progress",
    "reward_projected_velocity",
    "reward_projected_speed",
    "reward_steering_delta",
    "reward_collision",
    "reward_terminal",
    "reward_time_attack_terminal",
    "reward_pace",
)


@dataclass(slots=True)
class DrivingDiagnostics:
    progress: ProgressBinDiagnostics
    start: StartDiagnostics
    controls: ControlUsageTracker = field(default_factory=ControlUsageTracker)
    rewards: dict[str, float] = field(default_factory=lambda: dict.fromkeys(REWARD_FIELDS, 0.0))
    collision_count: int = 0
    collision_detected_count: int = 0
    collision_penalty_observed_steps: int = 0
    collision_signal_observed_steps: int = 0
    velocity_ratio_sum: float = 0.0
    velocity_ratio_max: float = 0.0

    @classmethod
    def from_policy(cls, policy: Any, start_steps: int) -> Self:
        return cls(
            ProgressBinDiagnostics(policy_action_count(policy), bin_count=20),
            StartDiagnostics(start_steps),
        )

    def record_step(self, action: Any, policy: Any, info: Mapping[str, Any]) -> None:
        self.start.record(self.controls.samples, policy, info)
        self.controls.record(info)
        record = ProgressDiagnosticRecord(
            float(info.get("progress_pct", 0.0)), action, policy, info
        )
        self.progress.record(record)

    def record_reward(self, info: Mapping[str, Any]) -> None:
        for key in REWARD_FIELDS:
            self.rewards[key] += float(info.get(key, 0.0))
        # A keyboard controller reports placeholder false flags without a sensor.
        if info.get("collision_signal_available", True) is True:
            penalty = info.get("collision")
            detected = info.get("collision_detected")
            if isinstance(penalty, bool):
                self.collision_penalty_observed_steps += 1
                self.collision_count += int(penalty)
            if isinstance(detected, bool):
                self.collision_signal_observed_steps += 1
                self.collision_detected_count += int(detected)
        velocity_ratio = float(info.get("projected_velocity_ratio", 0.0))
        self.velocity_ratio_sum += velocity_ratio
        self.velocity_ratio_max = max(self.velocity_ratio_max, velocity_ratio)

    def summary(self, transitions: int) -> dict[str, Any]:
        return {
            **self.rewards,
            **self._collision_totals(),
            **self._progress_totals(transitions),
            **self.start.summary(),
            **self.controls.summary(),
            **self.progress.flat_summary(),
        }

    def _collision_totals(self) -> dict[str, int]:
        return {
            "collision_count": self.collision_count,
            "collision_detected_count": self.collision_detected_count,
            "collision_penalty_observed_steps": self.collision_penalty_observed_steps,
            "collision_signal_observed_steps": self.collision_signal_observed_steps,
        }

    def _progress_totals(self, transitions: int) -> dict[str, float]:
        return {
            "projected_velocity_ratio_mean": self.velocity_ratio_sum / max(transitions, 1),
            "projected_velocity_ratio_max": self.velocity_ratio_max,
        }


def policy_action_count(policy: Any) -> int:
    model = getattr(policy, "model", None)
    count = getattr(model, "action_count", 78)
    if not isinstance(count, int) or count < 2:
        raise ValueError("TrackMania policy must expose at least two actions")
    return count
