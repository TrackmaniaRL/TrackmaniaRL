"""Episode-level policy and runtime metrics collected by distributed actors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, Self

from trackmaniarl.core.contracts import ExploratoryPolicy
from trackmaniarl.trackmania.metrics.controls import optional_measurement
from trackmaniarl.trackmania.metrics.episode import DrivingDiagnostics
from trackmaniarl.trackmania.metrics.summary import driving_summary

_START_STEPS = 50


class EpisodeDiagnostics(Protocol):
    """Environment-specific measurements accompanying the policy statistics."""

    def record_step(self, action: Any, policy: Any, info: Mapping[str, Any]) -> None: ...

    def record_reward(self, info: Mapping[str, Any]) -> None: ...

    def summary(self, transitions: int) -> dict[str, Any]: ...


class InferenceTimingTracker:
    def __init__(self) -> None:
        self.total_s = 0.0
        self.maximum_s = 0.0
        self.samples = 0
        self.over_100ms = 0

    def record(self, duration_s: float) -> None:
        self.total_s += duration_s
        self.maximum_s = max(self.maximum_s, duration_s)
        self.samples += 1
        self.over_100ms += int(duration_s > 0.1)

    def summary(self) -> dict[str, float]:
        mean_s = self.total_s / self.samples if self.samples else 0.0
        return {
            "policy_inference_ms_mean": mean_s * 1_000.0,
            "policy_inference_ms_max": self.maximum_s * 1_000.0,
            "policy_inference_over_100ms_fraction": self.over_100ms / max(1, self.samples),
        }


class MarginTracker:
    def __init__(self) -> None:
        self.total = 0.0
        self.minimum = float("inf")
        self.samples = 0
        self.start_total = 0.0
        self.start_samples = 0

    def record(self, policy: Any, step: int) -> None:
        margin = getattr(policy, "last_q_margin", None)
        if margin is None:
            return
        value = float(margin)
        self.total += value
        self.minimum = min(self.minimum, value)
        self.samples += 1
        if step < _START_STEPS:
            self.start_total += value
            self.start_samples += 1

    def summary(self) -> dict[str, float | None]:
        return {
            "q_margin_mean": self.total / self.samples if self.samples else None,
            "q_margin_min": self.minimum if self.samples else None,
            "q_margin_start_mean": (
                self.start_total / self.start_samples if self.start_samples else None
            ),
            "q_margin_sample_count": float(self.samples),
            "q_margin_start_sample_count": float(self.start_samples),
        }


@dataclass(slots=True)
class EpisodeMetrics:
    diagnostics: EpisodeDiagnostics
    epsilon_controlled: bool = False
    behavior_entropy_total: float = 0.0
    behavior_entropy_samples: int = 0
    total_reward: float = 0.0
    transitions: int = 0
    final_info: Mapping[str, Any] = field(default_factory=dict)
    margins: MarginTracker = field(default_factory=MarginTracker)
    inference_timing: InferenceTimingTracker = field(default_factory=InferenceTimingTracker)
    phase_timings: dict[str, InferenceTimingTracker] = field(default_factory=dict)

    @classmethod
    def from_policy(cls, policy: Any, *, diagnostics: EpisodeDiagnostics | None = None) -> Self:
        if diagnostics is None:
            diagnostics = DrivingDiagnostics.from_policy(policy, _START_STEPS)
        return cls(diagnostics, epsilon_controlled=isinstance(policy, ExploratoryPolicy))

    def record_policy(self, policy: Any, step: int) -> None:
        self.margins.record(policy, step)

    def record_inference(self, duration_s: float) -> None:
        self.inference_timing.record(duration_s)

    def record_phase(self, name: str, duration_s: float) -> None:
        tracker = self.phase_timings.get(name)
        if tracker is None:
            tracker = InferenceTimingTracker()
            self.phase_timings[name] = tracker
        tracker.record(duration_s)

    def _phase_summary(self) -> dict[str, float]:
        return {
            f"actor_{name}_ms_{statistic}": value
            for name, tracker in self.phase_timings.items()
            for statistic, value in (
                ("mean", tracker.total_s * 1_000.0 / max(1, tracker.samples)),
                ("max", tracker.maximum_s * 1_000.0),
            )
        }

    def record_diagnostics(  # noqa: PLR0913 - policy statistics stay separate from environment info
        self,
        action: Any,
        policy: Any,
        info: Mapping[str, Any],
        *,
        policy_info: Mapping[str, Any] | None = None,
    ) -> None:
        self.diagnostics.record_step(action, policy, info)
        self.transitions += 1
        behavior_info = info if policy_info is None else policy_info
        entropy = optional_measurement(behavior_info.get("_trackmaniarl_behavior_entropy"))
        if entropy is not None and entropy >= 0.0:
            self.behavior_entropy_total += entropy
            self.behavior_entropy_samples += 1

    def record_reward(self, reward: float, info: Mapping[str, Any]) -> None:
        self.total_reward += float(reward)
        self.diagnostics.record_reward(info)
        self.final_info = info

    def summary_info(self, epsilon: float, version: int, transitions: int) -> dict[str, Any]:
        return {
            **dict(self.final_info),
            **self.diagnostics.summary(transitions),
            "actor_epsilon": epsilon if self.epsilon_controlled else None,
            "exploration_epsilon_used": self.epsilon_controlled,
            "policy/behavior_entropy_nats_mean": (
                self.behavior_entropy_total / self.behavior_entropy_samples
                if self.behavior_entropy_samples
                else None
            ),
            "policy/behavior_entropy_sample_count": self.behavior_entropy_samples,
            "policy_version": version,
            **self.margins.summary(),
            **self.inference_timing.summary(),
            **self._phase_summary(),
        }


def summarize_episode(reward: float, info: Mapping[str, Any], transitions: int) -> dict[str, Any]:
    return {
        "return": reward,
        "reward_per_transition": reward / max(transitions, 1),
        "steps": transitions,
        "exploration_epsilon": optional_measurement(info.get("actor_epsilon")),
        "exploration_epsilon_used": info.get("exploration_epsilon_used"),
        "policy_version": info["policy_version"],
        **_policy_summary(info),
        **_runtime_summary(info),
        **driving_summary(info),
    }


def _policy_summary(info: Mapping[str, Any]) -> dict[str, float | int | None]:
    return {
        "policy/behavior_entropy_nats_mean": optional_measurement(
            info.get("policy/behavior_entropy_nats_mean")
        ),
        "policy/behavior_entropy_sample_count": int(
            info.get("policy/behavior_entropy_sample_count", 0)
        ),
        "q_margin/mean": optional_measurement(info.get("q_margin_mean")),
        "q_margin/min": optional_measurement(info.get("q_margin_min")),
        "q_margin/start_mean": optional_measurement(info.get("q_margin_start_mean")),
        "q_margin/sample_count": int(info.get("q_margin_sample_count", 0)),
        "q_margin/start_sample_count": int(info.get("q_margin_start_sample_count", 0)),
    }


def _runtime_summary(info: Mapping[str, Any]) -> dict[str, float]:
    return {
        "timing/policy_inference_ms_mean": float(info.get("policy_inference_ms_mean", 0.0)),
        "timing/policy_inference_ms_max": float(info.get("policy_inference_ms_max", 0.0)),
        "timing/policy_inference_over_100ms_fraction": float(
            info.get("policy_inference_over_100ms_fraction", 0.0)
        ),
        **{
            f"timing/actor_{phase}_ms_{statistic}": float(
                info.get(f"actor_{phase}_ms_{statistic}", 0.0)
            )
            for phase in ("environment", "preprocessing", "diagnostics", "bookkeeping")
            for statistic in ("mean", "max")
        },
    }
