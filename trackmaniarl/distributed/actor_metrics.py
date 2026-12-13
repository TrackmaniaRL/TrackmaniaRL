"""Episode-level metrics collected by distributed actors."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import ceil, isfinite
from numbers import Real
from typing import Any, Self

from trackmaniarl.core.contracts import ExploratoryPolicy
from trackmaniarl.distributed.actor_control_summary import _EMPTY_CONTROL_SUMMARY
from trackmaniarl.trackmania.diagnostics import ProgressBinDiagnostics, ProgressDiagnosticRecord

_START_STEPS = 50
_EXPLORATION_KINDS = ("greedy", "neighbor", "global", "held")
_PEDAL_MODES = ("coast", "gas_only", "brake_only", "both")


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


class ControlUsageTracker:
    def __init__(self) -> None:
        self.gas_total = 0.0
        self.gas_samples = self.brake_samples = self.steer_samples = 0
        self.pedal_samples = self.overlap = 0
        self.brake_total = 0.0
        self.brake_taps = 0
        self.steer_abs_total = 0.0
        self.race_ms_total = 0.0
        self.race_ms_values: list[float] = []
        self.race_ms_invalid_measurements = 0
        self.controller_ms_values: list[float] = []
        self.telemetry_wait_ms_values: list[float] = []
        self.telemetry_skipped_frames_total = 0
        self.telemetry_skipped_frames_max = 0
        self.telemetry_steps_with_skipped_frames = 0
        self.samples = 0

    def record(self, info: Mapping[str, Any]) -> None:
        gas = _optional_measurement(info.get("control_gas"))
        brake = _optional_measurement(info.get("control_brake"))
        steer = _optional_measurement(info.get("control_steer"))
        tap = bool(info.get("control_brake_tap", False))
        self.brake_taps += int(tap)
        if gas is not None and 0 <= gas <= 1:
            self.gas_total += gas
            self.gas_samples += 1
        if brake is not None and 0 <= brake <= 1:
            self.brake_total += brake
            self.brake_samples += 1
            if gas is not None and 0 <= gas <= 1:
                self.pedal_samples += 1
                self.overlap += int(not tap and gas > 0.25 and brake > 0.25)
        if steer is not None and -1 <= steer <= 1:
            self.steer_abs_total += abs(steer)
            self.steer_samples += 1
        self._record_race_time(info)
        self.controller_ms_values.append(float(info.get("controller_apply_ms", 0.0)))
        self.telemetry_wait_ms_values.append(float(info.get("telemetry_wait_ms", 0.0)))
        skipped_frames = int(info.get("telemetry_skipped_frames", 0))
        self.telemetry_skipped_frames_total += skipped_frames
        self.telemetry_skipped_frames_max = max(self.telemetry_skipped_frames_max, skipped_frames)
        self.telemetry_steps_with_skipped_frames += int(skipped_frames > 0)
        self.samples += 1

    def _record_race_time(self, info: Mapping[str, Any]) -> None:
        race_ms = _positive_finite_measurement(info.get("step_race_time_ms"))
        if race_ms is None:
            self.race_ms_invalid_measurements += 1
            return
        self.race_ms_total += race_ms
        self.race_ms_values.append(race_ms)

    def summary(self) -> dict[str, float]:
        if not self.samples:
            return self._empty_summary()
        race_count = len(self.race_ms_values)
        p99, maximum = _race_time_tail(self.race_ms_values)
        summary = {
            "control_pedal_measurement_count": float(self.pedal_samples),
            "control_pedal_coverage": self.pedal_samples / self.samples,
            "control_brake_tap_fraction": self.brake_taps / self.samples,
            "step_race_time_ms_mean": self.race_ms_total / race_count if race_count else 0.0,
            "step_race_time_ms_p99": p99,
            "step_race_time_ms_max": maximum,
            "step_race_time_measurement_count": float(race_count),
            "step_race_time_measurements_valid": float(self._race_time_measurements_valid()),
            "step_race_time_invalid_measurements": float(self.race_ms_invalid_measurements),
            "step_race_time_over_100ms_fraction": (
                sum(value > 100.0 for value in self.race_ms_values) / race_count
                if race_count
                else 0.0
            ),
        }
        if self.gas_samples:
            summary["control_gas_fraction"] = self.gas_total / self.gas_samples
        if self.brake_samples:
            summary["control_brake_fraction"] = self.brake_total / self.brake_samples
        if self.steer_samples:
            summary["control_steer_abs_mean"] = self.steer_abs_total / self.steer_samples
        if self.pedal_samples:
            summary["control_pedal_overlap_gt_025_fraction"] = self.overlap / self.pedal_samples
        summary.update(self._timing_summary())
        return summary

    def _race_time_measurements_valid(self) -> bool:
        return (
            self.samples > 0
            and len(self.race_ms_values) == self.samples
            and self.race_ms_invalid_measurements == 0
        )

    def _timing_summary(self) -> dict[str, float]:
        return {
            "controller_apply_ms_mean": sum(self.controller_ms_values) / self.samples,
            "controller_apply_ms_max": max(self.controller_ms_values),
            "telemetry_wait_ms_mean": sum(self.telemetry_wait_ms_values) / self.samples,
            "telemetry_wait_ms_max": max(self.telemetry_wait_ms_values),
            "telemetry_skipped_frames_total": float(self.telemetry_skipped_frames_total),
            "telemetry_skipped_frames_mean": self.telemetry_skipped_frames_total / self.samples,
            "telemetry_skipped_frames_max": float(self.telemetry_skipped_frames_max),
            "telemetry_steps_with_skipped_frames_fraction": (
                self.telemetry_steps_with_skipped_frames / self.samples
            ),
        }

    @staticmethod
    def _empty_summary() -> dict[str, float]:
        return dict(_EMPTY_CONTROL_SUMMARY)


def _race_time_tail(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    ordered = sorted(values)
    p99_index = ceil(0.99 * len(ordered)) - 1
    return ordered[p99_index], ordered[-1]


def _positive_finite_measurement(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    measurement = float(value)
    return measurement if isfinite(measurement) and measurement > 0.0 else None


@dataclass(slots=True)
class _StartDiagnostics:
    """Measure the first decisions without changing action selection or consuming RNG."""

    pedals: Counter[str] = field(default_factory=Counter)
    exploration: Counter[str] = field(default_factory=Counter)
    taps: int = 0
    peak: float | None = None
    start_peak: float | None = None
    first_progress_step: int | None = None
    first_progress_s: float | None = None

    def record(self, step: int, policy: Any, info: Mapping[str, Any]) -> None:
        progress = _optional_measurement(info.get("progress_pct"))
        if progress is not None:
            self.peak = max(self.peak, progress) if self.peak is not None else progress
            if self.first_progress_step is None and progress > 0:
                self.first_progress_step = step + 1
                race_ms = _positive_finite_measurement(info.get("race_time_ms"))
                self.first_progress_s = race_ms / 1000 if race_ms is not None else None
        if step >= _START_STEPS:
            return
        self.start_peak = self.peak
        kind = getattr(policy, "last_exploration_kind", None)
        if kind in _EXPLORATION_KINDS:
            self.exploration[kind] += 1
        gas = _optional_measurement(info.get("control_gas"))
        brake = _optional_measurement(info.get("control_brake"))
        if gas is not None and brake is not None:
            tap = bool(info.get("control_brake_tap"))
            self.taps += int(tap)
            mode = int(gas >= 0.5) + 2 * int(tap or brake >= 0.5)
            self.pedals[_PEDAL_MODES[mode]] += 1

    def summary(self) -> dict[str, float | int | None]:
        pedals = self.pedals.total()
        selections = self.exploration.total()
        return {
            "peak_progress_pct": self.peak,
            "start/first_progress_step": self.first_progress_step,
            "start/first_progress_s": self.first_progress_s,
            "start/reached_one_pct": float(self.start_peak >= 1)
            if self.start_peak is not None
            else None,
            "start/pedal_samples": pedals,
            "start/brake_tap_fraction": self.taps / pedals if pedals else None,
            **{
                f"start/{mode}_fraction": self.pedals[mode] / pedals if pedals else None
                for mode in _PEDAL_MODES
            },
            "start/selection_samples": selections,
            **{
                f"start/{kind}_fraction": self.exploration[kind] / selections
                if selections
                else None
                for kind in _EXPLORATION_KINDS
            },
        }


@dataclass(slots=True)
class EpisodeMetrics:
    diagnostics: ProgressBinDiagnostics
    epsilon_controlled: bool = False
    behavior_entropy_total: float = 0.0
    behavior_entropy_samples: int = 0
    total_reward: float = 0.0
    time_reward: float = 0.0
    pbrs_reward: float = 0.0
    progress_reward: float = 0.0
    projected_velocity_reward: float = 0.0
    projected_speed_reward: float = 0.0
    steering_delta_reward: float = 0.0
    collision_reward: float = 0.0
    collision_count: int = 0
    collision_detected_count: int = 0
    collision_penalty_observed_steps: int = 0
    collision_signal_observed_steps: int = 0
    terminal_reward: float = 0.0
    time_attack_terminal_reward: float = 0.0
    pace_reward: float = 0.0
    velocity_ratio_sum: float = 0.0
    velocity_ratio_max: float = 0.0
    final_info: Mapping[str, Any] = field(default_factory=dict)
    margins: MarginTracker = field(default_factory=MarginTracker)
    start: _StartDiagnostics = field(default_factory=_StartDiagnostics)
    controls: ControlUsageTracker = field(default_factory=ControlUsageTracker)
    inference_timing: InferenceTimingTracker = field(default_factory=InferenceTimingTracker)
    phase_timings: dict[str, InferenceTimingTracker] = field(default_factory=dict)

    @classmethod
    def from_policy(cls, policy: Any) -> Self:
        return cls(
            ProgressBinDiagnostics(policy_action_count(policy), bin_count=20),
            epsilon_controlled=isinstance(policy, ExploratoryPolicy),
        )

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
        self.start.record(self.controls.samples, policy, info)
        self.controls.record(info)
        behavior_info = info if policy_info is None else policy_info
        entropy = _optional_measurement(behavior_info.get("_trackmaniarl_behavior_entropy"))
        if entropy is not None and entropy >= 0.0:
            self.behavior_entropy_total += entropy
            self.behavior_entropy_samples += 1
        record = ProgressDiagnosticRecord(
            float(info.get("progress_pct", 0.0)), action, policy, info
        )
        self.diagnostics.record(record)

    def record_reward(self, reward: float, info: Mapping[str, Any]) -> None:
        self.total_reward += float(reward)
        self.time_reward += float(info.get("reward_time", 0.0))
        self.pbrs_reward += float(info.get("reward_pbrs", 0.0))
        self.progress_reward += float(info.get("reward_progress", 0.0))
        self.projected_velocity_reward += float(info.get("reward_projected_velocity", 0.0))
        self.projected_speed_reward += float(info.get("reward_projected_speed", 0.0))
        self.steering_delta_reward += float(info.get("reward_steering_delta", 0.0))
        self.collision_reward += float(info.get("reward_collision", 0.0))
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
        self.terminal_reward += float(info.get("reward_terminal", 0.0))
        self.time_attack_terminal_reward += float(info.get("reward_time_attack_terminal", 0.0))
        self.pace_reward += float(info.get("reward_pace", 0.0))
        velocity_ratio = float(info.get("projected_velocity_ratio", 0.0))
        self.velocity_ratio_sum += velocity_ratio
        self.velocity_ratio_max = max(self.velocity_ratio_max, velocity_ratio)
        self.final_info = info

    def summary_info(self, epsilon: float, version: int, transitions: int) -> dict[str, Any]:
        return {
            **dict(self.final_info),
            **self._reward_totals(),
            **self._progress_totals(transitions),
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
            **self.start.summary(),
            **self.controls.summary(),
            **self.inference_timing.summary(),
            **self._phase_summary(),
            **self.diagnostics.flat_summary(),
        }

    def _reward_totals(self) -> dict[str, float | int]:
        return {
            "reward_time": self.time_reward,
            "reward_pbrs": self.pbrs_reward,
            "reward_progress": self.progress_reward,
            "reward_projected_velocity": self.projected_velocity_reward,
            "reward_projected_speed": self.projected_speed_reward,
            "reward_steering_delta": self.steering_delta_reward,
            "reward_collision": self.collision_reward,
            "collision_count": self.collision_count,
            "collision_detected_count": self.collision_detected_count,
            "collision_penalty_observed_steps": self.collision_penalty_observed_steps,
            "collision_signal_observed_steps": self.collision_signal_observed_steps,
            "reward_terminal": self.terminal_reward,
            "reward_time_attack_terminal": self.time_attack_terminal_reward,
            "reward_pace": self.pace_reward,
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


def summarize_episode(reward: float, info: Mapping[str, Any], transitions: int) -> dict[str, Any]:
    termination = str(info.get("termination_reason") or "max_steps")
    summary: dict[str, Any] = {
        "return": reward,
        "reward_per_transition": reward / max(transitions, 1),
        "steps": transitions,
        "exploration_epsilon": _optional_measurement(info.get("actor_epsilon")),
        "exploration_epsilon_used": info.get("exploration_epsilon_used"),
        "policy_version": info["policy_version"],
    }
    summary.update(_reward_summary(info))
    summary.update(_progress_summary(info))
    summary.update(_control_summary(info))
    summary.update(_telemetry_summary(info))
    summary.update(_outcome_summary(info, termination))
    summary.update(
        {
            "policy/behavior_entropy_nats_mean": _optional_measurement(
                info.get("policy/behavior_entropy_nats_mean")
            ),
            "policy/behavior_entropy_sample_count": int(
                info.get("policy/behavior_entropy_sample_count", 0)
            ),
        }
    )
    summary.update(
        {
            key: _optional_measurement(value)
            for key, value in info.items()
            if key.startswith(("progress_bin/", "start/")) or key == "peak_progress_pct"
        }
    )
    return summary


def _reward_summary(info: Mapping[str, Any]) -> dict[str, float]:
    return {
        "reward/time": float(info.get("reward_time", 0.0)),
        "reward/pbrs": float(info.get("reward_pbrs", 0.0)),
        "reward/progress": float(info.get("reward_progress", 0.0)),
        "reward/projected_velocity": float(info.get("reward_projected_velocity", 0.0)),
        "reward/projected_speed": float(info.get("reward_projected_speed", 0.0)),
        "reward/steering_delta": float(info.get("reward_steering_delta", 0.0)),
        "reward/collision": float(info.get("reward_collision", 0.0)),
        "reward/terminal": float(info.get("reward_terminal", 0.0)),
        "reward/time_attack_terminal": float(info.get("reward_time_attack_terminal", 0.0)),
        "reward/pace": float(info.get("reward_pace", 0.0)),
    }


def _optional_measurement(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    measurement = float(value)
    return measurement if isfinite(measurement) else None


def _progress_summary(info: Mapping[str, Any]) -> dict[str, float | int | None]:
    return {
        "pace/reference_time_s": float(info.get("reference_time_s", 0.0)),
        "pace/time_debt_s": float(info.get("time_debt_s", 0.0)),
        "progress/nearest_distance_m": float(info.get("nearest_distance_m", 0.0)),
        "progress/accepted_delta_m": float(info.get("accepted_progress_delta_m", 0.0)),
        "progress/window_m": float(info.get("window_progress_m", 0.0)),
        "progress/steps_since": float(info.get("steps_since_progress", 0.0)),
        "potential/progress": float(info.get("potential_progress", 0.0)),
        "velocity/projected_mps": float(info.get("projected_velocity_mps", 0.0)),
        "velocity/ratio": float(info.get("projected_velocity_ratio", 0.0)),
        "velocity/ratio_mean": float(info.get("projected_velocity_ratio_mean", 0.0)),
        "velocity/ratio_max": float(info.get("projected_velocity_ratio_max", 0.0)),
        "collision/count": int(info.get("collision_count", 0)),
        "collision/detected_count": int(info.get("collision_detected_count", 0)),
        "collision/penalty_observed_steps": int(info.get("collision_penalty_observed_steps", 0)),
        "collision/signal_observed_steps": int(info.get("collision_signal_observed_steps", 0)),
        "q_margin/mean": _optional_measurement(info.get("q_margin_mean")),
        "q_margin/min": _optional_measurement(info.get("q_margin_min")),
        "q_margin/start_mean": _optional_measurement(info.get("q_margin_start_mean")),
        "q_margin/sample_count": int(info.get("q_margin_sample_count", 0)),
        "q_margin/start_sample_count": int(info.get("q_margin_start_sample_count", 0)),
    }


def _control_summary(info: Mapping[str, Any]) -> dict[str, float]:
    return {
        **_control_usage_summary(info),
        **_step_race_time_summary(info),
        **_control_timing_summary(info),
    }


def _control_usage_summary(info: Mapping[str, Any]) -> dict[str, float]:
    keys = (
        "gas_fraction",
        "brake_fraction",
        "brake_tap_fraction",
        "steer_abs_mean",
        "pedal_coverage",
        "pedal_measurement_count",
        "pedal_overlap_gt_025_fraction",
    )
    return {
        f"control/{key}": val
        for key in keys
        if (val := _optional_measurement(info.get(f"control_{key}"))) is not None
    }


def _step_race_time_summary(info: Mapping[str, Any]) -> dict[str, float]:
    return {
        "timing/step_race_ms_mean": float(info.get("step_race_time_ms_mean", 0.0)),
        "timing/step_race_ms_p99": float(info.get("step_race_time_ms_p99", 0.0)),
        "timing/step_race_ms_max": float(info.get("step_race_time_ms_max", 0.0)),
        "timing/step_race_measurement_count": float(
            info.get("step_race_time_measurement_count", 0.0)
        ),
        "timing/step_race_measurements_valid": float(
            info.get("step_race_time_measurements_valid", 0.0)
        ),
    }


def _control_timing_summary(info: Mapping[str, Any]) -> dict[str, float]:
    return {
        "timing/policy_inference_ms_mean": float(info.get("policy_inference_ms_mean", 0.0)),
        "timing/policy_inference_ms_max": float(info.get("policy_inference_ms_max", 0.0)),
        "controller_apply_ms_mean": float(info.get("controller_apply_ms_mean", 0.0)),
        "controller_apply_ms_max": float(info.get("controller_apply_ms_max", 0.0)),
        "telemetry_wait_ms_mean": float(info.get("telemetry_wait_ms_mean", 0.0)),
        "telemetry_wait_ms_max": float(info.get("telemetry_wait_ms_max", 0.0)),
        "timing/policy_inference_over_100ms_fraction": float(
            info.get("policy_inference_over_100ms_fraction", 0.0)
        ),
        "timing/step_race_invalid_measurements": float(
            info.get("step_race_time_invalid_measurements", 0.0)
        ),
        "timing/step_race_over_100ms_fraction": float(
            info.get("step_race_time_over_100ms_fraction", 0.0)
        ),
        **{
            f"timing/actor_{phase}_ms_{statistic}": float(
                info.get(f"actor_{phase}_ms_{statistic}", 0.0)
            )
            for phase in ("environment", "preprocessing", "diagnostics", "bookkeeping")
            for statistic in ("mean", "max")
        },
    }


def _telemetry_summary(info: Mapping[str, Any]) -> dict[str, float]:
    return {
        "telemetry_skipped_frames_total": float(info.get("telemetry_skipped_frames_total", 0.0)),
        "telemetry_skipped_frames_mean": float(info.get("telemetry_skipped_frames_mean", 0.0)),
        "telemetry_skipped_frames_max": float(info.get("telemetry_skipped_frames_max", 0.0)),
        "telemetry_steps_with_skipped_frames_fraction": float(
            info.get("telemetry_steps_with_skipped_frames_fraction", 0.0)
        ),
        "telemetry/error": float(info.get("telemetry_error", 0.0)),
    }


def _outcome_summary(info: Mapping[str, Any], termination: str) -> dict[str, float | str | None]:
    finished = termination == "finished"
    race_time_s = float(info.get("race_time_ms", 0.0)) / 1_000.0
    return {
        "progress_pct": float(info.get("progress_pct", 0.0)),
        "progress_m": float(info.get("progress_m", 0.0)),
        "duration_s": float(info.get("episode_elapsed_s", 0.0)),
        "race_time_s": race_time_s,
        "finish_time_s": race_time_s if finished else 0.0,
        "finish_time_source": info.get("finish_time_source", "race_clock")
        if finished and race_time_s > 0
        else None,
        "finished": float(finished),
        "termination": termination,
        "termination/finished": float(finished),
        "termination/no_progress": float(termination == "no_progress"),
        "termination/slow_progress": float(termination == "slow_progress"),
        "termination/off_track": float(termination == "off_track"),
        "termination/time_limit": float(termination == "time_limit"),
        "termination/max_steps": float(termination == "max_steps"),
        "termination/telemetry_error": float(termination == "telemetry_error"),
        **_native_episode_clock_summary(info),
    }


def _native_episode_clock_summary(info: Mapping[str, Any]) -> dict[str, float | str]:
    """Keep actual cross-process clock witnesses; absent timing stays absent."""
    keys = ("episode_started_monotonic", "episode_observed_monotonic")
    if any(key not in info for key in keys):
        return {}
    result: dict[str, float | str] = {f"timing/{key}": float(info[key]) for key in keys}
    for key in ("actor", "episode"):
        value = info.get(key)
        if isinstance(value, str) and value:
            result[f"headless/environment_{key}"] = value
    return result
