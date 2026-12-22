"""Control inputs, race clocks and telemetry coverage from a single episode."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import ceil, isfinite
from numbers import Real
from typing import Any

_EXPLORATION_KINDS = ("greedy", "neighbor", "global", "held")
_PEDAL_MODES = ("coast", "gas_only", "brake_only", "both")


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
        gas = optional_measurement(info.get("control_gas"))
        brake = optional_measurement(info.get("control_brake"))
        steer = optional_measurement(info.get("control_steer"))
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
        race_ms = positive_finite_measurement(info.get("step_race_time_ms"))
        if race_ms is None:
            self.race_ms_invalid_measurements += 1
            return
        self.race_ms_total += race_ms
        self.race_ms_values.append(race_ms)

    def summary(self) -> dict[str, float]:
        # Empty episodes keep zero coverage without inventing measured pedal values.
        denominator = max(1, self.samples)
        race_count = len(self.race_ms_values)
        p99, maximum = race_time_tail(self.race_ms_values)
        summary = {
            "control_pedal_measurement_count": float(self.pedal_samples),
            "control_pedal_coverage": self.pedal_samples / denominator,
            "control_brake_tap_fraction": self.brake_taps / denominator,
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
        summary.update(self._timing_summary(denominator))
        return summary

    def _race_time_measurements_valid(self) -> bool:
        return (
            self.samples > 0
            and len(self.race_ms_values) == self.samples
            and self.race_ms_invalid_measurements == 0
        )

    def _timing_summary(self, denominator: int) -> dict[str, float]:
        return {
            "controller_apply_ms_mean": sum(self.controller_ms_values) / denominator,
            "controller_apply_ms_max": max(self.controller_ms_values, default=0.0),
            "telemetry_wait_ms_mean": sum(self.telemetry_wait_ms_values) / denominator,
            "telemetry_wait_ms_max": max(self.telemetry_wait_ms_values, default=0.0),
            "telemetry_skipped_frames_total": float(self.telemetry_skipped_frames_total),
            "telemetry_skipped_frames_mean": self.telemetry_skipped_frames_total / denominator,
            "telemetry_skipped_frames_max": float(self.telemetry_skipped_frames_max),
            "telemetry_steps_with_skipped_frames_fraction": (
                self.telemetry_steps_with_skipped_frames / denominator
            ),
        }


def race_time_tail(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    ordered = sorted(values)
    p99_index = ceil(0.99 * len(ordered)) - 1
    return ordered[p99_index], ordered[-1]


def positive_finite_measurement(value: object) -> float | None:
    measurement = optional_measurement(value)
    return measurement if measurement is not None and measurement > 0 else None


@dataclass(slots=True)
class StartDiagnostics:
    """Measure the first decisions without changing action selection or consuming RNG."""

    start_steps: int
    pedals: Counter[str] = field(default_factory=Counter)
    exploration: Counter[str] = field(default_factory=Counter)
    taps: int = 0
    peak: float | None = None
    start_peak: float | None = None
    first_progress_step: int | None = None
    first_progress_s: float | None = None

    def record(self, step: int, policy: Any, info: Mapping[str, Any]) -> None:
        progress = optional_measurement(info.get("progress_pct"))
        if progress is not None:
            self.peak = max(self.peak, progress) if self.peak is not None else progress
            if self.first_progress_step is None and progress > 0:
                self.first_progress_step = step + 1
                race_ms = positive_finite_measurement(info.get("race_time_ms"))
                self.first_progress_s = race_ms / 1000 if race_ms is not None else None
        if step >= self.start_steps:
            return
        self.start_peak = self.peak
        kind = getattr(policy, "last_exploration_kind", None)
        if kind in _EXPLORATION_KINDS:
            self.exploration[kind] += 1
        gas = optional_measurement(info.get("control_gas"))
        brake = optional_measurement(info.get("control_brake"))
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


def optional_measurement(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    measurement = float(value)
    return measurement if isfinite(measurement) else None
