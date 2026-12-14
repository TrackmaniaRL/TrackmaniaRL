"""Versioned TrackMania evaluation-suite models and standard score calculation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from statistics import mean, median

from trackmaniarl.core.config.spec import DEFAULT_EVALUATION_TIME_BUCKETS_S

STANDARD_METRICS = (
    "eval/finish_rate",
    "eval/finished_trials",
    "eval/race_clock_finishes",
    "eval/race_clock_complete",
    "eval/technical_errors",
    "eval/issued_control_measurement_count",
    "eval/issued_pedal_coverage",
    "eval/issued_gas_mean",
    "eval/issued_brake_mean",
    "eval/issued_pedal_overlap_gt_025_fraction",
    "eval/finish_time_s",
    "eval/median_finish_time_s",
    "eval/best_finish_time_s",
    "eval/sub40_rate",
    "eval/sub38_rate",
    "eval/sub36_rate",
    "eval/failure_progress_mean_pct",
    "eval/crash_rate",
    "eval/collision_signal_observed_fraction",
    "eval/collision_signal_episode_fraction",
    "eval/collision_signal_coverage_complete",
    "eval/crash_terminal_rate",
    "eval/reward",
    "eval/action_latency_ms",
    "eval/action_latency_ms_p95_max",
    "eval/vision_capture_ms",
    "eval/vision_capture_ms_p95_max",
    "eval/vision_capture_measurement_count",
    "eval/vision_pairing_delay_ms",
    "eval/vision_pairing_delay_ms_p95_max",
    "eval/vision_pairing_measurement_count",
    "eval/controller_apply_ms",
    "eval/telemetry_wait_ms",
    "eval/control_brake_tap_fraction",
    "eval/step_race_time_ms_p99",
    "eval/step_race_time_ms_max",
    "eval/step_race_time_measurement_count",
    "eval/step_race_time_expected_measurement_count",
    "eval/step_race_time_measurements_valid",
    "eval/telemetry_skipped_frames_total",
    "eval/telemetry_skipped_frames_mean",
    "eval/telemetry_skipped_frames_max",
    "eval/telemetry_skipped_frames_measurement_count",
    "eval/telemetry_skipped_frames_expected_measurement_count",
    "eval/telemetry_skipped_frames_measurements_valid",
    "eval/telemetry_steps_with_skipped_frames_fraction",
    "eval/throughput_fps",
)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """One episode's normalized outcome, independent of the tracker backend."""

    finished: bool
    finish_time_s: float | None
    crashed: bool
    reward: float
    action_latency_ms: float
    throughput_fps: float
    progress_pct: float = 0.0
    map_id: str = ""
    map_uid: str = ""
    trial_index: int = 0
    telemetry_error: str | None = None
    controller_error: str | None = None
    progress_bins: Mapping[str, Mapping[str, float | None]] | None = None
    steps: int = 0
    controller_apply_ms: float = 0.0
    telemetry_wait_ms: float = 0.0
    control_brake_tap_fraction: float = 0.0
    issued_control_counts: Mapping[str, int] | None = None
    issued_control_measurement_count: int = 0
    issued_control_measurements_valid: bool = False
    issued_gas_mean: float | None = None
    step_race_time_ms_p99: float = 0.0
    step_race_time_ms_max: float = 0.0
    step_race_time_measurement_count: int = 0
    step_race_time_measurements_valid: bool = False
    telemetry_skipped_frames_total: int = 0
    telemetry_skipped_frames_mean: float = 0.0
    telemetry_skipped_frames_max: int = 0
    telemetry_steps_with_skipped_frames_fraction: float = 0.0
    termination_reason: str = "unknown"
    finish_time_source: str | None = None
    action_latency_ms_p95: float = 0.0
    vision_capture_ms: float = 0.0
    vision_capture_ms_p95: float = 0.0
    vision_capture_measurement_count: int = 0
    vision_pairing_delay_ms: float = 0.0
    vision_pairing_delay_ms_p95: float = 0.0
    vision_pairing_measurement_count: int = 0
    telemetry_skipped_frames_measurement_count: int = 0
    telemetry_skipped_frames_measurements_valid: bool = False
    collision_signal_observed_steps: int = 0
    collision_signal_positive_steps: int = 0
    collision_signal_first_step: int | None = None
    collision_signal_first_race_time_s: float | None = None
    collision_signal_first_progress_pct: float | None = None
    collision_signal_fields: tuple[str, ...] = ()
    crash_terminal_reason: str | None = None
    peak_progress_pct: float | None = None
    issued_brake_mean: float | None = None
    issued_pedal_overlap_gt_025_fraction: float | None = None


@dataclass(frozen=True, slots=True)
class _EvaluationSummary:
    values: list[EvaluationResult]
    finished_times: list[float]
    failed_progress: list[float]
    total_steps: int
    skipped_frames: int


def _race_time(item: EvaluationResult) -> float | None:
    time = item.finish_time_s
    if (
        item.finished
        and item.finish_time_source == "race_clock"
        and time is not None
        and not isinstance(time, bool)
        and isfinite(time)
        and time > 0
    ):
        return time
    return None


def _summarize(values: list[EvaluationResult]) -> _EvaluationSummary:
    finished_times = [t for item in values if (t := _race_time(item)) is not None]
    return _EvaluationSummary(
        values,
        finished_times,
        [
            item.progress_pct
            for item in values
            if not item.finished and item.telemetry_error is None and item.controller_error is None
        ],
        sum(item.steps for item in values),
        sum(item.telemetry_skipped_frames_total for item in values),
    )


def _finish_metrics(summary: _EvaluationSummary, buckets: tuple[float, ...]) -> dict[str, float]:
    times = summary.finished_times
    finishes = sum(item.finished for item in summary.values)
    count = len(summary.values)
    complete = bool(times) and len(times) == finishes
    metrics = {
        "eval/finish_rate": finishes / count,
        "eval/finished_trials": float(finishes),
        "eval/race_clock_finishes": float(len(times)),
        "eval/race_clock_complete": float(complete),
        "eval/technical_errors": float(
            sum(
                item.telemetry_error is not None or item.controller_error is not None
                for item in summary.values
            )
        ),
        **{
            f"eval/sub{bucket:g}_rate": sum(t < bucket for t in times) / count for bucket in buckets
        },
    }
    # Numeric metric consumers expect floats. An unmeasured statistic is absent.
    if complete:
        metrics.update(
            {
                "eval/finish_time_s": mean(times),
                "eval/median_finish_time_s": median(times),
                "eval/best_finish_time_s": min(times),
            }
        )
    return metrics


def _issued_metrics(summary: _EvaluationSummary) -> dict[str, float]:
    count = sum(item.issued_control_measurement_count for item in summary.values)
    metrics = {
        "eval/issued_pedal_coverage": count / max(summary.total_steps, 1),
        "eval/issued_control_measurement_count": float(count),
    }
    for field in ("issued_gas_mean", "issued_brake_mean", "issued_pedal_overlap_gt_025_fraction"):
        measured = [
            (getattr(item, field), item.issued_control_measurement_count)
            for item in summary.values
            if getattr(item, field) is not None
        ]
        n = sum(samples for _, samples in measured)
        if n:
            metrics[f"eval/{field}"] = sum(value * samples for value, samples in measured) / n
    return metrics


def _step_metrics(summary: _EvaluationSummary) -> dict[str, float]:
    metrics = _control_loop_metrics(summary)
    metrics.update(_skipped_frame_metrics(summary))
    metrics.update(_vision_timing_metrics(summary.values))
    return metrics


def _control_loop_metrics(summary: _EvaluationSummary) -> dict[str, float]:
    values = summary.values
    steps = summary.total_steps
    return {
        "eval/action_latency_ms": _step_weighted_mean(values, "action_latency_ms", steps),
        "eval/action_latency_ms_p95_max": max(item.action_latency_ms_p95 for item in values),
        "eval/controller_apply_ms": _step_weighted_mean(values, "controller_apply_ms", steps),
        "eval/telemetry_wait_ms": _step_weighted_mean(values, "telemetry_wait_ms", steps),
        "eval/control_brake_tap_fraction": _step_weighted_mean(
            values, "control_brake_tap_fraction", steps
        ),
        **_step_race_time_metrics(values, steps),
    }


def _vision_timing_metrics(values: list[EvaluationResult]) -> dict[str, float]:
    """Report measured means and worst episode tails; absent cameras have zero counts."""
    metrics = {}
    for prefix, count_field in (
        ("vision_capture", "vision_capture_measurement_count"),
        ("vision_pairing_delay", "vision_pairing_measurement_count"),
    ):
        count = sum(getattr(item, count_field) for item in values)
        measured_sum = sum(
            getattr(item, f"{prefix}_ms") * getattr(item, count_field) for item in values
        )
        metrics[f"eval/{prefix}_ms"] = measured_sum / count if count else 0.0
        metrics[f"eval/{prefix}_ms_p95_max"] = max(
            getattr(item, f"{prefix}_ms_p95") for item in values
        )
        metrics[f"eval/{count_field}"] = float(count)
    return metrics


def _step_race_time_metrics(values: list[EvaluationResult], steps: int) -> dict[str, float]:
    return {
        "eval/step_race_time_ms_p99": max(item.step_race_time_ms_p99 for item in values),
        "eval/step_race_time_ms_max": max(item.step_race_time_ms_max for item in values),
        "eval/step_race_time_measurement_count": float(
            sum(item.step_race_time_measurement_count for item in values)
        ),
        "eval/step_race_time_expected_measurement_count": float(steps),
        "eval/step_race_time_measurements_valid": float(_step_race_time_measurements_valid(values)),
    }


def _step_race_time_measurements_valid(values: list[EvaluationResult]) -> bool:
    return all(
        item.steps > 0
        and item.step_race_time_measurements_valid
        and item.step_race_time_measurement_count == item.steps
        for item in values
    )


def _skipped_frame_metrics(summary: _EvaluationSummary) -> dict[str, float]:
    values = summary.values
    steps = summary.total_steps
    skipped = summary.skipped_frames
    return {
        "eval/telemetry_skipped_frames_total": float(skipped),
        "eval/telemetry_skipped_frames_mean": skipped / steps if steps else 0.0,
        "eval/telemetry_skipped_frames_max": float(
            max(item.telemetry_skipped_frames_max for item in values)
        ),
        "eval/telemetry_skipped_frames_measurement_count": float(
            sum(item.telemetry_skipped_frames_measurement_count for item in values)
        ),
        "eval/telemetry_skipped_frames_expected_measurement_count": float(steps),
        "eval/telemetry_skipped_frames_measurements_valid": float(
            all(
                item.steps > 0
                and item.telemetry_skipped_frames_measurements_valid
                and item.telemetry_skipped_frames_measurement_count == item.steps
                for item in values
            )
        ),
        "eval/telemetry_steps_with_skipped_frames_fraction": _step_weighted_mean(
            values, "telemetry_steps_with_skipped_frames_fraction", steps
        ),
    }


def _outcome_metrics(summary: _EvaluationSummary) -> dict[str, float]:
    values = summary.values
    return {
        **(
            {"eval/failure_progress_mean_pct": mean(summary.failed_progress)}
            if summary.failed_progress
            else {}
        ),
        "eval/crash_rate": mean(float(item.crashed) for item in values),
        "eval/collision_signal_observed_fraction": mean(
            float(item.collision_signal_observed_steps > 0) for item in values
        ),
        "eval/collision_signal_episode_fraction": mean(
            float(item.collision_signal_positive_steps > 0) for item in values
        ),
        "eval/collision_signal_coverage_complete": float(
            all(
                item.steps > 0 and item.collision_signal_observed_steps == item.steps
                for item in values
            )
        ),
        "eval/crash_terminal_rate": mean(
            float(item.crash_terminal_reason is not None) for item in values
        ),
        "eval/reward": mean(item.reward for item in values),
    }


def aggregate_results(
    results: Iterable[EvaluationResult],
    *,
    time_buckets_s: tuple[float, ...] = DEFAULT_EVALUATION_TIME_BUCKETS_S,
) -> Mapping[str, float]:
    values = list(results)
    if not values:
        raise ValueError("An evaluation suite must contain at least one episode result")
    summary = _summarize(values)
    metrics = _finish_metrics(summary, time_buckets_s)
    metrics.update(_issued_metrics(summary))
    metrics.update(_outcome_metrics(summary))
    metrics.update(_step_metrics(summary))
    metrics["eval/throughput_fps"] = mean(item.throughput_fps for item in values)
    return metrics


def _step_weighted_mean(values: list[EvaluationResult], field: str, total_steps: int) -> float:
    if not total_steps:
        return 0.0
    return sum(float(getattr(item, field)) * item.steps for item in values) / total_steps
