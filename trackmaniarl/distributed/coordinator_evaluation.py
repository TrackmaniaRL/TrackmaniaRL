from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from math import isclose, isfinite
from statistics import fmean, median, quantiles
from typing import TYPE_CHECKING, Any

from trackmaniarl.distributed.coordinator_history import log_history
from trackmaniarl.distributed.coordinator_leaders import candidate_from_stats
from trackmaniarl.distributed.trial_status import trial_status
from trackmaniarl.trackmania.diagnostics import aggregate_progress_bins

if TYPE_CHECKING:
    from trackmaniarl.distributed.coordinator import Coordinator

logger = logging.getLogger("trackmaniarl.distributed.coordinator")


@dataclass(frozen=True, slots=True)
class _EvaluationBatch:
    summaries: list[dict[str, Any]]
    time_buckets_s: tuple[float, ...]
    trials: int
    policy_version: int
    finished_times: list[float]
    failure_progress: list[float]


@dataclass(frozen=True, slots=True)
class _TimingBatch:
    summaries: list[dict[str, Any]]
    steps: list[int]
    total_steps: int


def _bucket_key(bucket: float) -> str:
    return f"sub_{bucket:g}"


def finish_evaluation_batch(coordinator: Coordinator, summaries: list[dict[str, Any]]) -> None:
    stats = _evaluation_batch_stats(summaries, coordinator._time_buckets)
    log_history(coordinator, "eval/summary", stats, coordinator.counters.journal_applied_frontier)
    _log_progress_bins(coordinator, stats)
    _log_evaluation_summary(coordinator, stats)
    candidate = candidate_from_stats(stats)
    coordinator._record_evaluation_stop(stats)
    coordinator._record_evaluation_leaders(candidate)


def recover_evaluation_stop(coordinator: Coordinator, summaries: list[dict[str, Any]]) -> None:
    """Reconstruct early stopping and backfill only missing local history."""
    stats = _evaluation_batch_stats(summaries, coordinator._time_buckets)
    log_history(coordinator, "eval/summary", stats, coordinator.counters.journal_applied_frontier)
    record_evaluation_stop(coordinator, stats)


def _log_progress_bins(coordinator: Coordinator, stats: Mapping[str, float]) -> None:
    progress_bins = _progress_bin_metrics(stats)
    if not progress_bins:
        return
    coordinator.run.logger.log(
        "eval/progress_bin", progress_bins, step=coordinator.counters.updates
    )


def _log_evaluation_summary(coordinator: Coordinator, stats: Mapping[str, float]) -> None:
    if not stats["race_clock_complete"]:
        logger.info(
            "Deterministic evaluation @update %d: %d/%d finished, race times unavailable, "
            "policy_version=%d",
            coordinator.counters.updates,
            int(stats["finished_trials"]),
            int(stats["trials"]),
            int(stats["policy_version"]),
        )
        return
    logger.info(
        "Deterministic evaluation @update %d: %d/%d finished, mean=%.2fs, "
        "best=%.2fs, policy_version=%d",
        coordinator.counters.updates,
        int(stats["finished_trials"]),
        int(stats["trials"]),
        stats["finish_time_mean_s"],
        stats["finish_time_best_s"],
        int(stats["policy_version"]),
    )


def record_evaluation_stop(coordinator: Coordinator, stats: Mapping[str, float]) -> None:
    target = _evaluation_stop_target(coordinator)
    if target is None:
        return
    required_finish_rate, maximum_median_s, required_batches = target
    finish_rate = stats["finish_rate"]
    median_s = stats["finish_time_median_s"]
    passed = stats.get("race_clock_complete") == 1.0 and stats.get("plan_complete", 1.0) == 1.0
    passed = passed and isfinite(finish_rate) and 0.0 < finish_rate <= 1.0
    passed = passed and finish_rate >= required_finish_rate
    passed = passed and isfinite(median_s) and 0.0 < median_s <= maximum_median_s
    coordinator._consecutive_evaluation_passes = (
        coordinator._consecutive_evaluation_passes + 1 if passed else 0
    )
    if coordinator._consecutive_evaluation_passes < required_batches:
        return
    _record_evaluation_stop(coordinator, stats)


def _evaluation_stop_target(coordinator: Coordinator) -> tuple[float, float, int] | None:
    training = coordinator.run.spec.training
    finish_rate = getattr(training, "evaluation_stop_min_finish_rate", None)
    median_s = getattr(training, "evaluation_stop_median_s", None)
    batches = getattr(training, "evaluation_stop_consecutive_batches", None)
    if finish_rate is None or median_s is None or batches is None:
        return None
    return float(finish_rate), float(median_s), int(batches)


def _record_evaluation_stop(coordinator: Coordinator, stats: Mapping[str, float]) -> None:
    coordinator._evaluation_stop_reason = (
        "evaluation target passed "
        f"{coordinator._consecutive_evaluation_passes} consecutive times: "
        f"finish_rate={stats['finish_rate']:.3f}, "
        f"median_finish_time_s={stats['finish_time_median_s']:.3f}"
    )
    if getattr(coordinator, "_recovering", False):
        return
    coordinator.run.logger.log(
        "train/early_stop",
        {
            "reason": coordinator._evaluation_stop_reason,
            "consecutive_passes": coordinator._consecutive_evaluation_passes,
            "finish_rate": stats["finish_rate"],
            "median_finish_time_s": stats["finish_time_median_s"],
        },
        step=coordinator.counters.updates,
    )
    logger.info("Stopping training: %s", coordinator._evaluation_stop_reason)


def _evaluation_batch_stats(
    summaries: list[dict[str, Any]], time_buckets_s: tuple[float, ...]
) -> dict[str, Any]:
    batch = _evaluation_batch(summaries, time_buckets_s)
    stats = {
        **_finish_stats(batch),
        **_availability_stats(batch),
        **_failure_stats(batch),
        **_progress_stats(batch),
        **_control_stats(batch),
        **_termination_stats(batch),
        **_evaluation_timing_stats(summaries),
    }
    stats.update(aggregate_progress_bins(_progress_bin_summary(item) for item in summaries))
    return stats


def _evaluation_batch(
    summaries: list[dict[str, Any]], time_buckets_s: tuple[float, ...]
) -> _EvaluationBatch:
    policy_version = _evaluation_policy_version(summaries)
    finished_times = sorted(
        float(item["finish_time_s"]) for item in summaries if bool(item["finished"])
    )
    failure_progress = [
        float(progress)
        for item in summaries
        if not item["finished"]
        and trial_status(item) == "completed"
        and isinstance(progress := item.get("progress_pct"), (int, float))
        and not isinstance(progress, bool)
        and 0 <= progress <= 100
    ]
    return _EvaluationBatch(
        summaries,
        time_buckets_s,
        len(summaries),
        policy_version,
        finished_times,
        failure_progress,
    )


def _evaluation_policy_version(summaries: list[dict[str, Any]]) -> int:
    if not summaries:
        raise ValueError("deterministic evaluation batch must not be empty")
    versions = {int(item["policy_version"]) for item in summaries}
    if len(versions) != 1:
        raise ValueError("deterministic evaluation batch mixed policy versions")
    return versions.pop()


def timed_race_finish(summary: Mapping[str, Any]) -> bool:
    """Keep fallback clocks and legacy results out of race-time gates."""
    clock = summary.get("race_time_s")
    return bool(
        summary.get("finished")
        and summary.get("finish_time_source") == "race_clock"
        and clock is not None
        and _positive_finite_number(clock)
        and isclose(float(clock), float(summary["finish_time_s"]))
    )


def _finish_stats(batch: _EvaluationBatch) -> dict[str, float | None]:
    times = batch.finished_times
    measured = [item["finish_time_s"] for item in batch.summaries if timed_race_finish(item)]
    complete = bool(times) and len(times) == len(measured)
    return {
        "trials": float(batch.trials),
        "finished_trials": float(len(times)),
        "finish_rate": len(times) / batch.trials,
        "race_clock_finishes": float(len(measured)),
        "race_clock_complete": float(complete),
        "finish_time_mean_s": fmean(times) if complete else None,
        "finish_time_median_s": median(times) if complete else None,
        "finish_time_best_s": times[0] if complete else None,
        **{
            f"{_bucket_key(bucket)}_rate": sum(time_s < bucket for time_s in measured)
            / batch.trials
            for bucket in batch.time_buckets_s
        },
        "policy_version": float(batch.policy_version),
    }


def _availability_stats(batch: _EvaluationBatch) -> dict[str, float | None]:
    statuses = [trial_status(item) for item in batch.summaries]
    valid = statuses.count("completed")
    skipped = statuses.count("not_started")
    started = batch.trials - skipped
    errors = sum(
        item.get("termination") == "telemetry_error" and trial_status(item) == "interrupted"
        for item in batch.summaries
    )
    return {
        "planned_trials": float(batch.trials),
        "started_trials": float(started),
        "not_started_trials": float(skipped),
        "interrupted_trials": float(statuses.count("interrupted")),
        "cancelled_trials": float(statuses.count("cancelled")),
        "valid_trials": float(valid),
        "plan_complete": float(valid == batch.trials),
        "environment_availability": valid / batch.trials,
        "finish_rate_valid": len(batch.finished_times) / valid if valid else None,
        "telemetry_error_rate_started": errors / started if started else None,
    }


def _progress_stats(batch: _EvaluationBatch) -> dict[str, float | None]:
    peaks = [
        float(p) for item in batch.summaries if (p := item.get("peak_progress_pct")) is not None
    ]
    departures = [
        float(p) for item in batch.summaries if (p := item.get("start/reached_one_pct")) is not None
    ]
    times = [
        float(t)
        for item in batch.summaries
        if (t := item.get("start/first_progress_s")) is not None
    ]
    return {
        "peak_progress_trials": float(len(peaks)),
        "peak_progress_median_pct": median(peaks) if peaks else None,
        "peak_progress_p90_pct": quantiles(peaks, n=10, method="inclusive")[-1]
        if len(peaks) > 1
        else next(iter(peaks), None),
        "start_progress_trials": float(len(departures)),
        "start_reached_one_pct_rate": fmean(departures) if departures else None,
        "first_progress_timed_trials": float(len(times)),
        "first_progress_median_s": median(times) if times else None,
    }


def _failure_stats(batch: _EvaluationBatch) -> dict[str, float | None]:
    progress = batch.failure_progress
    return {
        "failure_progress_trials": float(len(progress)),
        "failure_progress_mean_pct": fmean(progress) if progress else None,
        "failure_progress_median_pct": median(progress) if progress else None,
        "failure_progress_best_pct": max(progress) if progress else None,
    }


def _control_stats(batch: _EvaluationBatch) -> dict[str, Any]:
    return {**_driving_stats(batch), **_value_stats(batch)}


def _driving_stats(batch: _EvaluationBatch) -> dict[str, float | None]:
    summaries = batch.summaries
    detected = _collision_rate(batch, "collision/detected_count", "collision/signal_observed_steps")
    return {
        # Keep the historical penalty rate separate from raw sensor detections.
        "collision_rate": _collision_rate(
            batch, "collision/count", "collision/penalty_observed_steps"
        ),
        "collision_detected_rate": detected,
        "collision_signal_coverage_complete": float(detected is not None),
        "collision_signal_observed_steps": sum(
            float(count)
            for item in summaries
            if (count := item.get("collision/signal_observed_steps")) is not None
            and _nonnegative_integer(count)
        ),
        "control_brake_fraction_mean": _summary_mean(summaries, "control/brake_fraction"),
        "control_brake_tap_fraction_mean": _summary_mean(summaries, "control/brake_tap_fraction"),
        "control_gas_fraction_mean": _summary_mean(summaries, "control/gas_fraction"),
        "control_steer_abs_mean": _summary_mean(summaries, "control/steer_abs_mean"),
        "control_pedal_overlap_gt_025_fraction_mean": _summary_mean(
            summaries, "control/pedal_overlap_gt_025_fraction"
        ),
        "control_pedal_coverage_mean": _summary_mean(summaries, "control/pedal_coverage"),
    }


def _collision_rate(batch: _EvaluationBatch, count_key: str, observed_key: str) -> float | None:
    """Only fully measured trials can establish that a lap was collision-free."""
    collisions = 0
    for item in batch.summaries:
        steps = item.get("steps")
        observed = item.get(observed_key)
        count = item.get(count_key)
        if not (
            _positive_integer(steps)
            and _nonnegative_integer(observed)
            and observed == steps
            and count is not None
            and _nonnegative_integer(count)
            and count <= steps
        ):
            return None
        collisions += int(count > 0)
    return collisions / batch.trials


def _summary_mean(summaries: list[dict[str, Any]], metric: str) -> float | None:
    values = [float(value) for item in summaries if (value := item.get(metric)) is not None]
    return fmean(values) if values else None


def _value_stats(batch: _EvaluationBatch) -> dict[str, float | None]:
    margin, count = _measured_summary_mean(
        batch.summaries, "q_margin/start_mean", "q_margin/start_sample_count"
    )
    entropy, entropy_count = _measured_summary_mean(
        batch.summaries, "policy/behavior_entropy_nats_mean", "policy/behavior_entropy_sample_count"
    )
    return {
        "projected_velocity_ratio_mean": fmean(
            float(item.get("velocity/ratio_mean", 0.0)) for item in batch.summaries
        ),
        "q_margin_start_mean": margin,
        "q_margin_start_sample_count": count,
        "policy/behavior_entropy_nats_mean": entropy,
        "policy/behavior_entropy_sample_count": entropy_count,
    }


def _measured_summary_mean(
    summaries: list[dict[str, Any]], metric: str, count_metric: str
) -> tuple[float | None, float]:
    observed = [
        (float(value), float(item.get(count_metric, 1.0)))
        for item in summaries
        if (value := item.get(metric)) is not None
    ]
    count = sum(samples for _, samples in observed)
    return (sum(value * samples for value, samples in observed) / count if count else None), count


def _termination_stats(batch: _EvaluationBatch) -> dict[str, float]:
    summaries = batch.summaries
    return {
        "off_track_rate": sum(
            int(str(item.get("termination", "")) == "off_track") for item in summaries
        )
        / batch.trials,
        "telemetry_error_rate": sum(
            int(str(item.get("termination", "")) == "telemetry_error") for item in summaries
        )
        / batch.trials,
    }


def _evaluation_timing_stats(summaries: list[dict[str, Any]]) -> dict[str, float]:
    steps = [int(item.get("steps", 0)) for item in summaries]
    batch = _TimingBatch(summaries, steps, sum(steps))
    return {**_control_timing_stats(batch), **_skipped_frame_stats(batch)}


def _control_timing_stats(batch: _TimingBatch) -> dict[str, float]:
    summaries = batch.summaries
    return {
        "action_latency_ms": _weighted_mean(batch, "timing/policy_inference_ms_mean"),
        "controller_apply_ms": _weighted_mean(batch, "controller_apply_ms_mean"),
        "telemetry_wait_ms": _weighted_mean(batch, "telemetry_wait_ms_mean"),
        "step_race_time_ms_p99": _maximum_metric(summaries, "timing/step_race_ms_p99"),
        "step_race_time_ms_max": _maximum_metric(summaries, "timing/step_race_ms_max"),
        "step_race_time_measurement_count": _step_race_time_measurement_count(summaries),
        "step_race_time_expected_measurement_count": float(batch.total_steps),
        "step_race_time_measurements_valid": float(_step_race_time_measurements_valid(summaries)),
    }


def _step_race_time_measurements_valid(summaries: list[dict[str, Any]]) -> bool:
    return all(_summary_step_race_time_measurements_valid(summary) for summary in summaries)


def _summary_step_race_time_measurements_valid(summary: Mapping[str, Any]) -> bool:
    steps = summary.get("steps")
    count = summary.get("timing/step_race_measurement_count")
    return (
        _positive_integer(steps)
        and _nonnegative_integer(count)
        and count == steps
        and _binary_true(summary.get("timing/step_race_measurements_valid"))
        and _positive_finite_number(summary.get("timing/step_race_ms_max"))
    )


def _step_race_time_measurement_count(summaries: list[dict[str, Any]]) -> float:
    return sum(
        float(value)
        for summary in summaries
        if (value := summary.get("timing/step_race_measurement_count")) is not None
        and _nonnegative_integer(value)
    )


def _positive_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (float, int))
        and isfinite(float(value))
        and float(value) > 0.0
    )


def _positive_integer(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


def _nonnegative_integer(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (float, int))
        and isfinite(float(value))
        and float(value).is_integer()
        and float(value) >= 0.0
    )


def _binary_true(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return isinstance(value, (float, int)) and isfinite(float(value)) and float(value) == 1.0


def _skipped_frame_stats(batch: _TimingBatch) -> dict[str, float]:
    summaries = batch.summaries
    skipped_total = sum(
        float(item.get("telemetry_skipped_frames_total", 0.0)) for item in summaries
    )
    return {
        "telemetry_skipped_frames_total": skipped_total,
        "telemetry_skipped_frames_mean": skipped_total / batch.total_steps
        if batch.total_steps
        else 0.0,
        "telemetry_skipped_frames_max": _maximum_metric(summaries, "telemetry_skipped_frames_max"),
        "telemetry_steps_with_skipped_frames_fraction": _weighted_mean(
            batch, "telemetry_steps_with_skipped_frames_fraction"
        ),
    }


def _maximum_metric(summaries: list[dict[str, Any]], key: str) -> float:
    return max(float(item.get(key, 0.0)) for item in summaries)


def _weighted_mean(batch: _TimingBatch, key: str) -> float:
    if batch.total_steps == 0:
        return 0.0
    weighted = sum(
        float(item.get(key, 0.0)) * count
        for item, count in zip(batch.summaries, batch.steps, strict=True)
    )
    return weighted / batch.total_steps


def _progress_bin_summary(summary: Mapping[str, Any]) -> dict[str, dict[str, float | None]]:
    bins: dict[str, dict[str, float | None]] = {}
    for key, value in summary.items():
        prefix, separator, suffix = key.partition("progress_bin/")
        if prefix or not separator:
            continue
        name, metric_separator, metric = suffix.partition("/")
        if not metric_separator:
            continue
        bins.setdefault(name, {})[metric] = None if value is None else float(value)
    return bins


def _progress_bin_metrics(summary: Mapping[str, Any]) -> dict[str, float | None]:
    return {
        key.removeprefix("progress_bin/"): None if value is None else float(value)
        for key, value in summary.items()
        if key.startswith("progress_bin/")
    }
