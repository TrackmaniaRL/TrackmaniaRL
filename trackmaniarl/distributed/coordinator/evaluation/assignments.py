from __future__ import annotations

import logging
from collections.abc import Mapping
from math import isfinite
from typing import TYPE_CHECKING, Any

from trackmaniarl.distributed.coordinator.evaluation.leaders import candidate_from_stats
from trackmaniarl.distributed.coordinator.history import log_history
from trackmaniarl.distributed.trial_status import trial_status
from trackmaniarl.trackmania.metrics.evaluation import (
    aggregate_driving_metrics,
    progress_bin_metrics,
)
from trackmaniarl.trackmania.metrics.evaluation import timed_race_finish as timed_race_finish

if TYPE_CHECKING:
    from trackmaniarl.distributed.coordinator.service import Coordinator

logger = logging.getLogger("trackmaniarl.distributed.coordinator")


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
    progress_bins = progress_bin_metrics(stats)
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
    version = _evaluation_policy_version(summaries)
    statuses = [trial_status(item) for item in summaries]
    return {
        "policy_version": float(version),
        **_value_stats(summaries),
        **aggregate_driving_metrics(summaries, statuses, time_buckets_s),
    }


def _evaluation_policy_version(summaries: list[dict[str, Any]]) -> int:
    if not summaries:
        raise ValueError("deterministic evaluation batch must not be empty")
    versions = {int(item["policy_version"]) for item in summaries}
    if len(versions) != 1:
        raise ValueError("deterministic evaluation batch mixed policy versions")
    return versions.pop()


def _value_stats(summaries: list[dict[str, Any]]) -> dict[str, float | None]:
    margin, count = _measured_summary_mean(
        summaries, "q_margin/start_mean", "q_margin/start_sample_count"
    )
    entropy, entropy_count = _measured_summary_mean(
        summaries, "policy/behavior_entropy_nats_mean", "policy/behavior_entropy_sample_count"
    )
    return {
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
