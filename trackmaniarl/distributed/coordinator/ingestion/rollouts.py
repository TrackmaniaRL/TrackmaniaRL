from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from queue import Empty
from time import monotonic
from typing import TYPE_CHECKING, Any

from trackmaniarl.core.training.support import update_credit
from trackmaniarl.distributed.coordinator.evaluation import leaders
from trackmaniarl.distributed.coordinator.evaluation.assignments import (
    _evaluation_batch_stats,
    recover_evaluation_stop,
)
from trackmaniarl.distributed.coordinator.history import RecoveryHistory, log_history
from trackmaniarl.distributed.coordinator.ingestion import episodes as coordinator_episode_ingest
from trackmaniarl.distributed.coordinator.ingestion.validation import (
    _evaluation_admission_error,
    _validate_submit_payload,
)
from trackmaniarl.distributed.coordinator.learning import has_ready_credit, settle_recovery_credit
from trackmaniarl.distributed.coordinator.support import snapshot_value
from trackmaniarl.distributed.protocol import transition_from_wire
from trackmaniarl.distributed.trial_status import trial_status
from trackmaniarl.trackmania.metrics.evaluation import (
    bucket_key,
    progress_bin_metrics,
    timed_race_finish,
)

if TYPE_CHECKING:
    from trackmaniarl.distributed.coordinator.service import Coordinator

logger = logging.getLogger("trackmaniarl.distributed.coordinator")


@dataclass(frozen=True, slots=True)
class _IngestBatch:
    coordinator: Coordinator
    value: Mapping[str, Any]
    row_id: int
    transitions: list[Any]
    now: float
    ingest_fps: float


@dataclass(frozen=True, slots=True)
class _EvaluationSummary:
    coordinator: Coordinator
    summary: Mapping[str, Any]
    finished: bool


def log_wal_error(coordinator: Coordinator, operation: str, exc: BaseException) -> None:
    coordinator.run.logger.log(
        "distributed/wal_error",
        {
            "operation": operation,
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "journal_path": str(coordinator.journal.path),
            "journal_applied_frontier": coordinator.counters.journal_applied_frontier,
        },
        step=coordinator.counters.updates,
    )


def journal_rows(
    coordinator: Coordinator, watermark: int, operation: str
) -> Iterator[tuple[int, bytes]]:
    try:
        yield from coordinator.journal.rows_after(watermark)
    except Exception as exc:
        coordinator._log_wal_error(operation, exc)
        raise


def decode_journal_payload(
    coordinator: Coordinator, payload: bytes, operation: str
) -> Mapping[str, Any]:
    try:
        value = coordinator.codec.decode(payload)
        if not isinstance(value, Mapping):
            raise ValueError("journal chunk must decode to a mapping")
    except Exception as exc:
        coordinator._log_wal_error(operation, exc)
        raise
    return value


def validate_journal_payload(
    coordinator: Coordinator, value: Mapping[str, Any], operation: str
) -> None:
    try:
        _validate_submit_payload(
            value, coordinator.codec, pipeline=getattr(coordinator.run, "feature_pipeline", None)
        )
    except Exception as exc:
        coordinator._log_wal_error(operation, exc)
        raise


def ingest(coordinator: Coordinator, value: Mapping[str, Any], row_id: int) -> None:
    admission_error = _evaluation_admission_error(coordinator.run.spec, value["evaluations"])
    if admission_error is not None:
        raise ValueError(f"journal contains unadmitted evaluation: {admission_error}")
    if row_id <= coordinator.counters.journal_applied_frontier:
        raise ValueError("journal rows must be ingested in strictly increasing order")
    evaluations = [dict(summary) for summary in value["evaluations"]]
    if evaluations and evaluations[0].get("evaluation_assignment_id"):
        accepted = coordinator.journal.evaluation_row_accepted(row_id)
        if accepted is None:
            if coordinator.run.spec.evaluation is not None:
                raise ValueError(
                    "journal evaluation lacks a persisted admission verdict; "
                    "cannot recover configured evaluation suite"
                )
            accepted = coordinator.journal.is_canonical_evaluation(
                str(value["actor_id"]), str(evaluations[0]["evaluation_assignment_id"]), row_id
            )
        if not accepted:
            evaluations = []
    batch = _ingest_batch(coordinator, value, row_id)
    before = coordinator.counters.transitions
    coordinator._checkpoint_safe = False
    _append_transitions(batch)
    _credit_updates(coordinator, before)
    _record_actor_sequence(coordinator, value)
    coordinator_episode_ingest.ingest_episode_summaries(coordinator, value, row_id)
    if evaluations and value["evaluation_snapshot"]:
        evidence = coordinator.codec.encode(
            {"summaries": evaluations, "snapshot": value["evaluation_snapshot"]}
        )
        coordinator.journal.stage_evaluation_promotion(row_id, evidence)
    _ingest_evaluation_snapshot(coordinator, value, evaluations)
    _ingest_evaluation_summaries(batch, evaluations)
    coordinator.counters.journal_applied_frontier = row_id
    _finish_ingest(batch, evaluations)
    coordinator._checkpoint_safe = True


def _ingest_batch(coordinator: Coordinator, value: Mapping[str, Any], row_id: int) -> _IngestBatch:
    transitions = [transition_from_wire(item) for item in value["transitions"]]
    now = monotonic()
    elapsed = max(now - coordinator._last_ingest_at, 1e-6)
    ingest_fps = len(transitions) / elapsed
    coordinator._last_ingest_at = now
    return _IngestBatch(coordinator, value, row_id, transitions, now, ingest_fps)


def _append_transitions(batch: _IngestBatch) -> None:
    pipeline = getattr(batch.coordinator.run, "feature_pipeline", None)
    prepared = [
        replace(row, info=replay_info_for_transition(row.info, pipeline=pipeline))
        for row in batch.transitions
    ]
    if prepared:
        batch.coordinator._replay_admission.append(batch.coordinator.run.replay_store, prepared)
    batch.coordinator.counters.transitions += len(batch.transitions)


def _credit_updates(coordinator: Coordinator, before: int) -> None:
    counters = coordinator.counters
    counters.update_credit = update_credit(
        coordinator.run.spec, counters.update_credit, range(before, counters.transitions)
    )


def _record_actor_sequence(coordinator: Coordinator, value: Mapping[str, Any]) -> None:
    session_id = str(value["session_id"])
    coordinator.counters.actor_sequences[session_id] = max(
        coordinator.counters.actor_sequences.get(session_id, -1),
        int(value["sequence"]),
    )


def _finish_ingest(batch: _IngestBatch, evaluations: list[dict[str, Any]]) -> None:
    coordinator = batch.coordinator
    if evaluations:
        if coordinator._recovering:
            recover_evaluation_stop(coordinator, evaluations)
        else:
            coordinator._finish_evaluation_batch(evaluations)
            # A subsequent full checkpoint may retire this row only after all
            # eligible leader checkpoints are durable.
            if batch.value["evaluation_snapshot"]:
                coordinator._checkpoint_writer.wait()
                coordinator.journal.complete_evaluation_promotion(batch.row_id)
    if not coordinator._recovering:
        _log_ingest(batch)


def _ingest_evaluation_snapshot(
    coordinator: Coordinator,
    value: Mapping[str, Any],
    evaluations: list[dict[str, Any]],
) -> None:
    evaluation_snapshot = value["evaluation_snapshot"]
    if not evaluations or not evaluation_snapshot:
        return
    if not isinstance(evaluation_snapshot, bytes):
        raise ValueError("evaluation snapshot must be bytes")
    policy_state = coordinator.codec.decode(evaluation_snapshot)
    if not isinstance(policy_state, Mapping):
        raise ValueError("evaluation snapshot must decode to a mapping")
    versions = {int(summary["policy_version"]) for summary in evaluations}
    if len(versions) != 1:
        raise ValueError("evaluation snapshot cannot cover mixed policy versions")
    with coordinator._lock:
        coordinator._evaluation_policy_states[versions.pop()] = snapshot_value(policy_state)


def _ingest_evaluation_summaries(batch: _IngestBatch, evaluations: list[dict[str, Any]]) -> None:
    for position, summary in enumerate(evaluations):
        _ingest_evaluation_summary(batch, {**summary, "journal_position": position})


def _ingest_evaluation_summary(batch: _IngestBatch, summary: dict[str, Any]) -> None:
    coordinator, value, row_id = batch.coordinator, batch.value, batch.row_id
    coordinator.counters.evaluations += 1
    finished = bool(summary["finished"])
    coordinator.counters.evaluation_finishes += int(finished)
    bucket_metrics = _evaluation_bucket_metrics(_EvaluationSummary(coordinator, summary, finished))
    payload = {
        **summary,
        "trial_status": trial_status(summary),
        "finish_time_s": summary["finish_time_s"] if finished else None,
        "index": coordinator.counters.evaluations,
        "finish_rate": coordinator.counters.evaluation_finishes / coordinator.counters.evaluations,
        **bucket_metrics,
        "actor_id": value["actor_id"],
        **_episode_provenance(coordinator, value, phase="evaluation"),
    }
    log_history(coordinator, "eval/episode", payload, row_id)


def _evaluation_bucket_metrics(evaluation: _EvaluationSummary) -> dict[str, float]:
    coordinator = evaluation.coordinator
    metrics: dict[str, float] = {}
    finish_time_s = float(evaluation.summary["finish_time_s"])
    for bucket in coordinator._time_buckets:
        key = bucket_key(bucket)
        hit = (
            evaluation.finished and timed_race_finish(evaluation.summary) and finish_time_s < bucket
        )
        count = coordinator.counters.evaluation_bucket_finishes.get(key, 0) + int(hit)
        coordinator.counters.evaluation_bucket_finishes[key] = count
        metrics[key] = float(hit)
        metrics[f"{key}_rate"] = count / coordinator.counters.evaluations
    return metrics


def _log_ingest(batch: _IngestBatch) -> None:
    coordinator = batch.coordinator
    coordinator.run.logger.log(
        "distributed/ingest",
        _ingest_payload(batch),
        step=coordinator.counters.updates,
    )


def _ingest_payload(batch: _IngestBatch) -> dict[str, Any]:
    coordinator = batch.coordinator
    trainable = coordinator.counters.transitions - coordinator.run.spec.training.warmup_transitions
    return {
        "actor_id": batch.value["actor_id"],
        "chunk_transitions": len(batch.transitions),
        "transitions": coordinator.counters.transitions,
        "replay_size": len(coordinator.run.replay_store),
        "ingest_fps": batch.ingest_fps,
        "policy_lag_updates": max(
            0, coordinator.counters.updates - int(batch.value["policy_version"])
        ),
        "utd": coordinator.counters.updates / max(1, trainable),
        "update_credit": coordinator.counters.update_credit,
        "queue_delay_s": max(0.0, batch.now - float(batch.value.get("_enqueued_at", batch.now))),
        "rollout_queue_depth": coordinator._rollouts.qsize(),
    }


def replay_info_for_transition(
    info: Mapping[str, Any], *, pipeline: object | None = None
) -> dict[str, Any]:
    replay_info: dict[str, Any] = {}
    # SD-SAC's behavior entropy is part of its learning target, rather than
    # episode diagnostics that can be discarded to keep replay compact.
    entropy_key = "_trackmaniarl_behavior_entropy"
    if entropy_key in info:
        replay_info[entropy_key] = float(info[entropy_key])
    if "is_demo" in info:
        replay_info["is_demo"] = bool(info["is_demo"])
    if "sampling/projected_lap_time_s" in info:
        replay_info["sampling/projected_lap_time_s"] = float(info["sampling/projected_lap_time_s"])
    extend = getattr(pipeline, "replay_info", None)
    if callable(extend):
        extra = extend(info)
        if not isinstance(extra, Mapping):
            raise TypeError("pipeline replay_info must return a mapping")
        if replay_info.keys() & extra.keys():
            raise ValueError("pipeline replay_info cannot replace standard replay fields")
        replay_info.update(snapshot_value(extra))
    return replay_info


def log_episode(
    coordinator: Coordinator, value: Mapping[str, Any], summary: Mapping[str, Any]
) -> None:
    payload = _episode_payload(coordinator, value, summary)
    log_history(coordinator, "train/episode", payload, summary["journal_row_id"])
    if coordinator._recovering:
        return
    progress_bins = progress_bin_metrics(summary)
    if progress_bins:
        coordinator.run.logger.log(
            "train/progress_bin", progress_bins, step=coordinator.counters.updates
        )
    logger.info(_EPISODE_LOG_FORMAT, _episode_log_fields(coordinator, value, summary))


def _episode_payload(
    coordinator: Coordinator, value: Mapping[str, Any], summary: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        **summary,
        "finish_time_s": summary["finish_time_s"] if summary["finished"] else None,
        "index": coordinator.counters.episodes,
        "finish_count": coordinator.counters.finishes,
        **coordinator.counters.recent_finish_metrics(),
        "finish_rate": coordinator.counters.finishes / coordinator.counters.episodes,
        "best_finish_time_s": coordinator.counters.best_finish_time_s,
        "actor_id": value["actor_id"],
        "replay_size": len(coordinator.run.replay_store),
        **_episode_provenance(coordinator, value, phase="training"),
    }


def _episode_provenance(
    coordinator: Coordinator, value: Mapping[str, Any], *, phase: str
) -> dict[str, Any]:
    """Record the coordinator's exact count after the entire chunk is ingested.

    This is an ingestion snapshot, not the global transition count at which
    the actor finished its episode: chunks and actors can arrive asynchronously.
    """
    return {
        "phase": phase,
        "metric_segment_id": coordinator._metric_segment_id,
        "actor_session_id": value["session_id"],
        "actor_chunk_sequence": value["sequence"],
        "accepted_transitions_at_ingest": coordinator.counters.transitions,
        "accepted_transitions_semantics": "after_entire_submitted_chunk",
    }


def _episode_log_fields(
    coordinator: Coordinator, value: Mapping[str, Any], summary: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        **summary,
        "actor_id": value["actor_id"],
        "episode_index": coordinator.counters.episodes,
        "policy_version": summary["policy_version"],
        "exploration_epsilon": _measurement_label(
            summary.get("exploration_epsilon"),
            "unused" if summary.get("exploration_epsilon_used") is False else "unknown",
        ),
        "q_margin/start_mean": _measurement_label(summary.get("q_margin/start_mean")),
        "q_margin/min": _measurement_label(summary.get("q_margin/min")),
    }


def _measurement_label(value: Any, missing: str = "unknown") -> str:
    return missing if value is None else f"{float(value):.3f}"


def drain_rollouts(coordinator: Coordinator, limit: int) -> None:
    _drain_wakeups(coordinator, limit)
    _drain_journal_rows(coordinator, limit)


def _drain_wakeups(coordinator: Coordinator, limit: int) -> None:
    for _ in range(limit):
        try:
            wake = coordinator._rollouts.get_nowait()
        except Empty:
            break
        _remember_wakeup(coordinator, wake)
        coordinator._rollouts.task_done()


def _remember_wakeup(coordinator: Coordinator, wake: tuple[int, float]) -> None:
    if wake[0] > coordinator.counters.journal_applied_frontier:
        coordinator._journal_enqueued_at[wake[0]] = float(wake[1])


def _drain_journal_rows(coordinator: Coordinator, limit: int) -> None:
    if _strict_learner_has_work(coordinator):
        return
    frontier = coordinator.counters.journal_applied_frontier
    rows = coordinator._journal_rows(frontier, "drain")
    for applied, (row_id, payload) in enumerate(rows, start=1):
        value = coordinator._decode_journal_payload(payload, "drain_decode")
        materialized = _materialized_ingest(coordinator, row_id, value)
        coordinator._ingest(materialized, row_id)
        if applied >= limit or _strict_learner_has_work(coordinator):
            return


def _strict_learner_has_work(coordinator: Coordinator) -> bool:
    """Keep a burst of durable rollouts from starving already owed updates.

    Wakeups are still drained before this check, so submitters can finish and
    heartbeats stay live. Rows remain in the WAL until credit is consumed;
    neither accepted transitions nor update credit are discarded.
    """
    if coordinator.run.spec.distributed.strict_update_budget is not True:
        return False
    if coordinator._evaluation_stop_reason is not None:
        return False
    # Even a row arriving just after this check must wait for the same
    # updates that recovery would perform before ingesting it.
    return has_ready_credit(coordinator)


def _materialized_ingest(
    coordinator: Coordinator, row_id: int, value: Mapping[str, Any]
) -> dict[str, Any]:
    materialized = dict(value)
    queued_at = coordinator._journal_enqueued_at.pop(row_id, None)
    if queued_at is not None:
        materialized["_enqueued_at"] = queued_at
    return materialized


def recover_journal(coordinator: Coordinator, watermark: int) -> None:
    coordinator._recovering = True
    try:
        coordinator._recovery_history = RecoveryHistory(coordinator)
        recovered_rows, recovered_transitions = _recover_rows(coordinator, watermark)
        _recover_pending_promotions(coordinator)
    finally:
        coordinator._recovery_history = None
        coordinator._recovering = False
    coordinator._recovered_credit = bool(
        coordinator.run.spec.distributed.strict_update_budget
        and coordinator.counters.update_credit >= 1
    )
    if recovered_rows:
        _log_recovery(coordinator, watermark, (recovered_rows, recovered_transitions))


def _recover_pending_promotions(coordinator: Coordinator) -> None:
    """Finish interrupted promotions, including when a leader checkpoint advanced frontier."""
    for row_id, encoded in coordinator.journal.pending_evaluation_promotions():
        evidence = coordinator.codec.decode(encoded)
        if not isinstance(evidence, Mapping):
            raise ValueError("invalid pending evaluation promotion")
        summaries = evidence.get("summaries")
        snapshot = evidence.get("snapshot")
        if not isinstance(summaries, list) or not summaries or not isinstance(snapshot, bytes):
            raise ValueError("invalid pending evaluation promotion evidence")
        admission_error = _evaluation_admission_error(coordinator.run.spec, summaries)
        if admission_error is not None:
            raise ValueError(f"pending promotion contains unadmitted evaluation: {admission_error}")
        if (
            coordinator.run.spec.evaluation is not None
            and coordinator.journal.evaluation_row_accepted(row_id) is not True
        ):
            raise ValueError("pending promotion lacks a persisted accepted admission verdict")
        _ingest_evaluation_snapshot(coordinator, {"evaluation_snapshot": snapshot}, summaries)
        stats = _evaluation_batch_stats(summaries, coordinator._time_buckets)
        candidate = leaders.candidate_from_stats(stats)
        leaders.record_evaluation_leaders(coordinator, candidate, allow_recovery=True)
        coordinator._checkpoint_writer.wait()
        coordinator.journal.complete_evaluation_promotion(row_id)


def _recover_rows(coordinator: Coordinator, watermark: int) -> tuple[int, int]:
    rows = 0
    transitions = 0
    for row_id, payload in coordinator._journal_rows(watermark, "recovery"):
        settle_recovery_credit(coordinator)
        try:
            value = coordinator._decode_journal_payload(payload, "recovery_decode")
            validate_journal_payload(coordinator, value, "recovery_validation")
            coordinator._ingest(value, row_id)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError(
                f"Cannot replay journal {coordinator.journal.identity} row {row_id}: {exc}. "
                "No row was skipped. Preserve the journal and restore from a consistent copy."
            ) from exc
        rows += 1
        transitions += len(value["transitions"])
    return rows, transitions


def _log_recovery(coordinator: Coordinator, watermark: int, recovered: tuple[int, int]) -> None:
    payload = {
        "rows": recovered[0],
        "recovered_transitions": recovered[1],
        "total_transitions": coordinator.counters.transitions,
        "metric_segment_id": coordinator._metric_segment_id,
        "from_frontier": watermark,
        "to_frontier": coordinator.counters.journal_applied_frontier,
    }
    coordinator.run.logger.log(
        "distributed/wal_recovery", payload, step=coordinator.counters.updates
    )


_EPISODE_LOG_FORMAT = (
    "Actor %(actor_id)s episode %(episode_index)d: progress=%(progress_pct).1f%%, "
    "return=%(return).3f, reward(time=%(reward/time).3f, pace=%(reward/pace).3f, "
    "pbrs=%(reward/pbrs).3f, progress=%(reward/progress).3f, "
    "projected_velocity=%(reward/projected_velocity).3f, "
    "projected_speed=%(reward/projected_speed).3f, steering_delta=%(reward/steering_delta).3f, "
    "collision=%(reward/collision).3f (%(collision/count)d/%(collision/detected_count)d), "
    "terminal=%(reward/terminal).3f, "
    "time_attack_terminal=%(reward/time_attack_terminal).3f), "
    "velocity_ratio(mean=%(velocity/ratio_mean).3f, "
    "max=%(velocity/ratio_max).3f), steps=%(steps)d, race=%(race_time_s).2fs, "
    "epsilon=%(exploration_epsilon)s, policy=%(policy_version)d, "
    "q_margin(start=%(q_margin/start_mean)s, min=%(q_margin/min)s), "
    "termination=%(termination)s"
)
