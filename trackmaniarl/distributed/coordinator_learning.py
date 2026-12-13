"""Asynchronous coordinator learner loop."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter, sleep
from typing import TYPE_CHECKING, Any

from trackmaniarl.core.checkpoint_milestones import milestone_due
from trackmaniarl.core.replay.readiness import check_update_credit, replay_ready
from trackmaniarl.distributed.coordinator_metrics import check_actor_timeouts, emit_metrics_if_ready
from trackmaniarl.distributed.coordinator_policy import (
    can_update,
    drain_requested,
)
from trackmaniarl.distributed.coordinator_support import ROLLOUT_QUEUE_MAXSIZE, _BatchPrefetcher

if TYPE_CHECKING:
    from trackmaniarl.distributed.coordinator import Coordinator

logger = logging.getLogger("trackmaniarl.distributed.coordinator")


@dataclass(frozen=True, slots=True)
class _LearningLoop:
    coordinator: Coordinator
    prefetcher: _BatchPrefetcher


@dataclass(frozen=True, slots=True)
class _PreparedUpdate:
    metrics: Mapping[str, float]
    priorities: Any
    preparation_s: float
    wait_s: float
    learner_s: float


def learn(coordinator: Coordinator) -> None:
    loop = _LearningLoop(coordinator, _BatchPrefetcher(coordinator.run))
    try:
        _run_loop(loop)
        # No successful ACK may fall between the last empty-WAL check
        # and the final snapshot. Recheck once in-flight appends finish.
        close_admission(coordinator)
        if coordinator._evaluation_stop_reason is None:
            _run_loop(loop)
    finally:
        loop.prefetcher.close()
    if (
        coordinator.counters.transitions >= coordinator.run.spec.training.total_transitions
        and coordinator._evaluation_stop_reason is None
        and not coordinator._external_stop_requested()
    ):
        check_update_credit(
            coordinator.run,
            coordinator.counters.transitions,
            coordinator.counters.update_credit,
            updates=coordinator.counters.updates,
        )


def close_admission(coordinator: Coordinator) -> None:
    with coordinator._admission:
        coordinator._admission_closed = True
        coordinator._admission.wait_for(lambda: not coordinator._active_submissions)


def _run_loop(loop: _LearningLoop) -> None:
    while _learning_needed(loop):
        if not _learning_step(loop):
            break


def settle_recovery_credit(coordinator: Coordinator) -> None:
    """Apply strict updates owed before exposing the next durable row."""
    if not coordinator.run.spec.distributed.strict_update_budget:
        return
    if coordinator._evaluation_stop_reason is not None or coordinator.counters.update_credit < 1:
        return
    loop = _LearningLoop(coordinator, _BatchPrefetcher(coordinator.run))
    try:
        while coordinator.counters.update_credit >= 1.0 and replay_ready(
            coordinator.run, coordinator.counters.transitions
        ):
            if coordinator._external_stop_requested():
                raise InterruptedError("Stopped during strict journal replay")
            _perform_update(loop)
    finally:
        loop.prefetcher.close()


def _learning_needed(loop: _LearningLoop) -> bool:
    coordinator = loop.coordinator
    if coordinator._external_stop_requested():
        return False
    can_drain_credit = (
        coordinator._evaluation_stop_reason is None
        and coordinator.counters.update_credit >= 1.0
        and replay_ready(coordinator.run, coordinator.counters.transitions)
    )
    journal_pending = coordinator.journal.has_rows_after(
        coordinator.counters.journal_applied_frontier
    )
    stop = coordinator.external_stop
    awaiting_local_actor = (
        getattr(stop, "wait_for_actor_drain", False) is True
        and coordinator.counters.transitions >= coordinator.run.spec.training.total_transitions
        and not drain_requested(coordinator)
    )
    return (
        not coordinator._should_stop()
        or can_drain_credit
        or journal_pending
        or awaiting_local_actor
    )


def _learning_step(loop: _LearningLoop) -> bool:
    coordinator = loop.coordinator
    check_actor_timeouts(coordinator)
    coordinator._drain_rollouts(ROLLOUT_QUEUE_MAXSIZE)
    if coordinator._evaluation_stop_reason is not None:
        return False
    if ready_to_update(coordinator):
        _perform_update(loop)
    else:
        # A burst can end before the refresh deadline. Only this learner
        # thread may snapshot model weights, even when it has no credit.
        coordinator._publish_policy()
        sleep(0.005)
    return True


def ready_to_update(coordinator: Coordinator) -> bool:
    return (
        coordinator.counters.update_credit >= 1.0
        and replay_ready(coordinator.run, coordinator.counters.transitions)
        and can_update(coordinator)
    )


def _perform_update(loop: _LearningLoop) -> None:
    coordinator = loop.coordinator
    coordinator._checkpoint_safe = False
    update = _prepare_update(loop)
    if update.priorities is not None:
        coordinator.run.sampler.update_priorities(update.priorities)
    coordinator.counters.updates += 1
    coordinator.counters.update_credit -= 1.0
    coordinator._checkpoint_safe = True
    if coordinator.counters.update_credit < 1.0:
        coordinator._recovered_credit = False
    coordinator._metrics.add(_update_metrics(update))
    emit_metrics_if_ready(coordinator)
    if coordinator._recovering:
        return
    _log_progress(coordinator, coordinator.run.spec.training.total_transitions)
    _checkpoint_if_due(coordinator)
    coordinator._publish_policy()


def _prepare_update(loop: _LearningLoop) -> _PreparedUpdate:
    coordinator = loop.coordinator
    spec = coordinator.run.spec.training
    request = spec.batch_request(
        beta=spec.replay_beta(coordinator.counters.transitions),
        transition_count=coordinator.counters.transitions,
    )
    batch, preparation_s, wait_s = loop.prefetcher.next(request)
    started = perf_counter()
    result = coordinator.run.learner.update(batch)
    learner_s = perf_counter() - started
    metrics, priorities = result if isinstance(result, tuple) else (result, None)
    return _PreparedUpdate(metrics, priorities, preparation_s, wait_s, learner_s)


def _update_metrics(update: _PreparedUpdate) -> dict[str, float]:
    return {
        **update.metrics,
        "timing/replay_sample_s": update.preparation_s,
        "timing/replay_wait_s": update.wait_s,
        "timing/learner_update_s": update.learner_s,
    }


def _checkpoint_if_due(coordinator: Coordinator) -> None:
    training = coordinator.run.spec.training
    interval = training.checkpoint_interval_updates
    periodic = interval is not None and coordinator.counters.updates % interval == 0
    milestone = milestone_due(
        training.checkpoint_milestones,
        coordinator._last_checkpoint_transitions,
        coordinator.counters.transitions,
    )
    if not periodic and not milestone:
        return
    coordinator._checkpoints.append(coordinator._checkpoint())


def _log_progress(coordinator: Coordinator, total_transitions: int) -> None:
    since_last = coordinator.counters.updates - coordinator._last_progress_print
    if coordinator.counters.updates != 1 and since_last < 100:
        return
    coordinator._last_progress_print = coordinator.counters.updates
    logger.info(
        "Async training progress: transitions=%d/%d, updates=%d, replay=%d, credit=%.1f",
        coordinator.counters.transitions,
        total_transitions,
        coordinator.counters.updates,
        len(coordinator.run.replay_store),
        coordinator.counters.update_credit,
    )
