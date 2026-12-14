from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from trackmaniarl.core.checkpoints.milestones import milestone_due
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.replay.readiness import validate_replay
from trackmaniarl.core.runtime.resolution import prepare_run, record_run_attempt, resolve_run
from trackmaniarl.core.training.support import TrainingResult
from trackmaniarl.distributed.coordinator.learning import close_admission
from trackmaniarl.distributed.coordinator.metrics import emit_metrics_if_ready
from trackmaniarl.distributed.coordinator.policy import PolicyPublicationMode, log_execution
from trackmaniarl.distributed.coordinator.types import (
    CoordinatorConfig,
    LearnerProcessRequest,
    ReplayRestoreMode,
)
from trackmaniarl.distributed.protocol import run_fingerprint

if TYPE_CHECKING:
    from trackmaniarl.distributed.coordinator.service import Coordinator

logger = logging.getLogger("trackmaniarl.distributed.coordinator")


def run_forever(coordinator: Coordinator) -> TrainingResult:
    try:
        return _run_forever(coordinator)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        coordinator._log_run_failure("distributed_training", exc)
        raise
    finally:
        coordinator._close_runtime()


def _run_forever(coordinator: Coordinator) -> TrainingResult:
    coordinator._prepare_training()
    _restore_or_validate_run(coordinator)
    coordinator._import_demonstrations()
    validate_replay(coordinator.run, coordinator.counters.transitions, asynchronous=True)
    if coordinator.resume_checkpoint is None or coordinator.demo_paths:
        coordinator._offline_pretrain()
    # This is the WAL recovery baseline, independent of optional final saves.
    # Even the first update can be interrupted after an actor receives an ACK.
    if (
        coordinator.resume_checkpoint is None
        or coordinator.restore_mode is ReplayRestoreMode.LEARNER_ONLY
    ):
        coordinator._checkpoints.append(coordinator._checkpoint())
        coordinator._checkpoint_writer.wait()
    coordinator._publish_policy(PolicyPublicationMode.FORCED)
    coordinator._start_server()
    if coordinator._local_bound_port is not None:
        coordinator._local_bound_port.value = coordinator.bound_port
    _log_runtime_ready(coordinator)
    try:
        return _run_learning(coordinator)
    except KeyboardInterrupt:
        _save_interrupted_checkpoint(coordinator)
        raise


def _restore_or_validate_run(coordinator: Coordinator) -> None:
    if coordinator.resume_checkpoint is not None:
        _restore_checkpoint(coordinator)
        return
    if coordinator.journal.has_history():
        raise RuntimeError(
            f"run_id {coordinator.run.spec.run_id!r} has prior rollout data in "
            f"{coordinator.journal.path}; resume with --checkpoint or choose a new run_id"
        )


def _restore_checkpoint(coordinator: Coordinator) -> None:
    path = coordinator.resume_checkpoint
    if path is None:
        raise RuntimeError("checkpoint restore requested without a checkpoint path")
    logger.info("Restoring checkpoint: %s", path)
    coordinator.restore_checkpoint(path, coordinator.restore_mode)
    restored = "learner state only; replay and runtime counters reset"
    if coordinator.restore_mode is ReplayRestoreMode.FULL:
        restored = "full state"
    logger.info(
        "Checkpoint restored (%s): transitions=%d, updates=%d",
        restored,
        coordinator.counters.transitions,
        coordinator.counters.updates,
    )


def _log_runtime_ready(coordinator: Coordinator) -> None:
    logger.info(
        "Async learner ready (pid=%d): run_id=%s, gRPC bind=%s, target_transitions=%d",
        os.getpid(),
        coordinator.run.spec.run_id,
        f"{coordinator.bind.rsplit(':', 1)[0]}:{coordinator.bound_port}",
        coordinator.run.spec.training.total_transitions,
    )


def _run_learning(coordinator: Coordinator) -> TrainingResult:
    coordinator._learn()
    emit_metrics_if_ready(coordinator, final=True)
    completed = (
        coordinator.counters.transitions >= coordinator.run.spec.training.total_transitions
        and not coordinator._external_stop_requested()
        and coordinator._evaluation_stop_reason is None
        and coordinator.counters.update_credit < 1.0
        and not coordinator.journal.has_rows_after(coordinator.counters.journal_applied_frontier)
    )
    _save_recovery_checkpoint(coordinator, completed=completed)
    coordinator._checkpoint_writer.wait()
    return _training_result(coordinator, coordinator._checkpoints)


def _save_interrupted_checkpoint(coordinator: Coordinator) -> None:
    close_admission(coordinator)
    if not coordinator._checkpoint_safe:
        _preserve_recovery_point(coordinator)
        return
    emit_metrics_if_ready(coordinator, final=True)
    _save_recovery_checkpoint(coordinator)
    _wait_for_checkpoint_writer(coordinator)


def _preserve_recovery_point(coordinator: Coordinator) -> None:
    logger.warning(
        "Interrupted during a training mutation. No partial checkpoint will be saved. "
        "Keep the rollout journal with the last completed full checkpoint."
    )
    _wait_for_checkpoint_writer(coordinator)


def _save_recovery_checkpoint(coordinator: Coordinator, *, completed: bool = False) -> None:
    training = coordinator.run.spec.training
    if training.save_final_checkpoint:
        if completed and milestone_due(
            training.checkpoint_milestones,
            coordinator._last_checkpoint_transitions,
            coordinator.counters.transitions,
        ):
            # A milestone is a historical snapshot, not completion evidence.
            coordinator._checkpoint()
        path = coordinator._checkpoint(training_completed=completed)
        if not coordinator._checkpoints or coordinator._checkpoints[-1] != path:
            coordinator._checkpoints.append(path)


def _training_result(coordinator: Coordinator, checkpoints: list[Path]) -> TrainingResult:
    return TrainingResult(
        coordinator.counters.episodes,
        coordinator.counters.transitions,
        coordinator.counters.updates,
        tuple(path for path in checkpoints if path.is_file()),
        None,
    )


def run_offline_pretraining(coordinator: Coordinator) -> TrainingResult:
    """Train only from configured demonstrations without opening the actor server."""

    try:
        return _run_offline_pretraining(coordinator)
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        coordinator._log_run_failure("offline_pretraining", exc)
        raise
    finally:
        coordinator._close_runtime()


def _run_offline_pretraining(coordinator: Coordinator) -> TrainingResult:
    _validate_offline_pretraining(coordinator)
    checkpoints: list[Path] = []
    coordinator._prepare_training()
    _validate_empty_journal(coordinator)
    coordinator._import_demonstrations()
    coordinator._checkpoint_safe = True
    try:
        coordinator._offline_pretrain()
    except KeyboardInterrupt:
        if not coordinator._checkpoint_safe:
            _preserve_recovery_point(coordinator)
            raise
        _log_offline_interrupt(coordinator)
        _save_offline_checkpoint(coordinator, checkpoints)
        raise
    _save_offline_checkpoint(coordinator, checkpoints)
    return _training_result(coordinator, checkpoints)


def _log_offline_interrupt(coordinator: Coordinator) -> None:
    if coordinator.run.spec.training.save_final_checkpoint:
        action = "Saving a final checkpoint"
    else:
        action = "Final checkpoint is disabled; waiting for in-progress writes"
    logger.warning(
        "Ctrl+C received during offline pretraining. %s; do not interrupt again "
        "or close the terminal.",
        action,
    )


def _save_offline_checkpoint(coordinator: Coordinator, checkpoints: list[Path]) -> None:
    if coordinator.run.spec.training.save_final_checkpoint:
        checkpoints.append(coordinator._checkpoint())
    _wait_for_checkpoint_writer(coordinator)


def _wait_for_checkpoint_writer(coordinator: Coordinator) -> None:
    while True:
        try:
            coordinator._checkpoint_writer.wait()
            return
        except KeyboardInterrupt:
            logger.warning(
                "Checkpoint write is still in progress; Ctrl+C was ignored. "
                "Wait for completion before closing the terminal."
            )


def _validate_offline_pretraining(coordinator: Coordinator) -> None:
    if coordinator.run.spec.training.offline_pretrain_updates == 0:
        raise ValueError("offline pretraining requires offline_pretrain_updates > 0")
    if not coordinator.demo_paths:
        raise ValueError("offline pretraining requires at least one demonstration")


def _validate_empty_journal(coordinator: Coordinator) -> None:
    if coordinator.journal.has_history():
        raise RuntimeError(
            f"run_id {coordinator.run.spec.run_id!r} has prior rollout data in "
            f"{coordinator.journal.path}; choose a new run_id"
        )


def log_run_failure(coordinator: Coordinator, phase: str, exc: BaseException) -> None:
    coordinator.run.logger.log(
        "run/failure",
        {
            "phase": phase,
            "exception_type": type(exc).__name__,
            "message": str(exc),
        },
        step=coordinator.counters.updates,
    )


def close_runtime(coordinator: Coordinator) -> None:
    _close_actions(
        (
            lambda: _stop_server(coordinator),
            lambda: _shutdown_rpc_executor(coordinator),
            coordinator._checkpoint_writer.close,
            coordinator.journal.close,
        )
    )


def _stop_server(coordinator: Coordinator) -> None:
    if coordinator._server is not None:
        coordinator._server.stop(grace=2).wait(timeout=5)


def _shutdown_rpc_executor(coordinator: Coordinator) -> None:
    if coordinator._rpc_executor is not None:
        coordinator._rpc_executor.shutdown(wait=True, cancel_futures=True)


def _close_actions(actions: tuple[Callable[[], None], ...]) -> None:
    errors: list[BaseException] = []
    for action in actions:
        try:
            action()
        except BaseException as exc:
            errors.append(exc)
    if errors:
        raise errors[0]


def prepare_training(coordinator: Coordinator) -> None:
    prepare_run(coordinator.run)
    coordinator.run.learner.setup(
        coordinator.run.learner_context(
            restoring_checkpoint=coordinator.resume_checkpoint is not None
        )
    )
    record_run_attempt(coordinator.run)
    log_execution(coordinator)


def learner_process_entry(request: LearnerProcessRequest) -> None:
    """Spawn-safe learner entrypoint used by both local and remote launchers."""

    _run_learner_process(request)


def _run_learner_process(request: LearnerProcessRequest) -> None:
    from trackmaniarl.distributed.coordinator.service import Coordinator

    path = Path(request.config_path).resolve()
    spec = RunSpec.from_yaml(path)
    run = resolve_run(spec, base_dir=path.parent)
    try:
        Coordinator(run, _coordinator_config(request, path, spec)).run_forever()
    finally:
        run.logger.close()


def _coordinator_config(
    request: LearnerProcessRequest, path: Path, spec: RunSpec
) -> CoordinatorConfig:
    checkpoint = Path(request.resume_checkpoint) if request.resume_checkpoint else None
    return CoordinatorConfig(
        bind=request.bind,
        token=request.token,
        fingerprint=run_fingerprint(spec, path.parent),
        resume_checkpoint=checkpoint,
        restore_mode=request.restore_mode,
        external_stop=request.external_stop,
        demo_paths=tuple(Path(item) for item in request.demo_paths),
        bound_port=request.bound_port,
    )
