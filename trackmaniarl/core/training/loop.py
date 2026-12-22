"""Bounded collection and learner-update lifecycle for local training."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from trackmaniarl.core.checkpoints.evaluation import prune_evaluation_snapshots
from trackmaniarl.core.checkpoints.milestones import milestone_due
from trackmaniarl.core.collection.collector import (
    CollectionResult,
    EpisodeCollector,
    FixedStepRolloutCollector,
    RolloutCollectionConfig,
)
from trackmaniarl.core.collection.environment_errors import EvaluationCancelledError
from trackmaniarl.core.data import BatchRequest
from trackmaniarl.core.replay.readiness import check_update_credit, replay_ready, validate_replay
from trackmaniarl.core.runtime.resolution import prepare_run, record_run_attempt
from trackmaniarl.core.training.support import (
    TrainingCounters,
    TrainingResult,
    rollout_metrics,
    update_credit,
)
from trackmaniarl.observability.artifacts import AsyncEpisodeWriter

if TYPE_CHECKING:
    from trackmaniarl.core.training.trainer import Trainer


@dataclass(slots=True)
class _TrainingSession:
    writer: AsyncEpisodeWriter
    counters: TrainingCounters = field(default_factory=TrainingCounters)
    checkpoints: list[Path] = field(default_factory=list)
    evaluation: Mapping[str, float] | None = None
    rollout_environment: Any | None = None
    rollout_collector: FixedStepRolloutCollector | None = None
    checkpoint_safe: bool = True
    final_checkpoint_saved: bool = False


@dataclass(frozen=True, slots=True)
class _Failure:
    event: str
    exception: BaseException


def run_training(trainer: Trainer) -> TrainingResult:
    _initialize_run(trainer)
    session = _start_session(trainer)
    return _execute_session(trainer, session)


def _initialize_run(trainer: Trainer) -> None:
    training = trainer.run.spec.training
    prepare_run(trainer.run)
    _configure_evaluation_stop(trainer)
    trainer.run.learner.setup(
        trainer.run.learner_context(restoring_checkpoint=trainer.resume_checkpoint is not None)
    )
    print(
        f"Training started: run_id={trainer.run.spec.run_id}, "
        f"target_transitions={training.total_transitions}, artifacts={trainer.run.run_dir}",
        flush=True,
    )


def _configure_evaluation_stop(trainer: Trainer) -> None:
    if trainer.stop_file is None:
        return
    set_stop_requested = getattr(trainer.run.evaluator, "set_stop_requested", None)
    if callable(set_stop_requested):
        set_stop_requested(trainer.stop_requested)


def _start_session(trainer: Trainer) -> _TrainingSession:
    training = trainer.run.spec.training
    writer = AsyncEpisodeWriter(
        trainer.run.run_dir / "episodes", max_artifacts=training.max_episode_artifacts
    )
    session = _TrainingSession(writer)
    try:
        _resume_session(trainer, session)
        record_run_attempt(trainer.run)
        if trainer.on_policy:
            _start_on_policy_collection(trainer, session)
        else:
            validate_replay(trainer.run, session.counters.transitions)
    except BaseException:
        _close_session(session)
        raise
    return session


def _resume_session(trainer: Trainer, session: _TrainingSession) -> None:
    if trainer.resume_checkpoint is None:
        return
    state = trainer.run.checkpoint_codec.load(trainer.resume_checkpoint)
    restored = trainer._restore_checkpoint(state)
    session.counters = _restored_counters(restored)
    trainer._pending_periodic_evaluation = state["pending_periodic_evaluation"]
    if trainer._pending_periodic_evaluation:
        if (
            trainer.run.evaluator is None
            or trainer.run.spec.training.evaluate_every_episodes is None
        ):
            raise ValueError("checkpoint has pending evaluation but evaluator is not configured")
        if trainer._evaluation_completed(trainer.resume_checkpoint):
            trainer._pending_periodic_evaluation = False
    if trainer.on_policy and session.counters.fractional_updates >= 1:
        raise ValueError(
            "on-policy checkpoint has pending updates but does not contain the rollout"
        )
    trainer._checkpoint_baseline_transitions = session.counters.transitions
    trainer._last_checkpoint_transitions = session.counters.transitions
    trainer._log("train/resumed", {"checkpoint": str(trainer.resume_checkpoint)}, session.counters)


def _restored_counters(state: Mapping[str, Any]) -> TrainingCounters:
    episodes = int(state["episodes"])
    return TrainingCounters(
        transitions=int(state["transitions"]),
        updates=int(state["updates"]),
        episodes=episodes,
        next_episode_index=int(state["next_episode_index"]),
        fractional_updates=float(state["fractional_updates"]),
    )


def _start_on_policy_collection(trainer: Trainer, session: _TrainingSession) -> None:
    reset = getattr(trainer.run.learner, "reset_environment_state", None)
    if callable(reset):
        reset()
    environment = trainer.environment_factory.create(seed=trainer.run.spec.seed)
    session.rollout_environment = environment
    training = trainer.run.spec.training
    session.rollout_collector = FixedStepRolloutCollector(
        trainer.run.replay_store,
        trainer.run.feature_pipeline,
        RolloutCollectionConfig(
            trainer.run.learner.policy(),
            environment,
            training.max_episode_steps,
            trainer.run.spec.seed,
            session.counters.next_episode_index,
            reset_at_rollout_end=training.reset_after_on_policy_rollout,
        ),
    )


def _execute_session(trainer: Trainer, session: _TrainingSession) -> TrainingResult:
    try:
        return _run_to_completion(trainer, session)
    except KeyboardInterrupt as exc:
        _record_interruption(trainer, session, exc)
        raise
    except BaseException as exc:
        _record_failure(trainer, session, exc)
        raise
    finally:
        _close_session(session)


def _run_to_completion(trainer: Trainer, session: _TrainingSession) -> TrainingResult:
    total = trainer.run.spec.training.total_transitions
    if (
        trainer.resume_checkpoint is not None
        and not trainer.on_policy
        and not trainer.stop_requested()
    ):
        # Periodic checkpoints can be written before all updates earned by the
        # last collection are complete. Spend that credit before collecting
        # again, including when the transition target has already been met.
        session.checkpoint_safe = False
        _perform_updates(trainer, session, None)
        session.checkpoint_safe = True
    if trainer._pending_periodic_evaluation and not trainer.stop_requested():
        session.checkpoint_safe = False
        _run_pending_periodic_evaluation(trainer, session)
        session.checkpoint_safe = True
    while session.counters.transitions < total and not trainer.stop_requested():
        _training_cycle(trainer, session)
    # Persist a stable boundary even when the final readiness check reports
    # starvation. Only a fully drained run can serve as a final benchmark.
    _save_final_checkpoint(trainer, session)
    if not trainer.on_policy and not trainer.stop_requested():
        check_update_credit(
            trainer.run,
            session.counters.transitions,
            session.counters.fractional_updates,
            updates=session.counters.updates,
        )
    if not trainer.stop_requested():
        _run_final_evaluation(trainer, session)
    if trainer.stop_requested():
        trainer._log("train/stopped", {"reason": "stop_file"}, session.counters)
    counters = session.counters
    print(
        f"Training finished: transitions={counters.transitions}, "
        f"updates={counters.updates}, episodes={counters.episodes}",
        flush=True,
    )
    return TrainingResult(
        counters.episodes,
        counters.transitions,
        counters.updates,
        tuple(path for path in session.checkpoints if path.is_file()),
        session.evaluation,
    )


def _training_cycle(trainer: Trainer, session: _TrainingSession) -> None:
    counters = session.counters
    previous_transitions = counters.transitions
    previous_episodes = counters.episodes
    result = _collect(trainer, session)
    _record_collection(trainer, session, result)
    _mark_periodic_evaluation(trainer, session, previous_episodes)
    _schedule_updates(trainer, session, previous_transitions)
    _perform_updates(trainer, session, result)
    if trainer._pending_periodic_evaluation and not trainer.stop_requested():
        _run_pending_periodic_evaluation(trainer, session)
    session.checkpoint_safe = True


def _collect(trainer: Trainer, session: _TrainingSession) -> CollectionResult:
    remaining = trainer.run.spec.training.total_transitions - session.counters.transitions
    if trainer.on_policy and session.rollout_collector is None:
        _start_on_policy_collection(trainer, session)
    collector = session.rollout_collector
    if collector is None:
        return _collect_episode(trainer, session, remaining)
    collector.set_policy(trainer.run.learner.policy())
    length = min(trainer.run.spec.training.sequence_length, remaining)
    session.checkpoint_safe = False
    return collector.collect(length, rollout_id=f"rollout-{session.counters.updates:08d}")


def _collect_episode(
    trainer: Trainer, session: _TrainingSession, remaining: int
) -> CollectionResult:
    counters = session.counters
    environment = trainer.environment_factory.create(seed=trainer.run.spec.seed + counters.episodes)
    collector = EpisodeCollector(
        trainer.run.replay_store, trainer.run.feature_pipeline, trainer.run.learner.policy()
    )
    try:
        # A partial collection may already have changed replay even though the
        # counters have not yet been updated. Never checkpoint that state.
        session.checkpoint_safe = False
        return collector.collect(
            environment,
            episode_id=f"episode-{counters.episodes:08d}",
            max_steps=min(trainer.run.spec.training.max_episode_steps, remaining),
        )
    finally:
        close = getattr(environment, "close", None)
        if callable(close):
            close()


def _record_collection(
    trainer: Trainer, session: _TrainingSession, result: CollectionResult
) -> None:
    session.writer.submit(result.artifact)
    session.counters.transitions += result.transitions
    session.counters.episodes += result.completed_episodes
    if session.rollout_collector is not None:
        collector = session.rollout_collector
        session.counters.next_episode_index = collector.episode_index + int(
            collector.prepared is not None
        )
    if result.transitions == 0:
        raise RuntimeError("Environment returned an empty episode; refusing to spin forever")
    if result.artifact.metadata.get("termination") == "fixed_rollout":
        metrics = rollout_metrics(result)
        trainer._log(
            "train/rollout",
            {"reward": result.total_reward, "transitions": result.transitions, **metrics},
            session.counters,
        )
        print(
            f"Rollout {session.counters.updates + 1}: "
            f"finishes={int(metrics['finished_episodes'])}, "
            f"completed_races={int(metrics['completed_episodes'])}, "
            f"boundaries={int(metrics['rollout_boundaries'])}; "
            f"transitions={session.counters.transitions}",
            flush=True,
        )
        return
    trainer._log("train/episode", _episode_log_payload(trainer, result), session.counters)
    if result.completed_episodes:
        _print_episode(trainer, result, session.counters)


def _episode_log_payload(trainer: Trainer, result: CollectionResult) -> dict[str, object]:
    return {
        "reward": result.total_reward,
        "transitions": result.transitions,
        "replay_size": len(trainer.run.replay_store),
        "termination": result.artifact.metadata.get("termination", "unknown"),
        **trainer._episode_metrics(result),
    }


def _print_episode(trainer: Trainer, result: CollectionResult, counters: TrainingCounters) -> None:
    metrics = trainer._episode_metrics(result)
    termination = result.artifact.metadata.get("termination", "unknown")
    print(
        f"Episode {counters.episodes}: progress={metrics['progress_pct']:.1f}%, "
        f"reward={result.total_reward:.3f}, time={metrics['episode_elapsed_s']:.2f}s, "
        f"race={metrics['race_time_s']:.2f}s, termination={termination}; "
        f"transitions={counters.transitions}/{trainer.run.spec.training.total_transitions}, "
        f"updates={counters.updates}",
        flush=True,
    )


def _schedule_updates(
    trainer: Trainer,
    session: _TrainingSession,
    previous_transitions: int,
) -> None:
    counters = session.counters
    if trainer.on_policy:
        counters.fractional_updates += 1
        return
    counters.fractional_updates = update_credit(
        trainer.run.spec,
        counters.fractional_updates,
        range(previous_transitions, counters.transitions),
    )


def _perform_updates(
    trainer: Trainer, session: _TrainingSession, result: CollectionResult | None
) -> None:
    if not trainer.on_policy and not replay_ready(trainer.run, session.counters.transitions):
        return
    while session.counters.fractional_updates >= 1:
        metrics = _update_once(trainer, session, result)
        _maybe_checkpoint(trainer, session)
        _maybe_print_update(trainer, session.counters, metrics)


def _update_once(
    trainer: Trainer, session: _TrainingSession, result: CollectionResult | None
) -> Mapping[str, float]:
    request = _batch_request(trainer, session.counters, result)
    batch = trainer.run.sampler.sample(trainer.run.replay_store, request)
    update = trainer.run.learner.update(batch)
    metrics, priorities = update if isinstance(update, tuple) else (update, None)
    if priorities is not None:
        trainer._update_priorities(priorities)
    session.counters.updates += 1
    session.counters.fractional_updates -= 1
    payload = {
        **metrics,
        "replay_size": len(trainer.run.replay_store),
        "update_credit": session.counters.fractional_updates,
    }
    trainer._log("train/update", payload, session.counters)
    return metrics


def _batch_request(
    trainer: Trainer, counters: TrainingCounters, result: CollectionResult | None
) -> BatchRequest:
    training = trainer.run.spec.training
    if trainer.on_policy:
        if result is None:
            raise RuntimeError("on-policy updates require a collected rollout")
        return BatchRequest(batch_size=1, sequence_length=result.transitions, gamma=training.gamma)
    return training.batch_request(
        beta=training.replay_beta(counters.transitions),
        transition_count=counters.transitions,
    )


def _maybe_checkpoint(trainer: Trainer, session: _TrainingSession) -> None:
    training = trainer.run.spec.training
    interval = training.checkpoint_interval_updates
    periodic = interval is not None and session.counters.updates % interval == 0
    milestone = milestone_due(
        training.checkpoint_milestones,
        trainer._last_checkpoint_transitions,
        session.counters.transitions,
    )
    if not periodic and not milestone:
        return
    session.checkpoints.append(trainer._write_checkpoint(session.counters))


def _maybe_print_update(
    trainer: Trainer, counters: TrainingCounters, metrics: Mapping[str, float]
) -> None:
    if counters.updates != 1 and counters.updates % 100:
        return
    print(
        f"Training progress: transitions={counters.transitions}/"
        f"{trainer.run.spec.training.total_transitions}, updates={counters.updates}, "
        f"loss={_primary_loss(metrics)}",
        flush=True,
    )


def _primary_loss(metrics: Mapping[str, float]) -> float | str:
    return next((value for name, value in metrics.items() if name.startswith("loss/")), "n/a")


def _mark_periodic_evaluation(
    trainer: Trainer, session: _TrainingSession, previous_episodes: int
) -> None:
    interval = trainer.run.spec.training.evaluate_every_episodes
    if trainer.run.evaluator is None or interval is None:
        return
    counters = session.counters
    crossed_interval = counters.episodes // interval > previous_episodes // interval
    trainer._pending_periodic_evaluation = (
        crossed_interval and counters.transitions < trainer.run.spec.training.total_transitions
    )


def _run_pending_periodic_evaluation(trainer: Trainer, session: _TrainingSession) -> None:
    evaluator = trainer.run.evaluator
    if evaluator is None:
        raise RuntimeError("pending periodic evaluation requires an evaluator")
    checkpoint, snapshot, digest = trainer._checkpoint_for_evaluation(
        session.checkpoints, session.counters
    )
    # A stop can arrive while the checkpoint is being written. Keep the
    # assignment pending and let normal shutdown save the completed cycle.
    if trainer.stop_requested():
        return
    _close_rollout_environment(session)
    try:
        session.evaluation = evaluator.evaluate(trainer.run.learner.policy())
    except EvaluationCancelledError:
        if not trainer.stop_requested():
            raise
        return
    trainer._log("eval/suite", session.evaluation, session.counters)
    trainer._record_evaluation(checkpoint, snapshot, digest)
    trainer._pending_periodic_evaluation = False


def _save_final_checkpoint(trainer: Trainer, session: _TrainingSession) -> None:
    if not trainer.run.spec.training.save_final_checkpoint:
        return
    checkpoint = trainer._write_checkpoint(
        session.counters, training_completed=trainer._training_completed(session.counters)
    )
    session.final_checkpoint_saved = True
    if not session.checkpoints or session.checkpoints[-1] != checkpoint:
        session.checkpoints.append(checkpoint)


def _run_final_evaluation(trainer: Trainer, session: _TrainingSession) -> None:
    evaluator = trainer.run.evaluator
    if evaluator is None:
        return
    snapshot = trainer._snapshot_for_final_evaluation(session.counters)
    _close_rollout_environment(session)
    try:
        session.evaluation = evaluator.evaluate(trainer.run.learner.policy())
    except EvaluationCancelledError:
        if not trainer.stop_requested():
            raise
        return
    trainer._log("eval/suite", session.evaluation, session.counters)
    if snapshot is not None:
        prune_evaluation_snapshots(
            snapshot, trainer.run.spec.training.evaluation_snapshot_retention
        )
        if trainer.run.spec.training.save_final_checkpoint:
            session.checkpoints.append(snapshot)


def _record_interruption(
    trainer: Trainer, session: _TrainingSession, exc: KeyboardInterrupt
) -> None:
    if session.checkpoint_safe:
        # A cancelled final evaluation must not replace the completed training state.
        if not session.final_checkpoint_saved:
            _save_final_checkpoint(trainer, session)
    elif trainer.run.spec.training.save_final_checkpoint:
        previous = any(path.is_file() for path in session.checkpoints) or (
            trainer.resume_checkpoint is not None and trainer.resume_checkpoint.is_file()
        )
        message = "Interrupted during a training cycle; no new checkpoint was saved. "
        if previous:
            message += "Resume from a previously completed checkpoint."
        else:
            message += "No previous checkpoint is known for this session; restart training."
        print(message, flush=True)
    _log_exception(trainer, session, _Failure("run/interrupted", exc))


def _record_failure(trainer: Trainer, session: _TrainingSession, exc: BaseException) -> None:
    _log_exception(trainer, session, _Failure("run/failure", exc))


def _log_exception(trainer: Trainer, session: _TrainingSession, failure: _Failure) -> None:
    payload = {
        "exception_type": type(failure.exception).__name__,
        "message": str(failure.exception),
    }
    trainer._log(failure.event, payload, session.counters)


def _close_rollout_environment(session: _TrainingSession) -> None:
    environment = session.rollout_environment
    session.rollout_collector = None
    session.rollout_environment = None
    close = getattr(environment, "close", None)
    if callable(close):
        close()


def _close_session(session: _TrainingSession) -> None:
    try:
        _close_rollout_environment(session)
    finally:
        session.writer.close()
