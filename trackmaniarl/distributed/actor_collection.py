"""Rollout collection and deterministic evaluation for distributed actors."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from time import monotonic
from typing import Any, cast

import numpy as np
import torch

import trackmaniarl.distributed.actor_watchdog as actor_watchdog
from trackmaniarl.core.contracts import PolicyMode, ReplicablePolicy
from trackmaniarl.core.data import Transition
from trackmaniarl.core.environment_errors import EnvironmentPausedError, EnvironmentResetError
from trackmaniarl.core.observation_endpoints import (
    prepare_bootstrap_observation,
    validate_endpoint_step_limit,
)
from trackmaniarl.core.pytree import policy_observation_snapshot, tree_map
from trackmaniarl.distributed.actor_errors import ActorEnvironmentError
from trackmaniarl.distributed.actor_metrics import EpisodeMetrics, summarize_episode
from trackmaniarl.distributed.actor_protocols import CollectionRuntime
from trackmaniarl.distributed.actor_requests import EnvironmentReset, SpoolRequest
from trackmaniarl.distributed.trial_status import trial_status

logger = logging.getLogger(__name__)

_TELEMETRY_RESET_ATTEMPTS = 5
_TELEMETRY_RETRY_INITIAL_S = 5.0
_TELEMETRY_RETRY_MAX_S = 60.0
_UNSET_OBSERVATION = object()


@dataclass(slots=True)
class CollectionBuffers:
    transitions: list[Transition] = field(default_factory=list)
    summaries: list[dict[str, Any]] = field(default_factory=list)
    started: float = field(default_factory=monotonic)

    def flush(self, runtime: CollectionRuntime, version: int, *, hold_last: bool = False) -> None:
        # Keep the latest nonterminal transition until the next step or an
        # episode boundary, so a concurrent stop can close it as a truncation.
        count = max(0, len(self.transitions) - int(hold_last))
        if not count and not self.summaries:
            return
        runtime._spool(SpoolRequest(self.transitions[:count], self.summaries, version))
        self.transitions = self.transitions[count:]
        self.summaries = []
        self.started = monotonic()


@dataclass(slots=True)
class CollectionContext:
    runtime: CollectionRuntime
    environment: Any
    pipeline: Any
    buffers: CollectionBuffers = field(default_factory=CollectionBuffers)


@dataclass(slots=True)
class TrainingEpisode:
    prepared: Any
    policy: ReplicablePolicy
    epsilon: float
    version: int
    episode_id: str
    metrics: EpisodeMetrics
    steps: int = 0
    generation: str = ""


@dataclass(slots=True)
class PolicyStep:
    index: int
    action: Any
    policy_info: Mapping[str, Any]
    next_observation: Any
    reward: float
    terminated: bool
    truncated: bool
    info: Mapping[str, Any]
    inference_s: float
    environment_s: float = 0.0
    current_observation: Any = _UNSET_OBSERVATION


@dataclass(frozen=True, slots=True)
class ResetRetry:
    exception: TimeoutError | ConnectionError | EnvironmentResetError
    attempt: int
    attempts: int
    delay: float


def collect(runtime: CollectionRuntime, environment: Any, pipeline: Any) -> None:
    validate_endpoint_step_limit(pipeline, environment, runtime.spec.training.max_episode_steps)
    actor_watchdog.arm(runtime)
    context = CollectionContext(runtime, environment, pipeline)
    if not _wait_for_update_budget(context) or not _prewarm_initial_policy(context):
        return
    episode = 0
    while not runtime.stop.is_set():
        _run_pending_evaluation(context)
        state = _start_training_episode(context, episode)
        if state is None:
            break
        try:
            _run_training_episode(context, state)
        except (TimeoutError, ConnectionError, EnvironmentPausedError) as exc:
            _handle_training_interruption(context, state, exc)
            episode += 1
            continue
        _finish_training_episode(context, state)
        episode += 1


def _run_pending_evaluation(context: CollectionContext) -> None:
    runtime = context.runtime
    if not runtime.evaluate.is_set():
        return
    runtime.evaluate.clear()
    runtime._evaluate(context.environment, context.pipeline)


def _prewarm_initial_policy(context: CollectionContext) -> bool:
    runtime = context.runtime
    observation = runtime._reset_environment(EnvironmentReset(context.environment, 0))
    if observation is None:
        return False
    policy, _, _ = runtime._policy()
    reset_pipeline(context.pipeline)
    reset_policy(policy)
    try:
        prepared = context.pipeline.transform_observation(observation)
        policy.act(policy_observation_snapshot(prepared), PolicyMode.EVALUATION)
    finally:
        reset_pipeline(context.pipeline)
        reset_policy(policy)
    return True


def _start_training_episode(context: CollectionContext, episode: int) -> TrainingEpisode | None:
    runtime = context.runtime
    if not _wait_for_update_budget(context):
        return None
    observation = runtime._reset_environment(EnvironmentReset(context.environment, episode))
    if observation is None:
        return None
    reset_pipeline(context.pipeline)
    prepared = context.pipeline.transform_observation(observation)
    reference = getattr(runtime, "_policy_ref", None)
    if reference is None:
        policy, epsilon, version = runtime._policy()
        generation = ""
    else:
        policy, epsilon, version, generation = reference.snapshot()
    reset_policy(policy)
    episode_id = f"{runtime.actor_id}/{runtime.session_id}/{episode:08d}"
    return TrainingEpisode(
        prepared,
        policy,
        epsilon,
        version,
        episode_id,
        EpisodeMetrics.from_policy(policy),
        generation=generation,
    )


def _wait_for_update_budget(context: CollectionContext) -> bool:
    runtime = context.runtime
    if not runtime.spec.distributed.strict_update_budget:
        return not runtime.stop.is_set()
    if not runtime.collect_allowed.is_set():
        logger.info("Actor %s waiting between episodes for learner update budget", runtime.actor_id)
        release = getattr(context.environment, "release_controls", None)
        if callable(release):
            release()
        release_idle = getattr(context.environment, "release_idle_session", None)
        if callable(release_idle):
            release_idle()
    while not runtime.collect_allowed.is_set():
        if runtime.stop.wait(0.2):
            return False
        actor_watchdog.touch(runtime)
    return not runtime.stop.is_set()


def _run_training_episode(context: CollectionContext, state: TrainingEpisode) -> None:
    for step_index in range(context.runtime.spec.training.max_episode_steps):
        step = _take_training_step(context, state, step_index)
        _record_training_step(context, state, step)
        if step.terminated or step.truncated or context.runtime.stop.is_set():
            break


def _take_training_step(
    context: CollectionContext, state: TrainingEpisode, step_index: int
) -> PolicyStep:
    started = monotonic()
    action, policy_info = _sample_policy(state.policy, state.prepared)
    inference_s = monotonic() - started
    current_observation = snapshot_observation(state.prepared)
    recorded_action = snapshot_observation(action)
    policy_info = snapshot_observation(policy_info)
    started = monotonic()
    next_observation, reward, terminated, truncated, info = _step_environment(context, action)
    environment_s = monotonic() - started
    info = snapshot_observation(info)
    final_step = step_index == context.runtime.spec.training.max_episode_steps - 1
    if (
        final_step
        and not terminated
        and not truncated
        and getattr(context.pipeline, "requires_environment_endpoint", False) is True
    ):
        raise ActorEnvironmentError("environment endpoint required before actor step limit")
    return PolicyStep(
        step_index,
        recorded_action,
        policy_info,
        next_observation,
        float(reward),
        bool(terminated),
        bool(truncated or (final_step and not terminated)),
        cast(Mapping[str, Any], info),
        inference_s,
        environment_s,
        current_observation,
    )


def _step_environment(context: CollectionContext, action: Any) -> Any:
    result = context.environment.step(action)
    actor_watchdog.touch(context.runtime)
    return result


def _sample_policy(policy: ReplicablePolicy, observation: Any) -> tuple[Any, Mapping[str, Any]]:
    observation = policy_observation_snapshot(observation)
    sample = getattr(policy, "act_with_info", None)
    if not callable(sample):
        return policy.act(observation), {}
    action, policy_info = sample(observation)
    return action, cast(Mapping[str, Any], policy_info)


def _record_training_step(
    context: CollectionContext, state: TrainingEpisode, step: PolicyStep
) -> None:
    metrics = state.metrics
    started = monotonic()
    metrics.record_inference(step.inference_s)
    metrics.record_phase("environment", step.environment_s)
    metrics.record_policy(state.policy, step.index)
    metrics.record_diagnostics(step.action, state.policy, step.info, policy_info=step.policy_info)
    metrics.record_phase("diagnostics", monotonic() - started)
    started = monotonic()
    next_prepared = prepare_bootstrap_observation(
        context.pipeline, step.next_observation, flags=(step.terminated, step.truncated)
    )
    metrics.record_phase("preprocessing", monotonic() - started)
    started = monotonic()
    context.buffers.transitions.append(_transition(state, step, next_prepared))
    state.prepared = next_prepared
    state.steps = step.index + 1
    metrics.record_reward(step.reward, step.info)
    if context.runtime._should_flush(context.buffers.transitions, context.buffers.started):
        context.buffers.flush(context.runtime, state.version, hold_last=True)
    metrics.record_phase("bookkeeping", monotonic() - started)


def _transition(
    state: TrainingEpisode,
    step: PolicyStep,
    next_prepared: Any,
) -> Transition:
    return Transition(
        observation=(
            snapshot_observation(state.prepared)
            if step.current_observation is _UNSET_OBSERVATION
            else step.current_observation
        ),
        action=step.action,
        reward=step.reward,
        next_observation=snapshot_observation(next_prepared),
        terminated=step.terminated,
        truncated=step.truncated,
        info=_transition_info(state, step),
        episode_id=state.episode_id,
        step=step.index,
    )


def _transition_info(state: TrainingEpisode, step: PolicyStep) -> dict[str, Any]:
    return {
        **dict(step.info),
        **step.policy_info,
        "policy_version": state.version,
        **({"policy_generation": state.generation} if state.generation else {}),
        "actor_epsilon": state.epsilon,
    }


def _handle_training_interruption(
    context: CollectionContext,
    state: TrainingEpisode,
    exc: TimeoutError | ConnectionError | EnvironmentPausedError,
) -> None:
    runtime = context.runtime
    logger.warning(
        "Actor %s observation interrupted mid-episode (%s: %s); closing the available "
        "rollout as a bootstrappable truncation",
        runtime.actor_id,
        type(exc).__name__,
        exc,
    )
    reason = (
        "capture_interruption"
        if isinstance(exc, EnvironmentPausedError)
        else "telemetry_interruption"
    )
    _truncate_interrupted_rollout(context.buffers, reason=reason)
    _finish_training_episode(context, state, reason=reason)


def _truncate_interrupted_rollout(
    buffers: CollectionBuffers, *, reason: str = "telemetry_interruption"
) -> None:
    if not buffers.transitions:
        return
    last = buffers.transitions[-1]
    buffers.transitions[-1] = replace(
        last,
        terminated=False,
        truncated=True,
        info={
            **dict(last.info),
            "termination_reason": reason,
            **({"telemetry_health": "interrupted"} if reason == "telemetry_interruption" else {}),
        },
    )


def _finish_training_episode(
    context: CollectionContext, state: TrainingEpisode, *, reason: str | None = None
) -> None:
    if reason is None and context.runtime.stop.is_set():
        last = context.buffers.transitions[-1] if context.buffers.transitions else None
        if last is None or not (last.terminated or last.truncated):
            reason = "actor_shutdown"
            _truncate_interrupted_rollout(context.buffers, reason=reason)
    info = state.metrics.summary_info(state.epsilon, state.version, state.steps)
    if reason is not None:
        info["termination_reason"] = reason
    summary = {
        **context.runtime._summary(state.metrics.total_reward, info, state.steps),
        "episode_id": state.episode_id,
    }
    if state.generation:
        summary["policy_generation"] = state.generation
    summary["trial_status"] = trial_status(summary)
    context.buffers.summaries.append(summary)
    context.buffers.flush(context.runtime, state.version)


def reset_environment(runtime: CollectionRuntime, request: EnvironmentReset) -> Any:
    attempts = request.attempts
    if attempts < 1:
        raise ValueError("telemetry reset attempts must be positive")
    delay = _TELEMETRY_RETRY_INITIAL_S
    for attempt in range(attempts):
        try:
            return _reset_when_available(runtime, request)
        except (TimeoutError, ConnectionError, EnvironmentResetError) as exc:
            if attempt == attempts - 1:
                return _handle_reset_exhaustion(runtime, exc, request)
            _log_reset_retry(runtime, ResetRetry(exc, attempt, attempts, delay))
            if runtime.stop.wait(delay):
                return None
            delay = min(delay * 2.0, _TELEMETRY_RETRY_MAX_S)
    raise AssertionError("unreachable")


def _reset_when_available(runtime: CollectionRuntime, request: EnvironmentReset) -> Any:
    paused = False
    while not runtime.stop.is_set():
        try:
            observation, _ = request.environment.reset(seed=runtime._actor_seed() + request.episode)
        except EnvironmentPausedError as exc:
            if not paused:
                logger.warning(
                    "Actor %s paused: %s; waiting for game window", runtime.actor_id, exc
                )
                paused = True
            # Deliberate waiting is not a blocked controller/native call.
            actor_watchdog.touch(runtime)
            if runtime.stop.wait(0.5):
                return None
        else:
            actor_watchdog.touch(runtime)
            if paused:
                logger.warning("Actor %s resumed with a new episode", runtime.actor_id)
            return observation
    return None


def _handle_reset_exhaustion(
    runtime: CollectionRuntime,
    exc: TimeoutError | ConnectionError | EnvironmentResetError,
    request: EnvironmentReset,
) -> None:
    reason = (
        f"telemetry unavailable after {request.attempts} reset attempts: "
        f"{type(exc).__name__}: {exc}"
    )
    if not request.stop_on_failure:
        logger.warning("Actor %s evaluation %s", runtime.actor_id, reason)
        return None
    runtime.stop_reason = reason
    runtime.stop.set()
    raise ActorEnvironmentError(reason) from exc


def _log_reset_retry(
    runtime: CollectionRuntime,
    retry: ResetRetry,
) -> None:
    logger.warning(
        "Actor %s environment reset failed (%s: %s); retry %d/%d in %.0fs",
        runtime.actor_id,
        type(retry.exception).__name__,
        retry.exception,
        retry.attempt + 1,
        retry.attempts - 1,
        retry.delay,
    )


def reset_pipeline(pipeline: Any) -> None:
    reset = getattr(pipeline, "reset_episode", None)
    if callable(reset):
        reset()


def reset_policy(policy: Any) -> None:
    reset = getattr(policy, "reset_episode", None)
    if callable(reset):
        reset()


def snapshot_observation(observation: Any) -> Any:
    return tree_map(_copy_observation_leaf, observation)


def _copy_observation_leaf(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


def should_flush(runtime: CollectionRuntime, transitions: list[Transition], started: float) -> bool:
    return len(transitions) >= runtime.spec.distributed.rollout_chunk_transitions or (
        bool(transitions) and monotonic() - started >= runtime.spec.distributed.rollout_flush_s
    )


def summary(reward: float, info: Mapping[str, Any], transitions: int) -> dict[str, Any]:
    return summarize_episode(reward, info, transitions)
