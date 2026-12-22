"""Deterministic no-game validation for resolved runs."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from trackmaniarl.core.config.spec import ComponentSpec, RunSpec
from trackmaniarl.core.contracts import OfflineSupervisedLearner, PolicyMode
from trackmaniarl.core.data import BatchRequest, Transition
from trackmaniarl.core.runtime.resolution import (
    ResolvedRun,
    isolated_runtime,
    prepare_run,
    record_run_attempt,
    resolve_run,
)


def validate_resolved_run(run: ResolvedRun) -> dict[str, float]:
    """Validate the configuration without modifying the caller's training state."""
    return validate_run(run.spec, base_dir=run.base_dir)


def validate_run(spec: RunSpec, *, base_dir: str | Path = ".") -> dict[str, float]:
    """Exercise one update and checkpoint round trip in a disposable local run."""
    components = spec.components.model_copy(
        deep=True,
        update={
            "logger": ComponentSpec(class_path="trackmaniarl.core.runtime.logging:JsonlRunLogger"),
            "additional_loggers": (),
        },
    )
    with TemporaryDirectory() as directory, isolated_runtime():
        probe = spec.model_copy(update={"components": components, "artifacts_dir": Path(directory)})
        run = resolve_run(probe, base_dir=base_dir)
        with closing(run.logger):
            return _validate_disposable_run(run)


def _validate_disposable_run(run: ResolvedRun) -> dict[str, float]:
    prepare_run(run)
    _setup_validation_learner(run)
    record_run_attempt(run)
    request = _validation_request(run)
    _populate_validation_replay(run, request)
    output = _run_validation_update(run, request)
    run.logger.log("validation/update", output, step=1)
    _round_trip_validation_checkpoint(run)
    return output


def _setup_validation_learner(run: ResolvedRun) -> None:
    run.learner.setup(run.learner_context())


def _validation_request(run: ResolvedRun) -> BatchRequest:
    request = run.spec.training.batch_request()
    if not getattr(run.learner, "on_policy", False):
        return request
    return BatchRequest(
        batch_size=1,
        sequence_length=request.sequence_length,
        gamma=request.gamma,
    )


@dataclass(frozen=True, slots=True)
class _ValidationReplay:
    run: ResolvedRun
    policy: Any
    transition_count: int
    demo_count: int


def _populate_validation_replay(run: ResolvedRun, request: BatchRequest) -> None:
    # Both halves need complete sequences when the sampler reserves expert slots.
    count = (
        request.sequence_length
        if getattr(run.learner, "on_policy", False)
        else max(8, 2 * (request.batch_size + request.sequence_length + request.n_step - 2))
    )
    capacity = getattr(run.replay_store, "capacity", None)
    if isinstance(capacity, int):
        count = min(count, capacity)
    context = _ValidationReplay(
        run, run.learner.policy(), count, _validation_demos(run, request, count)
    )
    for step in range(count):
        run.replay_store.append(_validation_transition(context, step))


def _validation_demos(run: ResolvedRun, request: BatchRequest, count: int) -> int:
    from trackmaniarl.core.replay import DemoMixSampler, PrioritizedSampler

    sampler = run.sampler
    if isinstance(sampler, DemoMixSampler):
        minimum, _ = sampler._bounds(request.batch_size)
        return minimum
    if isinstance(sampler, PrioritizedSampler) and round(
        request.batch_size * sampler._expert_fraction_at(request.transition_count)
    ):
        return min(count, max(request.sequence_length, count // 2))
    return 0


def _validation_transition(context: _ValidationReplay, step: int) -> Transition:
    synthetic = getattr(context.run.feature_pipeline, "synthetic_observation", None)
    raw = synthetic() if callable(synthetic) else {"speed": float(step)}
    observation = context.run.feature_pipeline.transform_observation(raw)
    action, policy_info = _validation_action(context.policy, observation)
    return Transition(
        observation=observation,
        action=action,
        reward=float(step),
        next_observation=observation,
        terminated=step == context.transition_count - 1,
        truncated=False,
        info=_validation_info(context, step, policy_info),
        episode_id="validation",
        step=step,
    )


def _validation_action(policy: Any, observation: Any) -> tuple[Any, dict[str, Any]]:
    sample = getattr(policy, "act_with_info", None)
    if callable(sample):
        action, info = sample(observation, mode=PolicyMode.EVALUATION)
        return action, dict(info)
    return policy.act(observation, mode=PolicyMode.EVALUATION), {}


def _validation_info(
    context: _ValidationReplay, step: int, policy_info: dict[str, Any]
) -> dict[str, Any]:
    is_demo = step < context.demo_count
    threshold = getattr(context.run.sampler, "expert_demo_time_s", None)
    demo_pace = min(1.0, threshold * 0.5) if threshold is not None else 1.0
    return {
        "is_demo": is_demo,
        "sampling/projected_lap_time_s": demo_pace if is_demo else float("inf"),
        **policy_info,
    }


def _run_validation_update(run: ResolvedRun, request: BatchRequest) -> dict[str, float]:
    batch = run.sampler.sample(run.replay_store, request)
    update = (
        run.learner.validation_update(batch)
        if isinstance(run.learner, OfflineSupervisedLearner)
        else run.learner.update(batch)
    )
    metrics, priority_update = update if isinstance(update, tuple) else (update, None)
    if priority_update is not None:
        run.sampler.update_priorities(priority_update)
    return {key: float(value) for key, value in metrics.items()}


def _round_trip_validation_checkpoint(run: ResolvedRun) -> None:
    checkpoint = run.run_dir / "checkpoints" / "validation.json"
    run.checkpoint_codec.save(run.learner.state_dict(), checkpoint)
    run.learner.load_state_dict(run.checkpoint_codec.load(checkpoint))
