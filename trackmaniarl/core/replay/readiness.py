"""Replay requirements shared by collection and learning."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trackmaniarl.core.runtime import ResolvedRun
    from trackmaniarl.core.spec import TrainingSpec


def minimum_replay_size(training: TrainingSpec) -> int:
    footprint = training.batch_size * training.sequence_length + training.n_step - 1
    return max(training.warmup_transitions, footprint)


def validate_replay(run: ResolvedRun, transitions: int) -> None:
    training = run.spec.training
    minimum = minimum_replay_size(training)
    capacity = getattr(run.replay_store, "capacity", None)
    if isinstance(capacity, int) and capacity < minimum:
        raise ValueError(f"Replay capacity {capacity} cannot reach the required {minimum} rows")
    validate = getattr(run.sampler, "validate_expert_pool", None)
    if callable(validate):
        validate(run.replay_store, training.batch_request(transition_count=transitions))


def replay_ready(run: ResolvedRun, transitions: int) -> bool:
    training = run.spec.training
    if len(run.replay_store) < minimum_replay_size(training):
        return False
    can_sample = getattr(run.sampler, "can_sample", None)
    if not callable(can_sample):
        return True
    return bool(can_sample(run.replay_store, training.batch_request(transition_count=transitions)))
