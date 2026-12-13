"""Replay requirements shared by collection and learning."""

from __future__ import annotations

from typing import TYPE_CHECKING

from trackmaniarl.core.replay.store import InMemoryReplayStore

if TYPE_CHECKING:
    from trackmaniarl.core.runtime import ResolvedRun
    from trackmaniarl.core.spec import TrainingSpec


def minimum_replay_size(training: TrainingSpec, *, padded: bool = False) -> int:
    """Lower bound only. Windows overlap and real boundaries shorten n-step returns."""
    return training.batch_size + (0 if padded else training.sequence_length - 1)


def validate_replay(run: ResolvedRun, transitions: int) -> None:
    training = run.spec.training
    if (
        training.total_transitions <= training.warmup_transitions
        and not training.offline_pretrain_updates
    ):
        return
    padded = bool(getattr(run.sampler, "allow_padded_history", False))
    minimum = minimum_replay_size(training, padded=padded)
    capacity = getattr(run.replay_store, "capacity", None)
    if isinstance(capacity, int) and capacity < minimum:
        raise ValueError(f"Replay capacity {capacity} cannot reach the required {minimum} rows")
    validate = getattr(run.sampler, "validate_expert_pool", None)
    if callable(validate):
        validate(run.replay_store, training.batch_request(transition_count=transitions))
    if (
        not padded
        and not len(run.replay_store)
        and training.max_episode_steps < training.sequence_length
    ):
        raise ValueError(
            "max_episode_steps is shorter than the unpadded sequence_length. "
            "Enable allow_padded_history on PER or collect longer episodes."
        )


def replay_ready(run: ResolvedRun, transitions: int, *, offline: bool = False) -> bool:
    training = run.spec.training
    if not offline and transitions < training.warmup_transitions:
        return False
    if len(run.replay_store) < training.batch_size:
        return False
    can_sample = getattr(getattr(run, "sampler", None), "can_sample", None)
    if not callable(can_sample):
        # Retain conservative admission for plugins without a cardinality hook.
        return (
            len(run.replay_store)
            >= training.batch_size * training.sequence_length + training.n_step - 1
        )
    return bool(can_sample(run.replay_store, training.batch_request(transition_count=transitions)))


def check_update_credit(run: ResolvedRun, transitions: int, credit: float) -> None:
    """Fail visibly if a completed run could not spend its earned updates."""
    if credit < 1:
        return
    store = run.replay_store
    request = run.spec.training.batch_request(transition_count=transitions)
    longest: int | None = None
    eligible: int | None = None
    if isinstance(store, InMemoryReplayStore):
        longest = store.longest_episode()
        if request.sequence_length == 1:
            eligible = len(store.eligible_transition_ids(request.n_step))
    count = getattr(run.sampler, "eligible_count", None)
    if callable(count):
        eligible = count(store, request)
    raise RuntimeError(
        f"Replay starvation after {transitions} transitions: eligible={eligible}, "
        f"longest_episode={longest}, pending_credit={credit:g}. "
        "Check episode length, n-step horizons, demonstrations and padding."
    )
