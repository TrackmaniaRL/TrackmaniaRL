"""Validate a local trainer's counters before loading learner or replay state."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from math import isclose, isfinite
from typing import Any

from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.training.support import restored_training_run_id

_INTEGER_KEYS = frozenset({"transitions", "updates", "episodes", "next_episode_index"})
_COUNTER_KEYS = _INTEGER_KEYS | {"fractional_updates"}


def validate_local_progress(spec: RunSpec, learner: object, state: Mapping[str, Any]) -> str:
    """Check local resume and inference export against the same learner clock."""
    identifier = restored_training_run_id(state, spec)
    counters = state.get("counters")
    if not isinstance(counters, Mapping):
        raise ValueError("Training checkpoint is missing counters")
    if counters.keys() != _COUNTER_KEYS:
        missing = _COUNTER_KEYS - counters.keys()
        unexpected = counters.keys() - _COUNTER_KEYS
        raise ValueError(
            f"Training checkpoint counter keys differ: missing={sorted(missing)}, "
            f"unexpected={sorted(map(str, unexpected))}"
        )
    for name in _INTEGER_KEYS:
        value = counters[name]
        if type(value) is not int or not 0 <= value < 2**63:
            raise ValueError(f"Training checkpoint {name} must be a nonnegative integer")
    credit = counters["fractional_updates"]
    if type(credit) not in (int, float) or not 0 <= credit < 2**63 or not isfinite(credit):
        raise ValueError("Training checkpoint fractional_updates must be finite and nonnegative")
    if counters["transitions"] > spec.training.total_transitions:
        raise ValueError("Training checkpoint exceeds total_transitions")
    if not counters["episodes"] <= counters["next_episode_index"] <= counters["transitions"]:
        raise ValueError("Training checkpoint episodes or next_episode_index are inconsistent")
    if getattr(learner, "on_policy", False):
        # A local PPO checkpoint has no pending rollout to replay. Resuming
        # can skip an unfinished episode, so next_episode_index may be larger.
        if credit:
            raise ValueError("on-policy checkpoint has pending updates without a rollout")
        if counters["updates"] * spec.training.sequence_length != counters["transitions"]:
            raise ValueError("Training checkpoint updates do not match complete rollouts")
    else:
        _check_online_credit(spec, counters)
    validate_learner_clock(learner, state.get("learner"), counters)
    return identifier


def _check_online_credit(spec: RunSpec, counters: Mapping[str, Any]) -> None:
    if counters["next_episode_index"] != counters["episodes"]:
        raise ValueError("Training checkpoint next_episode_index must match episodes")
    transitions = max(0, counters["transitions"] - spec.training.warmup_transitions)
    earned = float(Decimal(str(spec.training.updates_per_transition)) * transitions)
    credit = counters["fractional_updates"]
    total = counters["updates"] + credit
    # In non-strict mode overflow above the cap can have been discarded on
    # earlier collection cycles. A pending balance >= 1 is valid mid-cycle.
    floor = earned
    if not spec.distributed.strict_update_budget:
        cap = spec.distributed.max_update_credit
        if credit > cap:
            raise ValueError("Training checkpoint fractional_updates exceeds max_update_credit")
        floor = min(earned, cap)
    if floor <= total <= earned:
        return
    nearest_limit = floor if total < floor else earned
    if not isclose(total, nearest_limit, rel_tol=1e-12, abs_tol=1e-9):
        raise ValueError("Training checkpoint updates and fractional_updates exceed or lose credit")


def validate_learner_clock(learner: object, state: object, counters: Mapping[str, Any]) -> None:
    """Verify local learner progress independently of the evaluation configuration."""
    # Plugins opt in by declaring the trainer counter and matching state path.
    # A field named update_count alone need not mean trainer iterations.
    progress = getattr(learner, "checkpoint_progress", None)
    if progress is None:
        return
    counter, *path = progress
    for name in path:
        state = state.get(name) if isinstance(state, Mapping) else None
    if type(state) is not int or state != counters.get(counter):
        raise ValueError(f"Training checkpoint {counter} differs from learner {'.'.join(path)}")
