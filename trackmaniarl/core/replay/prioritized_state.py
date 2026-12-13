"""Priority persistence and mutation for proportional replay."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from math import isfinite
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from trackmaniarl.core.data import PriorityUpdate, TransitionId
from trackmaniarl.core.replay import prioritized_index
from trackmaniarl.core.replay.store import _is_incremental_store

if TYPE_CHECKING:
    from trackmaniarl.core.replay.prioritized import PrioritizedSampler


_STATE_FORMAT = "array-per-v1"
_STATE_FIELDS = frozenset(
    {
        "format",
        "priorities",
        "slot_ids",
        "fallback_priorities",
        "maximum_priority",
        "rng",
    }
)


def update_priorities(sampler: PrioritizedSampler, update: PriorityUpdate) -> None:
    store = sampler._replay_store
    if store is None:
        return
    transaction = store.sampling_transaction() if _is_incremental_store(store) else nullcontext()
    with transaction, sampler._lock:
        for transition_id, priority in zip(update.transition_ids, update.priorities, strict=True):
            if store is not sampler._replay_store or not store.contains(transition_id):
                continue
            if sampler._tree is None:
                if transition_id not in sampler._fallback_priorities:
                    continue
            else:
                slot = transition_id % sampler._tree.size
                if sampler._slot_ids[slot] != transition_id or sampler._tree.leaves[slot] <= 0.0:
                    continue
            value = abs(float(priority)) + sampler.priority_epsilon
            if not isfinite(value):
                raise ValueError("PER priorities must be finite")
            # Future rows inherit the maximum. Bound mass by the full ring,
            # matching restore even while the replay is still filling.
            _validate_mass(sampler, value, sampler._tree.size if sampler._tree else len(store))
            sampler._maximum_priority = max(sampler._maximum_priority, value)
            if sampler._tree is None:
                sampler._fallback_priorities[transition_id] = value
                continue
            sampler._priorities[slot] = value
            prioritized_index._set_slot_weight(sampler, slot)


def _validate_mass(sampler: PrioritizedSampler, value: float, size: int) -> None:
    try:
        mass = value**sampler.alpha
    except OverflowError as exc:
        raise ValueError("PER priority produces an overflowing sampling weight") from exc
    if not mass > 0 or not isfinite(mass * sampler.elite_priority_boost * max(1, size)):
        raise ValueError("PER priority must yield a positive finite sampling weight")


def _synchronize_fallback(sampler: PrioritizedSampler, transition_ids: list[TransitionId]) -> None:
    active = set(transition_ids)
    sampler._fallback_priorities = {
        index: priority
        for index, priority in sampler._fallback_priorities.items()
        if index in active
    }
    maximum = max(sampler._fallback_priorities.values(), default=1.0)
    for index in active:
        sampler._fallback_priorities.setdefault(index, maximum)


def state_dict(sampler: PrioritizedSampler) -> dict[str, Any]:
    with sampler._lock:
        return {
            "format": _STATE_FORMAT,
            "priorities": sampler._priorities.copy(),
            "slot_ids": sampler._slot_ids.copy(),
            "fallback_priorities": dict(sampler._fallback_priorities),
            "maximum_priority": sampler._maximum_priority,
            "rng": sampler._rng.getstate(),
        }


def load_state_dict(sampler: PrioritizedSampler, state: Mapping[str, Any]) -> None:
    _validate_state(state)
    _load_array_state(sampler, state)
    _reset_runtime_index(sampler)
    sampler._rng.setstate(state["rng"])


def _validate_state(state: Mapping[str, Any]) -> None:
    missing = _STATE_FIELDS.difference(state)
    if missing:
        fields = ", ".join(sorted(missing))
        raise ValueError(f"prioritized replay checkpoint missing required fields: {fields}")
    if state["format"] != _STATE_FORMAT:
        raise ValueError(f"unsupported prioritized replay checkpoint format: {state['format']!r}")


def _load_array_state(sampler: PrioritizedSampler, state: Mapping[str, Any]) -> None:
    priorities = np.array(state["priorities"], dtype=np.float64)
    slots = np.array(state["slot_ids"], dtype=np.int64)
    if priorities.ndim != 1 or slots.shape != priorities.shape:
        raise ValueError("Invalid PER checkpoint array shape")
    if not np.all(np.isfinite(priorities)) or np.any(priorities[slots >= 0] <= 0):
        raise ValueError("Invalid PER checkpoint priorities")
    fallback = cast(Mapping[Any, Any], state["fallback_priorities"])
    restored = {int(key): float(value) for key, value in fallback.items()}
    maximum = float(state["maximum_priority"])
    if (
        not isfinite(maximum)
        or maximum <= 0
        or np.any(priorities > maximum)
        or any(not isfinite(p) or not 0 < p <= maximum for p in restored.values())
    ):
        raise ValueError("Invalid PER checkpoint priorities")
    _validate_mass(sampler, maximum, max(slots.size, len(restored)))
    sampler._priorities, sampler._slot_ids = priorities, slots
    sampler._fallback_priorities = restored
    sampler._maximum_priority = maximum


def _reset_runtime_index(sampler: PrioritizedSampler) -> None:
    sampler._replay_store = None
    sampler._active_count = 0
    sampler._elite_active_count = 0
    sampler._expert_active_count = 0
    sampler._tree = None
    sampler._uniform_tree = None
    sampler._expert_tree = None
    sampler._expert_uniform_tree = None
    sampler._non_expert_tree = None
    sampler._non_expert_uniform_tree = None
    sampler._replay_revision = None
    sampler._n_step = None
    sampler._sequence_length = None
