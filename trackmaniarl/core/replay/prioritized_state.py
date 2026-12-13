"""Priority persistence and mutation for proportional replay."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from math import isfinite
from random import Random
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
        pending: list[tuple[int, float]] = []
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
            prioritized_index.validate_mass(
                sampler, value, sampler._tree.size if sampler._tree else len(store)
            )
            pending.append((transition_id, value))
        for transition_id, value in pending:
            sampler._maximum_priority = max(sampler._maximum_priority, value)
            if sampler._tree is None:
                sampler._fallback_priorities[transition_id] = value
                continue
            slot = transition_id % sampler._tree.size
            sampler._priorities[slot] = value
            prioritized_index._set_slot_weight(sampler, slot)


def _synchronize_fallback(sampler: PrioritizedSampler, transition_ids: list[TransitionId]) -> None:
    active = set(transition_ids)
    prioritized_index.validate_mass(sampler, sampler._maximum_priority, len(active))
    sampler._fallback_priorities = {
        index: priority
        for index, priority in sampler._fallback_priorities.items()
        if index in active
    }
    maximum = sampler._maximum_priority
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
    rng = Random(0)
    rng.setstate(state["rng"])
    with sampler._lock:
        _load_array_state(sampler, state)
        _reset_runtime_index(sampler)
        sampler._rng = rng


def _validate_state(state: Mapping[str, Any]) -> None:
    missing = _STATE_FIELDS.difference(state)
    if missing:
        fields = ", ".join(sorted(missing))
        raise ValueError(f"prioritized replay checkpoint missing required fields: {fields}")
    if state["format"] != _STATE_FORMAT:
        raise ValueError(f"unsupported prioritized replay checkpoint format: {state['format']!r}")


def _load_array_state(sampler: PrioritizedSampler, state: Mapping[str, Any]) -> None:
    priorities = np.array(state["priorities"], dtype=np.float64)
    slots = np.array(state["slot_ids"])
    if slots.dtype != np.int64:
        raise ValueError("Invalid PER checkpoint slot identifiers")
    if priorities.ndim != 1 or slots.shape != priorities.shape:
        raise ValueError("Invalid PER checkpoint array shape")
    active_slots = np.flatnonzero(slots >= 0)
    if np.any(slots < -1) or (
        slots.size and np.any(slots[active_slots] % slots.size != active_slots)
    ):
        raise ValueError("Invalid PER checkpoint slot identifiers")
    if not np.all(np.isfinite(priorities)) or np.any(priorities[active_slots] <= 0):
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
    size = max(slots.size, len(restored))
    prioritized_index.validate_mass(sampler, maximum, size)
    if active_slots.size:
        prioritized_index.validate_mass(sampler, float(priorities[active_slots].min()), size)
    if restored:
        prioritized_index.validate_mass(sampler, min(restored.values()), size)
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
