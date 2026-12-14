"""Checkpoint persistence for in-memory replay."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from trackmaniarl.core.pytree import tree_snapshot
from trackmaniarl.core.replay.store_checkpoint_validation import validate_links, validate_snapshot
from trackmaniarl.core.replay.store_index import has_complete_prefix
from trackmaniarl.core.replay.store_pace import validate_episode_sampling_paces
from trackmaniarl.core.replay.store_support import _is_demo, _TreeColumns
from trackmaniarl.core.replay.store_validation import replay_index

if TYPE_CHECKING:
    from trackmaniarl.core.replay.store import InMemoryReplayStore


_STATE_FORMAT = "columnar-v2"
_BASE_STATE_FIELDS = frozenset(
    {
        "format",
        "capacity",
        "size",
        "next_index",
        "episode_names",
        "episode_sampling_paces",
        "completed_prefixes",
        "evicted_endpoints",
        "next_overrides",
        "info",
    }
)
_POPULATED_STATE_FIELDS = frozenset(
    {
        "observations",
        "actions",
        "rewards",
        "terminated",
        "truncated",
        "episode_codes",
        "steps",
        "previous_ids",
        "next_ids",
        "sampling_pace",
    }
)


@dataclass(frozen=True, slots=True)
class _TreeRestore:
    name: str
    slots: np.ndarray[Any, np.dtype[np.int64]]


def state_dict(store: InMemoryReplayStore) -> dict[str, Any]:
    with store._lock:
        empty = _empty_state(store)
        if store._observations is None or store._actions is None:
            return empty
        return _populated_state(store, empty)


def _empty_state(store: InMemoryReplayStore) -> dict[str, Any]:
    return {
        "format": _STATE_FORMAT,
        "capacity": store.capacity,
        "size": store._size,
        "next_index": store._next_index,
        "episode_names": dict(store._episode_names),
        "completed_prefixes": dict(store._completed_prefixes),
        "evicted_endpoints": {
            code: step
            for code, step in store._episode_terminal_steps.items()
            if step not in store._episode_steps[code]
        },
        "episode_sampling_paces": {**store._episode_sampling_paces, **store._pending_paces},
        "next_overrides": tree_snapshot(store._next_overrides),
        "info": tree_snapshot(store._info),
    }


def _populated_state(store: InMemoryReplayStore, empty: dict[str, Any]) -> dict[str, Any]:
    assert store._observations is not None
    assert store._actions is not None
    slots = store._snapshot_slots()
    arrays = _snapshot_arrays(store, slots)
    return {
        **empty,
        "observations": store._observations.snapshot(slots),
        "actions": store._actions.snapshot(slots),
        **arrays,
    }


def _snapshot_arrays(
    store: InMemoryReplayStore, slots: slice | np.ndarray[Any, np.dtype[np.int64]]
) -> dict[str, np.ndarray[Any, Any]]:
    names = (
        "rewards",
        "terminated",
        "truncated",
        "episode_codes",
        "steps",
        "previous_ids",
        "next_ids",
        "sampling_pace",
    )
    return {
        name: np.array(getattr(store, f"_{name}")[slots], copy=True, order="C") for name in names
    }


def _snapshot_slots(
    store: InMemoryReplayStore,
) -> slice | np.ndarray[Any, np.dtype[np.int64]]:
    first_id = store._next_index - store._size
    first_slot = first_id % store.capacity
    if first_slot + store._size <= store.capacity:
        return slice(first_slot, first_slot + store._size)
    ids = np.arange(first_id, store._next_index, dtype=np.int64)
    return ids % store.capacity


def load_state_dict(store: InMemoryReplayStore, state: Mapping[str, Any]) -> None:
    from trackmaniarl.core.replay.store import InMemoryReplayStore

    _validate_state(state)
    validate_snapshot(state)
    _validate_checkpoint_capacity(store, int(state["capacity"]))
    # Stage only the destination columns. Keep the existing lock and revision
    # so readers either see the old store or a completely validated snapshot.
    candidate = InMemoryReplayStore(store.capacity)
    candidate._size = int(state["size"])
    candidate._next_index = int(state["next_index"])
    if candidate._size:
        _restore_entries(candidate, state)
    _restore_metadata(candidate, state)
    validate_links(candidate)
    _rebuild_row_indexes(candidate)
    _restore_episode_boundaries(candidate, state)
    with store._lock:
        for name, value in vars(candidate).items():
            if name not in {"_lock", "_revision", "_changes"}:
                setattr(store, name, value)
        store._revision += 1
        store._changes.clear()


def _validate_state(state: Mapping[str, Any]) -> None:
    _require_fields(state, _BASE_STATE_FIELDS, "replay checkpoint")
    state_format = state["format"]
    if state_format != _STATE_FORMAT:
        raise ValueError(f"unsupported replay checkpoint format: {state['format']!r}")
    validate_episode_sampling_paces(state["episode_sampling_paces"])
    if int(state["size"]):
        _require_fields(state, _POPULATED_STATE_FIELDS, "populated replay checkpoint")


def _require_fields(state: Mapping[str, Any], required: frozenset[str], label: str) -> None:
    missing = required.difference(state)
    if missing:
        raise ValueError(f"{label} missing required fields: {', '.join(sorted(missing))}")


def _validate_checkpoint_capacity(store: InMemoryReplayStore, capacity: int) -> None:
    if capacity > store.capacity:
        raise ValueError(
            f"Replay checkpoint capacity {capacity} exceeds configured capacity {store.capacity}"
        )


def _restore_entries(store: InMemoryReplayStore, state: Mapping[str, Any]) -> None:
    ids = np.arange(
        store._next_index - store._size,
        store._next_index,
        dtype=np.int64,
    )
    slots = ids % store.capacity
    store._ids[slots] = ids
    store._observations = _restore_tree(store, state, _TreeRestore("observations", slots))
    store._actions = _restore_tree(store, state, _TreeRestore("actions", slots))
    _restore_numeric_columns(store, state, slots)
    store._sampling_pace[slots] = state["sampling_pace"]


def _restore_numeric_columns(
    store: InMemoryReplayStore, state: Mapping[str, Any], slots: np.ndarray[Any, Any]
) -> None:
    names = (
        "rewards",
        "terminated",
        "truncated",
        "episode_codes",
        "steps",
        "previous_ids",
        "next_ids",
    )
    for name in names:
        getattr(store, f"_{name}")[slots] = state[name]


def _restore_tree(
    store: InMemoryReplayStore,
    state: Mapping[str, Any],
    request: _TreeRestore,
) -> _TreeColumns:
    return _TreeColumns.restore(
        store.capacity,
        cast(Mapping[str, Any], state[request.name]),
        request.slots,
    )


def _restore_metadata(store: InMemoryReplayStore, state: Mapping[str, Any]) -> None:
    names = cast(Mapping[Any, Any], state["episode_names"])
    store._episode_names = {int(code): str(name) for code, name in names.items()}
    store._episode_codes_by_name = {name: code for code, name in store._episode_names.items()}
    store._next_episode_code = max(store._episode_names, default=-1) + 1
    for episode_id, pace in state["episode_sampling_paces"].items():
        if episode_id in store._episode_codes_by_name:
            store._episode_sampling_paces[episode_id] = pace
        else:
            store._pending_paces[episode_id] = pace
            if len(store._pending_paces) > state["capacity"]:
                raise ValueError("Replay checkpoint has too many pending pace labels")
    # The caller may retain and mutate the checkpoint after restoration.
    store._next_overrides = tree_snapshot(state["next_overrides"])
    store._info = tree_snapshot(state["info"])


def _rebuild_row_indexes(store: InMemoryReplayStore) -> None:
    for transition_id in store.available_id_range():
        slot = transition_id % store.capacity
        is_demo = _is_demo(store._info.get(transition_id, {}))
        store._demo_flags[slot] = is_demo
        store._demo_count += int(is_demo)
        code = int(store._episode_codes[slot])
        if code < 0:
            continue
        store._episode_refcounts[code] = store._episode_refcounts.get(code, 0) + 1
        step = int(store._steps[slot])
        if step < 0:
            continue
        steps = store._episode_steps.setdefault(code, {})
        if step in steps:
            raise ValueError("Duplicate episode step in replay checkpoint")
        steps[step] = transition_id
        if store._terminated[slot] or store._truncated[slot]:
            store._episode_terminal_steps[code] = step
    if store._episode_refcounts.keys() != store._episode_names.keys():
        raise ValueError("Unreferenced episode name in replay checkpoint")
    for code, steps in store._episode_steps.items():
        if len(steps) != store._episode_refcounts[code]:
            raise ValueError("Mixed numbered and unnumbered steps in replay checkpoint")


def _restore_episode_boundaries(store: InMemoryReplayStore, state: Mapping[str, Any]) -> None:
    """Rebuild completed ranges and sparse episodes whose endpoint left the ring."""
    prefixes = state["completed_prefixes"]
    if not isinstance(prefixes, Mapping):
        raise ValueError("Replay completed_prefixes must be a mapping")
    available_evictions = store._next_index - store._size
    for key, value in prefixes.items():
        code = replay_index(key, "episode code")
        endpoint = replay_index(value, "completed endpoint")
        if code not in store._episode_steps or endpoint >= state["capacity"]:
            raise ValueError("Invalid completed replay episode")
        available_evictions -= _restore_completed_episode(store, code, endpoint)
        if available_evictions < 0:
            raise ValueError("Completed replay episodes exceed the available history")
    _restore_evicted_endpoints(store, state["evicted_endpoints"], available_evictions)
    if any(has_complete_prefix(store, code) for code in store._episode_terminal_steps):
        raise ValueError("Replay checkpoint is missing a completed episode prefix")


def _restore_evicted_endpoints(
    store: InMemoryReplayStore, endpoints: object, available_evictions: int
) -> None:
    if not isinstance(endpoints, Mapping) or len(endpoints) > available_evictions:
        raise ValueError("Invalid evicted replay endpoints")
    for key, value in endpoints.items():
        code = replay_index(key, "episode code")
        endpoint = replay_index(value, "evicted endpoint")
        if (
            code not in store._episode_steps
            or code in store._episode_terminal_steps
            or endpoint in store._episode_steps[code]
            or endpoint <= store._completed_prefixes.get(code, -1)
        ):
            raise ValueError("Evicted replay endpoint conflicts with episode history")
        store._episode_terminal_steps[code] = endpoint


def _restore_completed_episode(store: InMemoryReplayStore, code: int, endpoint: int) -> int:
    """Keep later disconnected fragments indexed and count the evicted steps."""
    steps = store._episode_steps[code]
    covered = [step for step in steps if step <= endpoint]
    for step in covered:
        slot = steps.pop(step) % store.capacity
        if store._demo_flags[slot]:
            raise ValueError("Completed replay prefix contains a protected demonstration")
        if step == endpoint and not (store._terminated[slot] or store._truncated[slot]):
            raise ValueError("Completed replay episode has a nonterminal endpoint")
    if not steps:
        del store._episode_steps[code]
    terminal = store._episode_terminal_steps.get(code)
    if terminal is not None and terminal <= endpoint:
        del store._episode_terminal_steps[code]
    store._completed_prefixes[code] = endpoint
    return endpoint + 1 - len(covered)
