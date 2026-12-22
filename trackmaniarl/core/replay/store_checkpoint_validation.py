"""Structural validation for columnar replay checkpoints before publication."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from trackmaniarl.core.replay.store_index import _can_link
from trackmaniarl.core.replay.store_validation import replay_index, validate_info

if TYPE_CHECKING:
    from trackmaniarl.core.replay.store import InMemoryReplayStore


def validate_snapshot(state: Mapping[str, Any]) -> None:
    size = replay_index(state["size"], "size")
    capacity = replay_index(state["capacity"], "capacity")
    stop = replay_index(state["next_index"], "next_index")
    if not capacity or size > capacity or size > stop:
        raise ValueError("Invalid replay checkpoint size, capacity or next_index")
    _validate_metadata(state, range(stop - size, stop))
    if size:
        _validate_arrays(state, size)
        _validate_tree(state["observations"], size)
        _validate_tree(state["actions"], size)


def _validate_metadata(state: Mapping[str, Any], ids: range) -> None:
    names = state["episode_names"]
    if not isinstance(names, Mapping):
        raise ValueError("Replay episode_names must be a mapping")
    for code, name in names.items():
        replay_index(code, "episode code")
        if not isinstance(name, str):
            raise ValueError("Replay episode name must be a string")
    if len(set(names.values())) != len(names):
        raise ValueError("Duplicate replay episode names")
    for field in ("info", "next_overrides"):
        mapping = state[field]
        if not isinstance(mapping, Mapping):
            raise ValueError(f"Replay {field} must be a mapping")
        for key, value in mapping.items():
            if replay_index(key, "transition ID") not in ids:
                raise ValueError(f"Out-of-range replay {field} entry")
            if field == "info":
                validate_info(value)


def _validate_arrays(state: Mapping[str, Any], size: int) -> None:
    for name, dtype in (
        ("rewards", np.float64),
        ("terminated", np.bool_),
        ("truncated", np.bool_),
        ("episode_codes", np.int64),
        ("steps", np.int64),
        ("previous_ids", np.int64),
        ("next_ids", np.int64),
        ("sampling_pace", np.float32),
    ):
        array = state[name]
        if not isinstance(array, np.ndarray) or array.shape != (size,) or array.dtype != dtype:
            raise ValueError(f"Invalid replay checkpoint {name} column")
    if not np.all(np.isfinite(state["rewards"])) or not np.all(state["sampling_pace"] > 0):
        raise ValueError("Invalid replay rewards or sampling pace")
    if np.any(state["steps"] < -1) or np.any(state["episode_codes"] < -1):
        raise ValueError("Invalid replay step or episode code")
    for name in ("previous_ids", "next_ids"):
        # Eviction can leave historical links below the first live ID.
        if np.any(state[name] < -1) or np.any(state[name] >= state["next_index"]):
            raise ValueError(f"Invalid replay {name} links")


def _validate_tree(snapshot: Mapping[str, Any], size: int) -> None:
    if not isinstance(snapshot, Mapping) or not isinstance(snapshot.get("arrays"), list):
        raise ValueError("Invalid replay PyTree snapshot")
    arrays = snapshot["arrays"]
    leaves: list[tuple[Any, ...]] = []
    _tree_leaves(snapshot.get("spec"), leaves)
    if len(arrays) != len(leaves):
        raise ValueError("Invalid replay PyTree leaf count")
    for spec, array in zip(leaves, arrays, strict=True):
        if (
            not isinstance(array, np.ndarray)
            or not isinstance(spec[4], tuple)
            or array.shape != (size, *spec[4])
            or array.dtype.str != spec[3]
            or (spec[2] == "scalar" and spec[4] != ())
        ):
            raise ValueError("Invalid replay PyTree leaf shape or dtype")
        if spec[2] == "tensor":
            try:
                torch.from_numpy(np.empty(0, dtype=array.dtype))
            except (TypeError, ValueError) as error:
                raise ValueError("Invalid replay tensor dtype") from error


def _tree_leaves(spec: Any, leaves: list[tuple[Any, ...]]) -> None:
    if not isinstance(spec, tuple) or not spec:
        raise ValueError("Invalid replay PyTree spec")
    if spec[0] == "leaf" and len(spec) == 5:
        if (
            type(spec[1]) is not int
            or spec[1] != len(leaves)
            or spec[2] not in ("tensor", "ndarray", "scalar")
        ):
            raise ValueError("Invalid replay PyTree leaf")
        leaves.append(spec)
        return
    if spec[0] == "mapping" and len(spec) == 3:
        if (
            not isinstance(spec[1], tuple)
            or not isinstance(spec[2], tuple)
            or len(set(spec[1])) != len(spec[1])
            or len(spec[1]) != len(spec[2])
        ):
            raise ValueError("Invalid replay mapping keys")
        children = spec[2]
    elif spec[0] in ("tuple", "list") and len(spec) == 2 and isinstance(spec[1], tuple):
        children = spec[1]
    else:
        raise ValueError("Invalid replay PyTree structure")
    for child in children:
        _tree_leaves(child, leaves)


def validate_links(store: InMemoryReplayStore) -> None:
    for item in store.available_id_range():
        slot = item % store.capacity
        code = int(store._episode_codes[slot])
        if code >= 0 and code not in store._episode_names:
            raise ValueError("Unknown replay episode code")
        previous, following = int(store._previous_ids[slot]), int(store._next_ids[slot])
        if store.contains(previous) and store._next_ids[previous % store.capacity] != item:
            raise ValueError("Inconsistent replay predecessor")
        if store.contains(following):
            _validate_successor(store, item, following)
        elif item not in store._next_overrides:
            raise ValueError("Missing replay next observation")
        if item in store._next_overrides and not store._terminated[slot]:
            successor = store._next_overrides[item]
            if successor is None:
                raise ValueError("Missing nonterminal replay next observation")
            assert store._observations is not None
            try:
                store._observations.prepare(successor)
            except (TypeError, ValueError) as exc:
                raise ValueError("Invalid replay next observation") from exc


def _validate_successor(store: InMemoryReplayStore, item: int, following: int) -> None:
    slot = item % store.capacity
    target = following % store.capacity
    if store._previous_ids[target] != item or not _can_link(store, slot, target):
        raise ValueError("Inconsistent replay successor")
    if following <= item and (
        store._episode_codes[slot] < 0 or store._steps[slot] < 0 or store._steps[target] < 0
    ):
        raise ValueError("Reversed replay link without indexed steps")
