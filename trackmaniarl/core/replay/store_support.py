"""Contracts and column storage used by in-memory replay."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from numbers import Number
from typing import Any, Protocol, TypeGuard

import numpy as np
import torch

from trackmaniarl.core.contracts import ReplayStore
from trackmaniarl.core.data import Transition, TransitionId
from trackmaniarl.core.pytree import tree_snapshot


@dataclass(frozen=True, slots=True)
class _ReplayChange:
    appended: TransitionId | None
    evicted: TransitionId | None
    evicted_previous: TransitionId | None
    evicted_next: TransitionId | None
    reclassified: tuple[TransitionId, ...] = ()


class _IncrementalReplayStore(Protocol):
    """Optional high-throughput hooks supplied by ``InMemoryReplayStore``."""

    capacity: int

    def append(self, transition: Transition) -> TransitionId: ...

    def get(self, transition_ids: list[TransitionId]) -> list[Transition]: ...

    def available_ids(self) -> list[TransitionId]: ...

    def contains(self, transition_id: TransitionId) -> bool: ...

    def __len__(self) -> int: ...

    def eligible_transition_ids(self, n_step: int) -> list[TransitionId]: ...

    def is_n_step_eligible(self, transition_id: TransitionId, n_step: int) -> bool: ...

    def affected_n_step_starts(
        self, transition_id: TransitionId, n_step: int
    ) -> list[TransitionId]: ...

    def n_step_ids(self, transition_id: TransitionId, n_step: int) -> list[TransitionId]: ...

    def history_ids(
        self, transition_id: TransitionId, sequence_length: int
    ) -> list[TransitionId]: ...

    def next_history_observations(
        self, transition_id: TransitionId, n_step: int, sequence_length: int
    ) -> list[Any]: ...

    def sampling_pace_s(self, transition_id: TransitionId) -> float: ...

    def demo_flags(self, transition_ids: list[TransitionId]) -> list[bool]: ...

    def changes_since(self, revision: int | None) -> tuple[int, list[_ReplayChange] | None]: ...

    def sampling_transaction(self) -> AbstractContextManager[None]: ...


def _is_incremental_store(store: ReplayStore) -> TypeGuard[_IncrementalReplayStore]:
    return all(
        callable(getattr(store, name, None))
        for name in (
            "changes_since",
            "eligible_transition_ids",
            "is_n_step_eligible",
            "affected_n_step_starts",
            "n_step_ids",
            "history_ids",
            "sampling_transaction",
        )
    ) and isinstance(getattr(store, "capacity", None), int)


class _TreeColumns:
    """Fixed-shape numeric PyTree stored in contiguous capacity-first arrays."""

    def __init__(self, capacity: int, example: Any) -> None:
        self.capacity = capacity
        self.arrays: list[np.ndarray[Any, Any]] = []
        self.spec = self._build(example)

    def _build(self, value: Any) -> Any:
        if isinstance(value, Mapping):
            return (
                "mapping",
                tuple(value),
                tuple(self._build(value[key]) for key in value),
            )
        if isinstance(value, tuple):
            return ("tuple", tuple(self._build(item) for item in value))
        if isinstance(value, list):
            return ("list", tuple(self._build(item) for item in value))
        array, leaf_kind = self._leaf(value)
        index = len(self.arrays)
        self.arrays.append(np.empty((self.capacity, *array.shape), dtype=array.dtype))
        return ("leaf", index, leaf_kind, array.dtype.str, array.shape)

    @staticmethod
    def _leaf(value: Any) -> tuple[np.ndarray[Any, Any], str]:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy(), "tensor"
        if isinstance(value, np.ndarray):
            return value, "ndarray"
        if isinstance(value, (Number, np.generic)):
            return np.asarray(value), "scalar"
        raise TypeError(
            "Array replay PyTrees require tensor, ndarray, or numeric leaves; "
            f"got {type(value).__name__}"
        )

    def schema(self) -> _TreeColumns:
        result = _TreeColumns.__new__(_TreeColumns)
        result.capacity = 0
        result.spec = self.spec
        result.arrays = [array[:0].copy() for array in self.arrays]
        return result

    def prepare(self, value: Any) -> list[np.ndarray[Any, Any]]:
        """Check the entire row before any live column or index can be replaced."""
        leaves: list[np.ndarray[Any, Any]] = []
        self._prepare_node(self.spec, value, leaves)
        return leaves

    def write(self, slot: int, leaves: list[np.ndarray[Any, Any]]) -> None:
        for column, leaf in zip(self.arrays, leaves, strict=True):
            column[slot] = leaf

    def _prepare_node(self, spec: Any, value: Any, leaves: list[np.ndarray[Any, Any]]) -> None:
        kind = spec[0]
        if kind == "mapping":
            if not isinstance(value, Mapping) or tuple(value) != spec[1]:
                raise TypeError("Replay PyTree mapping structure changed after allocation")
            for key, child in zip(spec[1], spec[2], strict=True):
                self._prepare_node(child, value[key], leaves)
            return
        if kind in {"tuple", "list"}:
            expected = tuple if kind == "tuple" else list
            if not isinstance(value, expected) or len(value) != len(spec[1]):
                raise TypeError(f"Replay PyTree {kind} structure changed after allocation")
            for child, item in zip(spec[1], value, strict=True):
                self._prepare_node(child, item, leaves)
            return
        array, _ = self._leaf(value)
        if array.shape != spec[4] or array.dtype != self.arrays[spec[1]].dtype:
            raise TypeError("Replay PyTree leaf shape or dtype changed after allocation")
        # An object array's data buffer contains references, so assigning it
        # directly would retain ownership of mutable caller-supplied elements.
        leaves.append(tree_snapshot(array) if array.dtype.hasobject else array)

    def read(self, slot: int) -> Any:
        return self._read_node(self.spec, slot)

    def read_owned(self, slot: int) -> Any:
        """Copy column leaves directly, without constructing then cloning tensor views."""
        return self._read_node(self.spec, slot, owned=True)

    def _read_node(self, spec: Any, slot: int, *, owned: bool = False) -> Any:
        kind = spec[0]
        if kind == "mapping":
            return {
                key: self._read_node(child, slot, owned=owned)
                for key, child in zip(spec[1], spec[2], strict=True)
            }
        if kind == "tuple":
            return tuple(self._read_node(child, slot, owned=owned) for child in spec[1])
        if kind == "list":
            return [self._read_node(child, slot, owned=owned) for child in spec[1]]
        value = self.arrays[spec[1]][slot]
        if spec[2] == "tensor":
            # Indexing a scalar tensor column returns a NumPy scalar. Restore
            # its zero-dimensional shape before converting it back to a tensor.
            array = np.array(value, copy=True, order="C") if owned else np.asarray(value)
            return torch.from_numpy(array)
        if spec[2] == "ndarray":
            # Indexed 0-D records are writable np.void views even without object fields.
            if spec[4] == ():
                value = self.arrays[spec[1]][slot : slot + 1].reshape(())
            if self.arrays[spec[1]].dtype.hasobject:
                return tree_snapshot(value) if owned else value
            return value.copy(order="C") if owned and isinstance(value, np.ndarray) else value
        # Reinserted demonstrations must still fit the original column. Converting
        # e.g. np.int32 or np.float32 to a Python number would widen its dtype.
        if type(value) in (np.int64, np.float64, np.complex128, np.bool_):
            return value.item()
        if owned and isinstance(value, (np.void, np.ndarray)):
            return tree_snapshot(value)
        return value

    def snapshot(self, slots: slice | np.ndarray[Any, np.dtype[np.int64]]) -> dict[str, Any]:
        return {
            "spec": self.spec,
            "arrays": [
                tree_snapshot(array[slots])
                if array.dtype.hasobject
                else np.array(array[slots], copy=True, order="C")
                for array in self.arrays
            ],
        }

    @classmethod
    def restore(
        cls,
        capacity: int,
        snapshot: Mapping[str, Any],
        slots: np.ndarray[Any, np.dtype[np.int64]],
    ) -> _TreeColumns:
        value = cls.__new__(cls)
        value.capacity = capacity
        value.spec = snapshot["spec"]
        packed = list(snapshot["arrays"])
        value.arrays = [
            np.empty((capacity, *array.shape[1:]), dtype=array.dtype) for array in packed
        ]
        for target, source in zip(value.arrays, packed, strict=True):
            target[slots] = tree_snapshot(source) if source.dtype.hasobject else source
        return value


def _is_demo(info: Mapping[str, Any]) -> bool:
    flag = info.get("is_demo", False)
    if not isinstance(flag, (bool, np.bool_)):
        raise ValueError("Replay is_demo must be boolean")
    return bool(flag)


def has_episode_id(store: _IncrementalReplayStore, candidate: TransitionId) -> bool:
    check = getattr(store, "has_episode_id", None)
    if callable(check):
        return bool(check(candidate))
    return store.get([candidate])[0].episode_id is not None
