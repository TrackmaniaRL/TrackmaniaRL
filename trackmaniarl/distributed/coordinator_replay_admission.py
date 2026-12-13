"""Protect built-in replay from incompatible rows, including queued WAL writes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from threading import Lock
from typing import Any

from trackmaniarl.core.data import Transition
from trackmaniarl.core.replay.store import InMemoryReplayStore
from trackmaniarl.core.replay.store_validation import ReplaySchema
from trackmaniarl.distributed.protocol import transition_from_wire

_Key = tuple[str, int]


class ReplayAdmission:
    """Reserve identities until replay contains the row or admission fails."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._pending: set[_Key] = set()
        self._schema: ReplaySchema | None = None
        self._reservations = 0

    def reserve(self, store: object, items: Sequence[Mapping[str, Any]]) -> set[_Key] | None:
        if not isinstance(store, InMemoryReplayStore) or not items:
            return None
        rows = [transition_from_wire(item) for item in items]
        with self._lock:
            schema = (
                self._schema or store.validation_schema() or ReplaySchema.from_transition(rows[0])
            )
            keys: set[_Key] = set()
            for row in rows:
                schema.validate(row)
                if row.step is None or row.episode_id is None:
                    continue
                key = (row.episode_id, row.step)
                if key in keys or key in self._pending or store.contains_episode_step(*key):
                    raise ValueError("duplicate replay episode step")
                keys.add(key)
            self._schema = schema
            self._pending.update(keys)
            self._reservations += 1
            return keys

    def cancel(self, keys: set[_Key] | None) -> None:
        if keys is not None:
            with self._lock:
                self._release(keys)

    def _release(self, keys: set[_Key]) -> None:
        self._pending.difference_update(keys)
        self._reservations -= 1
        if not self._reservations:
            self._schema = None

    def append(self, store: Any, rows: list[Transition]) -> None:
        with self._lock:
            for row in rows:
                store.append(row)
            if rows and self._reservations:
                self._release(
                    {
                        (row.episode_id, row.step)
                        for row in rows
                        if row.step is not None and row.episode_id is not None
                    }
                )
