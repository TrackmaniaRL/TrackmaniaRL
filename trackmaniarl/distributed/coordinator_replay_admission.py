"""Protect built-in replay from incompatible rows, including queued WAL writes."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import Any

from trackmaniarl.core.data import Transition
from trackmaniarl.core.replay.store import InMemoryReplayStore
from trackmaniarl.core.replay.store_index import validate_episode_transition
from trackmaniarl.core.replay.store_validation import ReplaySchema, validate_info
from trackmaniarl.distributed.coordinator_ingest import replay_info_for_transition
from trackmaniarl.distributed.coordinator_support import snapshot_value
from trackmaniarl.distributed.protocol import transition_from_wire


@dataclass(slots=True)
class _PendingEpisode:
    steps: set[int] = field(default_factory=set)
    unnumbered: int = 0
    endpoint: int | None = None

    def add(self, row: Transition) -> None:
        if row.step is None:
            if self.steps:
                raise ValueError("Cannot mix numbered and unnumbered steps in a replay episode")
            self.unnumbered += 1
            return
        if self.unnumbered:
            raise ValueError("Cannot mix numbered and unnumbered steps in a replay episode")
        if row.step in self.steps:
            raise ValueError("duplicate replay episode step")
        if self.endpoint is not None and row.step > self.endpoint:
            raise ValueError("Replay step follows the episode endpoint")
        if row.terminated or row.truncated:
            if self.steps and max(self.steps) > row.step:
                raise ValueError("Replay endpoint precedes an existing step")
            self.endpoint = row.step
        self.steps.add(row.step)

    def remove(self, row: Transition) -> None:
        if row.step is None:
            self.unnumbered -= 1
        else:
            self.steps.remove(row.step)
            if row.step == self.endpoint:
                self.endpoint = None


class ReplayAdmission:
    """Reserve identities and capacity until ingest or cancellation."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._pending: dict[str, _PendingEpisode] = defaultdict(_PendingEpisode)
        self._schema: ReplaySchema | None = None
        self._rows = 0
        self._demos = 0

    def reserve(
        self, store: object, items: Sequence[Mapping[str, Any]], *, pipeline: object | None = None
    ) -> list[Transition] | None:
        if not isinstance(store, InMemoryReplayStore) or not items:
            return None
        rows = [transition_from_wire(item) for item in items]
        if callable(getattr(pipeline, "replay_info", None)):
            # An extension can add demo flags or sampling metadata. Check the
            # same projection as ingest, outside both locks and on owned input.
            for index, row in enumerate(rows):
                validate_info(row.info)
                info = replay_info_for_transition(snapshot_value(row.info), pipeline=pipeline)
                rows[index] = replace(row, info=info)
        with self._lock, store.sampling_transaction():
            schema = (
                self._schema or store.validation_schema() or ReplaySchema.from_transition(rows[0])
            )
            reserved: list[Transition] = []
            try:
                for row in rows:
                    schema.validate(row)
                    validate_episode_transition(store, row, single_endpoint=True)
                    if row.episode_id is not None:
                        self._pending[row.episode_id].add(row)
                    self._rows += 1
                    self._demos += int(row.info.get("is_demo", False))
                    reserved.append(row)
                store.validate_online_capacity(self._rows, pending_demos=self._demos)
            except Exception:
                self._release(reserved)
                raise
            self._schema = schema
            return reserved

    def cancel(self, rows: list[Transition] | None) -> None:
        if rows is not None:
            with self._lock:
                self._release(rows)

    def _release(self, rows: list[Transition]) -> None:
        for row in rows:
            self._rows -= 1
            self._demos -= int(row.info.get("is_demo", False))
            if row.episode_id is not None:
                episode = self._pending[row.episode_id]
                episode.remove(row)
                if not episode.steps and not episode.unnumbered:
                    del self._pending[row.episode_id]
        if not self._rows:
            self._schema = None

    def append(self, store: Any, rows: list[Transition]) -> None:
        with self._lock:
            for row in rows:
                store.append(row)
            # Startup recovery runs before any reservations exist.
            if self._rows:
                self._release(rows)
