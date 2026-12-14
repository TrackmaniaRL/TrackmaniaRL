"""Replay sampling with an explicit demonstration ratio."""

from __future__ import annotations

import random
from bisect import bisect_left
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from decimal import Decimal
from math import ceil, floor
from typing import Any, NotRequired, TypedDict, Unpack

from trackmaniarl.core.contracts import ReplayStore
from trackmaniarl.core.data import BatchRequest, PriorityUpdate, TrainingBatch
from trackmaniarl.core.replay.batches import (
    _BatchBuild,
    _collate_materialized_batch,
    _eligible_n_step_ids,
    _materialize_batch,
)
from trackmaniarl.core.replay.store import InMemoryReplayStore, _is_demo
from trackmaniarl.core.replay.store_support import _ReplayChange


class DemoMixSampler:
    """Uniform sampler with explicit, bounded demonstration mixing."""

    supports_sequence_sampling = False

    def __init__(self, pipeline: Any, seed: int = 0, **options: Unpack[_DemoMixOptions]) -> None:
        config = _DemoMixConfig.from_options(options)
        if not 0.0 <= config.min_demo_fraction <= config.max_demo_fraction <= 1.0:
            raise ValueError("demo fractions must satisfy 0 <= min <= max <= 1")
        self.pipeline = pipeline
        self.min_demo_fraction = config.min_demo_fraction
        self.max_demo_fraction = config.max_demo_fraction
        self._rng = random.Random(seed)
        self._index: _DemoIndex | None = None

    def _bounds(self, batch_size: int) -> tuple[int, int]:
        # Preserve decimal configuration boundaries such as 0.14 * 100 = 14.
        return (
            ceil(Decimal(str(self.min_demo_fraction)) * batch_size),
            floor(Decimal(str(self.max_demo_fraction)) * batch_size),
        )

    def validate_expert_pool(self, store: ReplayStore, request: BatchRequest) -> None:
        minimum, maximum = self._bounds(request.batch_size)
        if minimum > maximum:
            raise ValueError("No integer demo count satisfies the configured fractions")
        if minimum and len(self._pools(store, request).demos) < minimum:
            raise ValueError(f"Need {minimum} eligible demonstrations before training")

    def can_sample(self, store: ReplayStore, request: BatchRequest) -> bool:
        if request.sequence_length != 1 or len(store) < request.batch_size:
            return False
        minimum, maximum = self._bounds(request.batch_size)
        if minimum > maximum:
            return False

        partition = self._pools(store, request)
        demos = len(partition.demos)
        return demos >= minimum and len(partition.online) >= request.batch_size - min(
            demos, maximum
        )

    def _pools(self, store: ReplayStore, request: BatchRequest) -> _DemoPartition:
        if type(store) is not InMemoryReplayStore:
            return self._partition(store, _eligible_n_step_ids(store, request))
        with store.sampling_transaction():
            index = self._index
            if index is None or index.store is not store or index.n_step != request.n_step:
                index = _DemoIndex(store, request.n_step)
                self._index = index
            revision, changes = store.changes_since(index.revision)
            if changes is None:
                index.pools = self._partition(store, _eligible_n_step_ids(store, request))
            else:
                index.update(changes)
            index.revision = revision
            assert index.pools is not None
            return index.pools

    def sample(self, store: ReplayStore, request: BatchRequest) -> TrainingBatch:
        if request.sequence_length != 1:
            raise ValueError("DemoMixSampler supports sequence_length=1")
        transaction = (
            store.sampling_transaction() if type(store) is InMemoryReplayStore else nullcontext()
        )
        with transaction:
            partition = self._pools(store, request)
            total = len(partition.demos) + len(partition.online)
            if total < request.batch_size:
                raise RuntimeError(f"Need {request.batch_size} transitions, replay has {total}")
            chosen, demo_count = self._choose(partition, request.batch_size)
            self._rng.shuffle(chosen)
            metadata = {"sampling": "demo_mix", "demo_fraction": demo_count / request.batch_size}
            build = _BatchBuild(store, self.pipeline, chosen, request, metadata=metadata)
            materialized = _materialize_batch(build)
        return _collate_materialized_batch(build, materialized)

    def _partition(self, store: ReplayStore, transition_ids: list[int]) -> _DemoPartition:
        flags = getattr(store, "demo_flags", None)
        demo_flags = (
            flags(transition_ids)
            if callable(flags)
            else [_is_demo(value.info) for value in store.get(transition_ids)]
        )
        demos: list[int] = []
        online: list[int] = []
        for item, demo in zip(transition_ids, demo_flags, strict=True):
            (demos if demo else online).append(item)
        return _DemoPartition(_IdPool(demos), _IdPool(online))

    def _choose(self, partition: _DemoPartition, batch_size: int) -> tuple[list[int], int]:
        minimum, maximum = self._bounds(batch_size)
        if minimum > maximum:
            raise RuntimeError("No integer demo count satisfies the configured fractions")
        demo_count = min(maximum, len(partition.demos))
        if demo_count < minimum:
            raise RuntimeError(
                f"Need {minimum} demo transitions for this batch, replay has {len(partition.demos)}"
            )
        online_count = batch_size - demo_count
        if len(partition.online) < online_count:
            raise RuntimeError(
                f"Need {online_count} online transitions, replay has {len(partition.online)}"
            )
        chosen = partition.demos.sample(self._rng, demo_count)
        chosen.extend(partition.online.sample(self._rng, online_count))
        return chosen, demo_count

    def update_priorities(self, update: PriorityUpdate) -> None:
        del update

    def state_dict(self) -> dict[str, Any]:
        return {"rng": self._rng.getstate()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._rng.setstate(state["rng"])
        self._index = None


class _DemoMixOptions(TypedDict):
    min_demo_fraction: NotRequired[float]
    max_demo_fraction: NotRequired[float]


@dataclass(frozen=True, slots=True)
class _DemoMixConfig:
    min_demo_fraction: float
    max_demo_fraction: float

    @classmethod
    def from_options(cls, options: _DemoMixOptions) -> _DemoMixConfig:
        return cls(
            min_demo_fraction=options.get("min_demo_fraction", 0.0),
            max_demo_fraction=options.get("max_demo_fraction", 1.0),
        )


@dataclass(frozen=True, slots=True)
class _DemoPartition:
    demos: _IdPool
    online: _IdPool


@dataclass(slots=True)
class _IdPool:
    """FIFO order makes a warm cache draw the same IDs as a rebuilt checkpoint."""

    ids: list[int]
    start: int = 0

    def __len__(self) -> int:
        return len(self.ids) - self.start

    def sample(self, rng: random.Random, count: int) -> list[int]:
        return [self.ids[i] for i in rng.sample(range(self.start, len(self.ids)), count)]

    def set_eligible(self, item: int, *, eligible: bool) -> None:
        index = bisect_left(self.ids, item, lo=self.start)
        present = index < len(self.ids) and self.ids[index] == item
        if eligible == present:
            return
        if eligible:
            self.ids.insert(index, item)
        elif index == self.start:
            # Avoid shifting the entire list on every eviction.
            self.start += 1
            if self.start * 2 >= len(self.ids):
                del self.ids[: self.start]
                self.start = 0
        else:
            del self.ids[index]


@dataclass(slots=True)
class _DemoIndex:
    store: InMemoryReplayStore
    n_step: int
    revision: int | None = None
    pools: _DemoPartition | None = None

    def update(self, changes: list[_ReplayChange]) -> None:
        assert self.pools is not None
        affected: set[int] = set()
        for change in changes:
            if change.evicted is not None:
                self.pools.demos.set_eligible(change.evicted, eligible=False)
                self.pools.online.set_eligible(change.evicted, eligible=False)
            if change.appended is not None:
                affected.update(self.store.affected_n_step_starts(change.appended, self.n_step))
            if change.evicted_previous is not None and self.n_step > 1:
                affected.update(
                    self.store.affected_n_step_starts(change.evicted_previous, self.n_step - 1)
                )
        if not affected:
            return
        ids = sorted(affected)
        for item, demo in zip(ids, self.store.demo_flags(ids), strict=True):
            pool = self.pools.demos if demo else self.pools.online
            pool.set_eligible(item, eligible=self.store.is_n_step_eligible(item, self.n_step))
