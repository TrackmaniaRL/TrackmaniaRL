"""Replay sampling with an explicit demonstration ratio."""

from __future__ import annotations

import random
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
        if minimum:
            ids = _eligible_n_step_ids(store, request)
            if len(self._demo_ids(store, ids)) < minimum:
                raise ValueError(f"Need {minimum} eligible demonstrations before training")

    def can_sample(self, store: ReplayStore, request: BatchRequest) -> bool:
        if request.sequence_length != 1 or len(store) < request.batch_size:
            return False
        minimum, maximum = self._bounds(request.batch_size)
        if minimum > maximum:
            return False

        def fits(demos: int, online: int) -> bool:
            return demos >= minimum and online >= request.batch_size - min(demos, maximum)

        if type(store) is InMemoryReplayStore:
            # Stop once the batch fits. Further demonstrations can only lower
            # the number of online rows needed by the greedy allocation.
            with store.sampling_transaction():
                demos = online = 0
                for item in store.available_id_range():
                    if not store.is_n_step_eligible(item, request.n_step):
                        continue
                    if store.demo_flags([item])[0]:
                        demos += 1
                    else:
                        online += 1
                    if demos + online >= request.batch_size and fits(demos, online):
                        return True
                return False
        partition = self._partition(store, _eligible_n_step_ids(store, request))
        return fits(len(partition.demos), len(partition.online))

    def sample(self, store: ReplayStore, request: BatchRequest) -> TrainingBatch:
        if request.sequence_length != 1:
            raise ValueError("DemoMixSampler supports sequence_length=1")
        transaction = (
            store.sampling_transaction() if type(store) is InMemoryReplayStore else nullcontext()
        )
        with transaction:
            transition_ids = _eligible_n_step_ids(store, request)
            if len(transition_ids) < request.batch_size:
                raise RuntimeError(
                    f"Need {request.batch_size} transitions, replay has {len(transition_ids)}"
                )
            partition = self._partition(store, transition_ids)
            chosen, demo_count = self._choose(partition, request.batch_size)
            self._rng.shuffle(chosen)
            metadata = {"sampling": "demo_mix", "demo_fraction": demo_count / request.batch_size}
            build = _BatchBuild(store, self.pipeline, chosen, request, metadata=metadata)
            materialized = _materialize_batch(build)
        return _collate_materialized_batch(build, materialized)

    def _partition(self, store: ReplayStore, transition_ids: list[int]) -> _DemoPartition:
        demos = self._demo_ids(store, transition_ids)
        demo_indices = set(demos)
        online = [item for item in transition_ids if item not in demo_indices]
        return _DemoPartition(demos, online)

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
        chosen = self._rng.sample(partition.demos, demo_count)
        chosen.extend(self._rng.sample(partition.online, online_count))
        return chosen, demo_count

    @staticmethod
    def _demo_ids(store: ReplayStore, transition_ids: list[int]) -> list[int]:
        flags = getattr(store, "demo_flags", None)
        if callable(flags):
            return [
                transition_id
                for transition_id, is_demo in zip(
                    transition_ids, flags(transition_ids), strict=True
                )
                if is_demo
            ]
        items = store.get(transition_ids)
        return [
            transition_id
            for transition_id, value in zip(transition_ids, items, strict=True)
            if _is_demo(value.info)
        ]

    def update_priorities(self, update: PriorityUpdate) -> None:
        del update

    def state_dict(self) -> dict[str, Any]:
        return {"rng": self._rng.getstate()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._rng.setstate(state["rng"])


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
    demos: list[int]
    online: list[int]
