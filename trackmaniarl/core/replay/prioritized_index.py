"""Incremental index synchronization for prioritized replay."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from trackmaniarl.core.data import BatchRequest, TransitionId
from trackmaniarl.core.replay.store import _IncrementalReplayStore
from trackmaniarl.core.replay.store_support import _ReplayChange, has_episode_id
from trackmaniarl.core.replay.structures import _SumTree

if TYPE_CHECKING:
    from trackmaniarl.core.replay.prioritized import PrioritizedSampler


@dataclass(frozen=True, slots=True)
class _SynchronizationRequest:
    sampler: PrioritizedSampler
    store: _IncrementalReplayStore
    n_step: int
    sequence_length: int


@dataclass(frozen=True, slots=True)
class _SamplerTrees:
    all: _SumTree
    uniform: _SumTree


@dataclass(frozen=True, slots=True)
class _SlotClassification:
    elite: bool
    expert: bool


def synchronize(
    sampler: PrioritizedSampler, store: _IncrementalReplayStore, batch: BatchRequest
) -> None:
    request = _SynchronizationRequest(sampler, store, batch.n_step, batch.sequence_length)
    if _requires_index_reset(request):
        _initialize_index(request)
    revision, changes = request.store.changes_since(request.sampler._replay_revision)
    if changes is None:
        _rebuild_index(request)
    else:
        _apply_changes(request, changes)
    request.sampler._replay_revision = revision


def _requires_index_reset(request: _SynchronizationRequest) -> bool:
    tree = request.sampler._tree
    return (
        tree is None
        or request.sampler._n_step != request.n_step
        or request.sampler._sequence_length != request.sequence_length
        or tree.size != request.store.capacity
    )


def _initialize_index(request: _SynchronizationRequest) -> None:
    sampler = request.sampler
    _resize_slot_arrays(sampler, request.store)
    _reset_counts(sampler)
    sampler._replay_revision = None
    sampler._n_step = request.n_step
    sampler._sequence_length = request.sequence_length


def _reset_trees(sampler: PrioritizedSampler, capacity: int) -> None:
    sampler._tree = _SumTree(capacity)
    sampler._uniform_tree = _SumTree(capacity)
    if sampler.expert_demo_time_s is None:
        return
    sampler._expert_tree = _SumTree(capacity)
    sampler._expert_uniform_tree = _SumTree(capacity)
    sampler._non_expert_tree = _SumTree(capacity)
    sampler._non_expert_uniform_tree = _SumTree(capacity)


def validate_mass(sampler: PrioritizedSampler, value: float, size: int) -> None:
    try:
        mass = value**sampler.alpha
    except OverflowError as exc:
        raise ValueError("PER priority produces an overflowing sampling weight") from exc
    if not mass > 0 or not isfinite(mass * sampler.elite_priority_boost * max(1, size)):
        raise ValueError("PER priority must yield a positive finite sampling weight")


def _resize_slot_arrays(sampler: PrioritizedSampler, store: _IncrementalReplayStore) -> None:
    capacity = store.capacity
    if sampler._slot_ids.shape != (capacity,):
        validate_mass(sampler, sampler._maximum_priority, capacity)
        if sampler._slot_ids.size > capacity:
            raise ValueError("PER checkpoint exceeds configured replay capacity")
        # An ineligible replacement can leave an evicted ID in the old slot.
        # Only resident IDs can be remapped into a larger replay ring.
        active = np.fromiter(
            (item >= 0 and store.contains(int(item)) for item in sampler._slot_ids),
            dtype=np.bool_,
            count=sampler._slot_ids.size,
        )
        ids = sampler._slot_ids[active]
        positions = ids % capacity
        if len(np.unique(positions)) != len(positions):
            raise ValueError("PER checkpoint contains incompatible transition IDs")
        values = sampler._priorities[active]
        sampler._slot_ids = np.full(capacity, -1, dtype=np.int64)
        sampler._priorities = np.zeros(capacity, dtype=np.float64)
        sampler._slot_ids[positions] = ids
        sampler._priorities[positions] = values
    if sampler._elite_slots.shape != (capacity,):
        sampler._elite_slots = np.zeros(capacity, dtype=np.bool_)
    if sampler._expert_slots.shape != (capacity,):
        sampler._expert_slots = np.zeros(capacity, dtype=np.bool_)


def _reset_counts(sampler: PrioritizedSampler) -> None:
    sampler._active_count = 0
    sampler._elite_active_count = 0
    sampler._expert_active_count = 0


def _rebuild_index(request: _SynchronizationRequest) -> None:
    _reset_counts(request.sampler)
    _reset_trees(request.sampler, request.store.capacity)
    for transition_id in request.store.eligible_transition_ids(request.n_step):
        if _eligible_candidate(request, transition_id):
            _activate(request.sampler, request.store, transition_id)


def _apply_changes(
    request: _SynchronizationRequest,
    changes: list[_ReplayChange],
) -> None:
    candidates: set[TransitionId] = set()
    reclassified: set[TransitionId] = set()
    for change in changes:
        if change.evicted is not None:
            _deactivate(request.sampler, change.evicted)
        candidates.update(_affected_candidates(request, change))
        reclassified.update(change.reclassified)
    for candidate in candidates:
        _refresh_candidate(request, candidate)
    for candidate in reclassified:
        _reclassify_candidate(request, candidate)


def _affected_candidates(
    request: _SynchronizationRequest, change: _ReplayChange
) -> set[TransitionId]:
    store = request.store
    candidates: set[TransitionId] = set()
    if change.appended is not None:
        candidates.update(store.affected_n_step_starts(change.appended, request.n_step))
        candidates.update(store.n_step_ids(change.appended, request.sequence_length))
    if change.evicted_previous is not None and request.n_step > 1:
        candidates.update(store.affected_n_step_starts(change.evicted_previous, request.n_step - 1))
    if change.evicted_next is not None and request.sequence_length > 1:
        candidates.update(store.n_step_ids(change.evicted_next, request.sequence_length - 1))
    return candidates


def _reclassify_candidate(request: _SynchronizationRequest, candidate: TransitionId) -> None:
    _deactivate(request.sampler, candidate)
    _refresh_candidate(request, candidate)


def _refresh_candidate(request: _SynchronizationRequest, candidate: TransitionId) -> None:
    if _eligible_candidate(request, candidate):
        _activate(request.sampler, request.store, candidate)
    else:
        _deactivate(request.sampler, candidate)


def _eligible_candidate(request: _SynchronizationRequest, candidate: TransitionId) -> bool:
    store = request.store
    return (
        store.contains(candidate)
        and store.is_n_step_eligible(candidate, request.n_step)
        and _eligible_history(request, candidate)
    )


def _eligible_history(request: _SynchronizationRequest, candidate: TransitionId) -> bool:
    if request.sequence_length > 1 and not has_episode_id(request.store, candidate):
        return False
    history = request.store.history_ids(candidate, request.sequence_length)
    if len(set(history)) == request.sequence_length:
        return True
    # Only a genuine episode start may be padded; eviction is not a reset.
    return bool(
        request.sampler.allow_padded_history
        and history
        and request.store.get([history[0]])[0].step == 0
    )


def _activate(
    sampler: PrioritizedSampler,
    store: _IncrementalReplayStore,
    transition_id: TransitionId,
) -> None:
    trees = _trees(sampler)
    slot = transition_id % trees.all.size
    if sampler._slot_ids[slot] == transition_id and trees.all.leaves[slot] > 0.0:
        return
    if trees.all.leaves[slot] > 0.0:
        _decrement_counts(sampler, slot)
    priority = _slot_priority(sampler, slot, transition_id)
    classification = _classify_slot(sampler, store, transition_id)
    sampler._priorities[slot] = priority
    sampler._slot_ids[slot] = transition_id
    sampler._elite_slots[slot] = classification.elite
    sampler._expert_slots[slot] = classification.expert
    _set_slot_weight(sampler, slot)
    _increment_counts(sampler, classification)


def _trees(sampler: PrioritizedSampler) -> _SamplerTrees:
    return _SamplerTrees(
        _required_tree(sampler._tree),
        _required_tree(sampler._uniform_tree),
    )


def _required_tree(tree: _SumTree | None) -> _SumTree:
    if tree is None:
        raise RuntimeError("prioritized replay index is not initialized")
    return tree


def _decrement_counts(sampler: PrioritizedSampler, slot: int) -> None:
    sampler._active_count -= 1
    sampler._elite_active_count -= int(sampler._elite_slots[slot])
    sampler._expert_active_count -= int(sampler._expert_slots[slot])


def _increment_counts(sampler: PrioritizedSampler, classification: _SlotClassification) -> None:
    sampler._active_count += 1
    sampler._elite_active_count += int(classification.elite)
    sampler._expert_active_count += int(classification.expert)


def _slot_priority(sampler: PrioritizedSampler, slot: int, transition_id: TransitionId) -> float:
    existing = sampler._slot_ids[slot] == transition_id and sampler._priorities[slot] > 0.0
    return float(sampler._priorities[slot]) if existing else sampler._maximum_priority


def _classify_slot(
    sampler: PrioritizedSampler,
    store: _IncrementalReplayStore,
    transition_id: TransitionId,
) -> _SlotClassification:
    pace = store.sampling_pace_s(transition_id)
    elite = sampler.elite_time_s is not None and pace <= sampler.elite_time_s
    is_demo = store.demo_flags([transition_id])[0]
    expert = (
        is_demo and sampler.expert_demo_time_s is not None and pace <= sampler.expert_demo_time_s
    )
    return _SlotClassification(elite, expert)


def _set_slot_weight(sampler: PrioritizedSampler, slot: int) -> None:
    trees = _trees(sampler)
    boost = sampler.elite_priority_boost if sampler._elite_slots[slot] else 1.0
    weight = float(sampler._priorities[slot]) ** sampler.alpha * boost
    expert = bool(sampler._expert_slots[slot])
    trees.all.set(slot, weight)
    trees.uniform.set(slot, 1.0)
    if sampler._expert_tree is None:
        return
    sampler._expert_tree.set(slot, weight if expert else 0.0)
    _required_tree(sampler._expert_uniform_tree).set(slot, 1.0 if expert else 0.0)
    _required_tree(sampler._non_expert_tree).set(slot, 0.0 if expert else weight)
    _required_tree(sampler._non_expert_uniform_tree).set(slot, 0.0 if expert else 1.0)


def _deactivate(sampler: PrioritizedSampler, transition_id: TransitionId) -> None:
    trees = _trees(sampler)
    slot = transition_id % trees.all.size
    if sampler._slot_ids[slot] != transition_id or trees.all.leaves[slot] <= 0.0:
        return
    _decrement_counts(sampler, slot)
    for tree in (
        trees.all,
        trees.uniform,
        sampler._expert_tree,
        sampler._expert_uniform_tree,
        sampler._non_expert_tree,
        sampler._non_expert_uniform_tree,
    ):
        if tree is not None:
            tree.set(slot, 0.0)
