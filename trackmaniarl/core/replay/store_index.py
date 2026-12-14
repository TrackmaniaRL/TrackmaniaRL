"""Episode indexing and transition linkage for in-memory replay."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from trackmaniarl.core.data import Transition, TransitionId

if TYPE_CHECKING:
    from trackmaniarl.core.replay.store import InMemoryReplayStore


@dataclass(frozen=True, slots=True)
class _EpisodeStepRegistration:
    episode_code: int
    step: int
    transition_id: TransitionId


@dataclass(frozen=True, slots=True)
class _TransitionLink:
    previous_id: TransitionId
    transition_id: TransitionId
    observation: Any


def _episode_code(store: InMemoryReplayStore, episode_id: str | None) -> int:
    if episode_id is None:
        return -1
    existing = store._episode_codes_by_name.get(episode_id)
    if existing is not None:
        return existing
    code = store._next_episode_code
    store._next_episode_code += 1
    store._episode_names[code] = episode_id
    store._episode_codes_by_name[episode_id] = code
    pace = store._pending_paces.pop(episode_id, None)
    if pace is not None:
        store._episode_sampling_paces[episode_id] = pace
    return code


def validate_rollout_step(store: InMemoryReplayStore, row: Transition) -> None:
    """A distributed episode has one endpoint, even across separate submissions."""
    if row.episode_id is None:
        return
    code = store._episode_codes_by_name.get(row.episode_id)
    if code is None:
        return
    _validate_step_identity(store, row, code)
    endpoint = store._completed_prefixes.get(code, store._episode_terminal_steps.get(code))
    validate_episode_endpoint(row, store._episode_steps.get(code), endpoint)


def _validate_step_identity(store: InMemoryReplayStore, row: Transition, code: int) -> None:
    if row.episode_id is None or code not in store._episode_refcounts:
        return
    numbered = code in store._episode_steps or code in store._completed_prefixes
    if (row.step is not None) != numbered:
        raise ValueError("Cannot mix numbered and unnumbered steps in a replay episode")
    if row.step is not None and store.contains_episode_step(row.episode_id, row.step):
        raise ValueError(
            f"duplicate replay episode step: episode={row.episode_id!r}, step={row.step}"
        )


def validate_episode_endpoint(
    row: Transition, steps: Collection[int] | None, endpoint: int | None
) -> None:
    if row.step is None:
        return
    if endpoint is not None and row.step > endpoint:
        raise ValueError("Replay step follows the episode endpoint")
    if row.terminated or row.truncated:
        if endpoint is not None and row.step != endpoint:
            raise ValueError("Replay episode already has a different endpoint")
        if steps and max(steps) > row.step:
            raise ValueError("Replay endpoint precedes an existing step")


def _previous_transition(
    store: InMemoryReplayStore, transition: Transition, episode_code: int
) -> TransitionId:
    _validate_step_identity(store, transition, episode_code)
    if episode_code < 0 or transition.step is None:
        return _previous_unindexed(store, episode_code)
    return store._episode_step(store._episode_steps.get(episode_code, {}), int(transition.step) - 1)


def _previous_unindexed(store: InMemoryReplayStore, episode_code: int) -> TransitionId:
    candidate = store._next_index - 1
    if not store.contains(candidate):
        return -1
    slot = candidate % store.capacity
    if store._terminated[slot] or store._truncated[slot]:
        return -1
    return candidate if int(store._episode_codes[slot]) == episode_code else -1


def _register_episode_step(
    store: InMemoryReplayStore, registration: _EpisodeStepRegistration
) -> None:
    steps = store._episode_steps.setdefault(registration.episode_code, {})
    steps[registration.step] = registration.transition_id
    successor = store._episode_step(steps, registration.step + 1)
    if successor >= 0:
        assert store._observations is not None
        store._link_previous(
            registration.transition_id,
            successor,
            store._observations.read(successor % store.capacity),
        )
    slot = registration.transition_id % store.capacity
    if store._terminated[slot] or store._truncated[slot]:
        store._episode_terminal_steps[registration.episode_code] = registration.step
    if not store._demo_flags[slot]:
        store._release_completed_episode(registration.episode_code)


def _episode_step(
    store: InMemoryReplayStore, steps: dict[int, TransitionId], step: int
) -> TransitionId:
    transition_id = steps.get(step, -1)
    if transition_id >= 0 and not store.contains(transition_id):
        steps.pop(step, None)
        return -1
    return transition_id


def has_complete_prefix(store: InMemoryReplayStore, episode_code: int) -> bool:
    """Only contiguous, unprotected steps can share one deduplication marker."""
    terminal_step = store._episode_terminal_steps.get(episode_code)
    if terminal_step is None or episode_code in store._completed_prefixes:
        return False
    steps = store._episode_steps[episode_code]
    if len(steps) != terminal_step + 1:
        return False
    # Protected steps may be moved independently of their neighbours on wrap.
    return all(
        step in steps and not store._demo_flags[steps[step] % store.capacity]
        for step in range(terminal_step + 1)
    )


def _release_completed_episode(store: InMemoryReplayStore, episode_code: int) -> None:
    if has_complete_prefix(store, episode_code):
        # A local producer may later append a disconnected fragment. Keep
        # the completed range independent of any new sparse step index.
        store._completed_prefixes[episode_code] = store._episode_terminal_steps.pop(episode_code)
        store._episode_steps.pop(episode_code)


def _link_previous(store: InMemoryReplayStore, link: _TransitionLink) -> None:
    if link.previous_id < 0 or not store.contains(link.previous_id):
        return
    previous_slot = link.previous_id % store.capacity
    transition_slot = link.transition_id % store.capacity
    if not _can_link(store, previous_slot, transition_slot):
        return
    store._next_ids[previous_slot] = link.transition_id
    store._previous_ids[transition_slot] = link.previous_id
    previous_next = store._next_overrides.get(link.previous_id)
    if (
        link.transition_id > link.previous_id
        and previous_next is not None
        and store._tree_equal(previous_next, link.observation)
    ):
        store._next_overrides.pop(link.previous_id)


def _can_link(store: InMemoryReplayStore, previous_slot: int, transition_slot: int) -> bool:
    previous_step = int(store._steps[previous_slot])
    current_step = int(store._steps[transition_slot])
    return not (
        (previous_step >= 0 and current_step >= 0 and current_step != previous_step + 1)
        or store._terminated[previous_slot]
        or store._truncated[previous_slot]
        or store._episode_codes[previous_slot] != store._episode_codes[transition_slot]
    )


def _tree_equal(left: Any, right: Any) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return tuple(left) == tuple(right) and all(
            _tree_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (tuple, list)) and isinstance(right, type(left)):
        return len(left) == len(right) and all(
            _tree_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, torch.Tensor):
        left = left.detach().cpu().numpy()
    if isinstance(right, torch.Tensor):
        right = right.detach().cpu().numpy()
    left_array, right_array = np.asarray(left), np.asarray(right)
    # Object equality can itself raise or return arrays. Keep the explicit
    # next observation instead of failing after a slot has been replaced.
    if left_array.dtype.hasobject or right_array.dtype.hasobject:
        return False
    return bool(np.array_equal(left_array, right_array))
