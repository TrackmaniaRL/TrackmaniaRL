"""Check n-step returns and snapshot isolation when replay slots are reused."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pytest
import torch

from tests.unit.core._replay_boundary_cases import assert_rejected_restore
from trackmaniarl.core.data import BatchRequest, Transition
from trackmaniarl.core.replay import InMemoryReplayStore, _n_step_transition
from trackmaniarl.core.replay.n_step import _NStepInput


class _Boundary(Enum):
    NONE = "none"
    TERMINATED = "terminated"
    TRUNCATED = "truncated"


@dataclass(frozen=True, slots=True)
class _RandomStep:
    rng: np.random.Generator
    episode: str
    step: int
    last_step: int


def _transition(step: int, boundary: _Boundary = _Boundary.NONE) -> Transition:
    return Transition(
        observation=float(step),
        action=step,
        reward=float(step + 1),
        next_observation=float(step + 1),
        terminated=boundary is _Boundary.TERMINATED,
        truncated=boundary is _Boundary.TRUNCATED,
        episode_id="episode",
        step=step,
    )


def _reference_n_step(
    store: InMemoryReplayStore, transition_id: int, request: BatchRequest
) -> tuple[Transition, float]:
    horizon = store.n_step_ids(transition_id, request.n_step)
    available = dict(zip(horizon, store.get(horizon), strict=True))
    return _n_step_transition(_NStepInput(transition_id, available, request, horizon))


def _assert_transition_equal(actual: Transition, expected: Transition) -> None:
    np.testing.assert_array_equal(actual.observation, expected.observation)
    np.testing.assert_array_equal(actual.action, expected.action)
    assert actual.reward == pytest.approx(expected.reward)
    np.testing.assert_array_equal(actual.next_observation, expected.next_observation)
    assert actual.terminated is expected.terminated
    assert actual.truncated is expected.truncated
    assert actual.info == expected.info
    assert actual.episode_id == expected.episode_id
    assert actual.step == expected.step


def _assert_n_step_parity(store: InMemoryReplayStore, request: BatchRequest) -> None:
    transition_ids = store.available_ids()
    materialized, discounts = store.materialize_n_step(transition_ids, request)
    for transition_id, actual, discount in zip(
        transition_ids, materialized, discounts, strict=True
    ):
        expected, expected_discount = _reference_n_step(store, transition_id, request)
        _assert_transition_equal(actual, expected)
        assert discount == pytest.approx(expected_discount)


def _random_observations(step: _RandomStep) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    episode_number = float(int(step.episode.split("-")[-1]))
    observation = np.asarray([episode_number, step.step], dtype=np.float32)
    natural_next = np.asarray([episode_number, step.step + 1], dtype=np.float32)
    if step.rng.random() < 0.2:
        return observation, natural_next + 1000.0
    return observation, natural_next


def _random_boundary(step: _RandomStep) -> _Boundary:
    if step.step != step.last_step:
        return _Boundary.NONE
    if bool(step.rng.integers(0, 2)):
        return _Boundary.TRUNCATED
    return _Boundary.TERMINATED


def _random_transition(step: _RandomStep) -> Transition:
    boundary = _random_boundary(step)
    observation, next_observation = _random_observations(step)
    return Transition(
        observation=observation,
        action=np.asarray([int(step.rng.integers(0, 78))], dtype=np.int64),
        reward=float(step.rng.normal()),
        next_observation=next_observation,
        terminated=boundary is _Boundary.TERMINATED,
        truncated=boundary is _Boundary.TRUNCATED,
        info={"episode": step.episode, "source_step": step.step},
        episode_id=step.episode,
        step=step.step,
    )


def _randomized_store() -> InMemoryReplayStore:
    rng = np.random.default_rng(8241)
    lengths = {f"episode-{index}": int(rng.integers(3, 10)) for index in range(12)}
    next_steps = dict.fromkeys(lengths, 0)
    store = InMemoryReplayStore(capacity=37)
    while pending := [episode for episode in lengths if next_steps[episode] < lengths[episode]]:
        episode = str(rng.choice(pending))
        step = next_steps[episode]
        store.append(_random_transition(_RandomStep(rng, episode, step, lengths[episode] - 1)))
        next_steps[episode] += 1
    return store


def test_columnar_n_step_randomized_parity_after_interleaved_ring_writes() -> None:
    store = _randomized_store()
    transition_ids = store.available_ids()
    for n_step, gamma in ((1, 0.0), (2, 0.5), (5, 0.9994), (11, 1.0)):
        request = BatchRequest(batch_size=len(transition_ids), n_step=n_step, gamma=gamma)
        _assert_n_step_parity(store, request)


def test_replay_snapshot_is_immutable_after_ring_overwrite(subtests: pytest.Subtests) -> None:
    with subtests.test("invalid state leaves ring unchanged"):
        assert_rejected_restore()
    with subtests.test("structured scalar columns are owned"):
        records = InMemoryReplayStore(2)
        value = np.array((3,), dtype=[("x", "i4")])
        records.append(Transition(value, 0, 1.0, value, True, False))
        for row in (records.get([0])[0], records.materialize_n_step([0], BatchRequest(1))[0][0]):
            row.observation["x"] = 88
            assert int(records.get([0])[0].observation["x"]) == 3
    store = InMemoryReplayStore(capacity=2)
    store.append(_transition(0))
    store.append(_transition(1))

    state = store.state_dict()
    store.append(_transition(2))
    restored = InMemoryReplayStore(capacity=2)
    restored.load_state_dict(state)

    assert [item.reward for item in restored.get(restored.available_ids())] == [1.0, 2.0]


def test_snapshot_and_restored_replay_own_nested_metadata_and_overrides() -> None:
    store = InMemoryReplayStore(capacity=4)
    store.append(
        Transition(
            observation=np.array([1.0]),
            action=0,
            reward=1.0,
            next_observation={"pixels": np.array([2.0])},
            terminated=True,
            truncated=False,
            episode_id="episode",
            step=0,
            info={"nested": {"values": [np.array([3.0])]}},
        )
    )
    snapshot = store.state_dict()
    restored = InMemoryReplayStore(capacity=4)
    restored.load_state_dict(snapshot)

    snapshot["next_overrides"][0]["pixels"][0] = 20.0
    snapshot["info"][0]["nested"]["values"][0][0] = 30.0
    for replay in (store, restored):
        transition = replay.get([0])[0]
        assert transition.next_observation["pixels"][0] == 2.0
        assert transition.info["nested"]["values"][0][0] == 3.0

    fresh = restored.state_dict()
    fresh["info"][0]["nested"]["values"].append(4)
    assert len(restored.get([0])[0].info["nested"]["values"]) == 1


def terminal() -> Transition:
    return Transition(torch.ones(6), 39, 1.0, None, True, False, episode_id="end", step=0)


def test_explicit_terminal_none_survives_store_and_checkpoint_without_synthetic_next() -> None:
    store = InMemoryReplayStore(2)
    identity = store.append(terminal())
    assert store.get([identity])[0].next_observation is None
    restored = InMemoryReplayStore(2)
    restored.load_state_dict(store.state_dict())
    actual = restored.get([identity])[0]
    assert actual.terminated
    assert actual.next_observation is None
    materialized, discounts = restored.materialize_n_step([identity], BatchRequest(1, n_step=3))
    assert materialized[0].next_observation is None
    assert discounts == [0.0]
