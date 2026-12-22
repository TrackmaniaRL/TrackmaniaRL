"""Replay validation must leave every published ID readable and recoverable."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.data import Transition
from trackmaniarl.core.replay import InMemoryReplayStore


def _row(i: int, episode: str = "run") -> Transition:
    return Transition(i, 0, 1.0, i + 1, False, False, episode_id=episode, step=i)


def _assert_roundtrip(store: InMemoryReplayStore) -> InMemoryReplayStore:
    copy = InMemoryReplayStore(store.capacity)
    copy.load_state_dict(store.state_dict())
    assert copy.get(copy.available_ids()) == store.get(store.available_ids())
    return copy


def test_bad_next_observation_does_not_replace_a_slot_or_a_schema(
    subtests: pytest.Subtests,
) -> None:
    store = InMemoryReplayStore(2)
    ragged = [np.array([2]), np.array([2, 4])]
    with pytest.raises(TypeError, match="PyTree"):
        store.append(replace(_row(0), observation=0.0, next_observation=ragged))
    assert store.validation_schema() is None
    for i in range(2):
        store.append(_row(i))
    rev = store.changes_since(None)[0]
    for truncated in (False, True):
        for malformed in (ragged, np.ones(3, dtype=np.int64), np.float32(3)):
            with subtests.test(truncated=truncated, observation=type(malformed).__name__):
                with pytest.raises(TypeError, match="PyTree"):
                    store.append(replace(_row(2), truncated=truncated, next_observation=malformed))
                assert store.changes_since(rev) == (rev, [])
                assert store.get([0, 1]) == [_row(0), _row(1)]
    assert store.append(_row(2)) == 2
    assert _assert_roundtrip(store).get([1, 2]) == [_row(1), _row(2)]


def test_object_array_equality_cannot_interrupt_a_link_on_wrap() -> None:
    store = InMemoryReplayStore(2)
    for i in range(3):
        value = np.empty(1, dtype=object)
        value[0] = np.array([i, i])
        successor = np.empty(1, dtype=object)
        successor[0] = np.array([i + 1, i + 1])
        store.append(replace(_row(i), observation=value, next_observation=successor))
    restored = InMemoryReplayStore(2)
    restored.load_state_dict(store.state_dict())
    for active in (store, restored):
        assert active.history_ids(2, 2) == [1, 2]
        np.testing.assert_array_equal(active.get([1])[0].next_observation[0], [2, 2])


def test_protected_demo_keeps_numpy_scalar_dtypes_when_reinserted(tmp_path: Path) -> None:
    store = InMemoryReplayStore(4)
    for i in range(5):
        store.append(
            replace(
                _row(i),
                observation=np.float32(i),
                next_observation=np.float32(i + 1),
                action=np.int32(i),
                info={"is_demo": np.bool_(i == 0)},
            )
        )
    codec = TorchCheckpointCodec()
    path = tmp_path / "replay.pt"
    codec.save(store.state_dict(), path)
    restored = InMemoryReplayStore(store.capacity)
    restored.load_state_dict(codec.load(path))
    (demo,) = [row for row in restored.get(restored.available_ids()) if row.info["is_demo"]]
    assert (demo.step, demo.observation.dtype, demo.action.dtype) == (0, np.float32, np.int32)
    assert type(demo.next_observation) is np.float32
    assert demo.next_observation == 1
    assert type(demo.info["is_demo"]) is np.bool_


def test_restore_remembers_evicted_steps_until_the_episode_leaves_replay(
    subtests: pytest.Subtests,
) -> None:
    for order in ((0, 1), (1, 0)):
        with subtests.test(order=order):
            _check_evicted_step_lifetime(order)
    with subtests.test(endpoint="out-of-order fragment evicted after completion"):
        store = InMemoryReplayStore(2)
        store.append(_row(2))
        store.append(replace(_row(0), terminated=True))
        store.append(_row(0, "other"))
        restored = _assert_roundtrip(store)
        assert restored.contains_episode_step("run", 0)
        assert not restored.contains_episode_step("run", 2)
    with subtests.test(endpoint="protected demonstration"):
        store = InMemoryReplayStore(3)
        store.append(replace(_row(2), terminated=True, info={"is_demo": True}))
        store.append(_row(0))
        store.append(_row(1))
        store.append(_row(0, "other"))
        restored = _assert_roundtrip(store)
        assert restored.get([4])[0].step == 2
        assert restored.contains_episode_step("run", 2)
    with subtests.test(endpoint="truncated before all steps arrived"):
        store = InMemoryReplayStore(2)
        store.append(replace(_row(10), truncated=True))
        store.append(_row(0))
        store.append(_row(1))
        restored = _assert_roundtrip(store)
        assert restored.contains_episode_step("run", 10)
        assert not restored.contains_episode_step("run", 9)
        for invalid in ({0: 1}, {0: -1}, {1: 10}, {0: True}):
            with pytest.raises(ValueError, match=r"(?i)replay"):
                restored.load_state_dict({**store.state_dict(), "evicted_endpoints": invalid})
            assert restored.contains_episode_step("run", 10)


def _check_evicted_step_lifetime(order: tuple[int, int]) -> None:
    store = InMemoryReplayStore(2)
    for i in order:
        store.append(replace(_row(i), terminated=i == 1))
    store.append(_row(0, "other"))
    restored = _assert_roundtrip(store)
    with pytest.raises(ValueError, match="duplicate"):
        restored.append(_row(order[0]))
    restored.append(_row(1, "other"))
    assert not restored.contains_episode_step("run", order[0])


def test_missing_completed_prefix_is_rejected_without_replacing_live_replay() -> None:
    source = InMemoryReplayStore(2)
    source.append(replace(_row(0), terminated=True))
    snapshot = source.state_dict()
    snapshot["completed_prefixes"] = {}
    target = InMemoryReplayStore(2)
    target.append(_row(7))
    with pytest.raises(ValueError, match="missing a completed episode prefix"):
        target.load_state_dict(snapshot)
    assert target.get([0]) == [_row(7)]


def test_rejected_override_and_mixed_numbering_restore_are_atomic() -> None:
    source = InMemoryReplayStore(4)
    for i in (0, 3):
        source.append(_row(i))
    target = InMemoryReplayStore(4)
    target.append(_row(7))
    revision = target.changes_since(None)[0]
    for key, changed in (
        ("next_overrides", {0: np.ones(3), 1: 4}),
        ("steps", np.array([0, -1], dtype=np.int64)),
        ("episode_names", {0: "run", 1: "unused"}),
        ("completed_prefixes", {0: 0}),
        ("completed_prefixes", {1: 1}),
        ("completed_prefixes", {0: 4}),
        ("evicted_endpoints", {0: 2}),
    ):
        with pytest.raises(ValueError, match=r"(?i)replay"):
            target.load_state_dict({**source.state_dict(), key: changed})
        assert target.changes_since(revision) == (revision, [])
        assert target.get([0]) == [_row(7)]


def test_named_episode_cannot_switch_indexing_or_shadow_a_closed_index() -> None:
    store = InMemoryReplayStore(5)
    store.append(_row(0))
    with pytest.raises(ValueError, match="numbered"):
        store.append(replace(_row(1), step=None))
    store.append(replace(_row(1), truncated=True))
    for active in (store, _assert_roundtrip(store)):
        active.append(_row(2))
        for checked in (active, _assert_roundtrip(active)):
            for i in range(3):
                with pytest.raises(ValueError, match="duplicate"):
                    checked.append(_row(i))
            assert checked.history_ids(2, 2) == [2, 2]
            assert checked.n_step_ids(0, 3) == [0, 1]
        active.append(replace(_row(0, "plain"), step=None))
        with pytest.raises(ValueError, match="numbered"):
            active.append(_row(1, "plain"))
        active.append(replace(_row(1, "plain"), step=None))
        assert _assert_roundtrip(active).history_ids(4, 2) == [3, 4]


def test_pending_paces_are_bounded_and_do_not_evict_resident_labels() -> None:
    store = InMemoryReplayStore(3)
    store.append(_row(0))
    assert store.label_episode_sampling_pace("run", 30.0) == 1
    for i in range(256):
        assert store.label_episode_sampling_pace(str(i), 40.0) == 0
    store.label_episode_sampling_pace("253", 31.0)
    state: dict[str, Any] = store.state_dict()
    assert list(state["episode_sampling_paces"]) == ["run", "254", "255", "253"]
    for active in (store, _assert_roundtrip(store)):
        active.label_episode_sampling_pace("new", 32.0)
        assert "254" not in active.state_dict()["episode_sampling_paces"]
        active.append(_row(0, "253"))
        active.append(_row(1))
        assert [active.sampling_pace_s(i) for i in range(3)] == [30.0, 31.0, 30.0]
        active.append(_row(0, "new"))
        assert active.sampling_pace_s(3) == 32.0
        _assert_roundtrip(active)

    oversized = {**state, "episode_sampling_paces": {str(i): 1.0 for i in range(4)}}
    with pytest.raises(ValueError, match="too many pending pace labels"):
        InMemoryReplayStore(3).load_state_dict(oversized)
