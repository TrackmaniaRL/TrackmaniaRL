"""Admission and recovery for finite replay, without opening a transport."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
from google.protobuf.wrappers_pb2 import BytesValue

from tests.integration.runtime.distributed_runtime_support import (
    _DISTRIBUTED_TOKEN,
    _Context,
    _resolved_run,
    tag_policy_generation,
)
from trackmaniarl.core.data import Transition
from trackmaniarl.core.replay import InMemoryReplayStore
from trackmaniarl.core.replay.readiness import validate_replay
from trackmaniarl.distributed.coordinator.ingestion.replay_admission import ReplayAdmission
from trackmaniarl.distributed.coordinator.runtime import _run_forever, _run_offline_pretraining
from trackmaniarl.distributed.coordinator.service import Coordinator
from trackmaniarl.distributed.coordinator.types import CoordinatorConfig
from trackmaniarl.distributed.protocol import PROTOCOL_VERSION, transition_to_wire


def _row(i: int, *, terminal: bool = False, demo: bool = False) -> Transition:
    return Transition(
        i,
        0,
        1.0,
        i + 1,
        terminal,
        False,
        {"is_demo": demo, "policy_version": 0},
        "demo" if demo else "A/s/0",
        i,
    )


@contextmanager
def _coordinator(root: Path, capacity: int, *, offline: bool = False) -> Iterator[Coordinator]:
    training = {
        "batch_size": 1,
        "total_transitions": 2,
        "warmup_transitions": 2,
        "offline_pretrain_updates": int(offline),
    }
    run = replace(
        _resolved_run(root, "admit", training), replay_store=InMemoryReplayStore(capacity)
    )
    config = CoordinatorConfig(
        "127.0.0.1:0", _DISTRIBUTED_TOKEN, "test", demo_paths=(root / "demo",) if offline else ()
    )
    coordinator = Coordinator(run, config)
    try:
        yield coordinator
    finally:
        coordinator._close_runtime()


def _submit(coordinator: Coordinator, sequence: int, rows: list[Transition]) -> None:
    data = {
        "protocol_version": PROTOCOL_VERSION,
        "fingerprint": coordinator.fingerprint,
        "actor_id": "A",
        "session_id": "s",
        "sequence": sequence,
        "policy_version": 0,
        "transitions": [transition_to_wire(row) for row in rows],
        "episodes": [],
        "evaluations": [],
        "evaluation_snapshot": b"",
    }
    tag_policy_generation(coordinator, data)
    context = cast(Any, _Context("Bearer " + _DISTRIBUTED_TOKEN))
    response = coordinator._submit(BytesValue(value=coordinator.codec.encode(data)), context)
    assert coordinator.codec.decode(response.value)["accepted"]


def _save(coordinator: Coordinator) -> Path:
    path = coordinator._checkpoint()
    coordinator._checkpoint_writer.wait()
    return path


def test_overrun_rejected_before_ack_and_pending_capacity_released(tmp_path: Path) -> None:
    with _coordinator(tmp_path, 4) as c:
        store = c.run.replay_store
        for i in range(2):
            store.append(_row(i, demo=True))
        validate_replay(c.run, 0)
        with (
            patch.object(c, "_prepare_training"),
            patch.object(c, "_start_server", side_effect=AssertionError("premature server start")),
            pytest.raises(ValueError, match="protect demonstration"),
        ):
            _run_forever(c)
        validate_replay(c.run, 2, asynchronous=True)
        with pytest.raises(RuntimeError, match=r"INVALID_ARGUMENT.*protect demonstration"):
            _submit(c, 0, [_row(0), _row(1), _row(2, terminal=True)])
        assert not c.journal.has_history()
        _submit(c, 0, [_row(0)])
        with pytest.raises(RuntimeError, match=r"INVALID_ARGUMENT.*protect demonstration"):
            _submit(c, 1, [_row(1), _row(2)])
        assert c.journal.statistics(0).pending_rows == 1
        assert len(store) == 2
        _submit(c, 1, [_row(1, terminal=True)])
        c._drain_rollouts(4)
        path = _save(c)
    with _coordinator(tmp_path, 4) as resumed:
        resumed.restore_checkpoint(path)
        assert resumed.counters.transitions == 2
        assert resumed.run.replay_store.available_ids() == [0, 1, 2, 3]
        validate_replay(resumed.run, 2, asynchronous=True)


def test_demonstrations_can_fill_an_offline_only_store(tmp_path: Path) -> None:
    with _coordinator(tmp_path, 2, offline=True) as c:
        for i in range(2):
            c.run.replay_store.append(_row(i, demo=True))
        with patch.object(c, "_prepare_training"), patch.object(c, "_import_demonstrations"):
            result = _run_offline_pretraining(c)
        assert result.updates == 1


def test_pipeline_demo_flags_count_toward_capacity_before_ack(tmp_path: Path) -> None:
    with (
        _coordinator(tmp_path, 4) as c,
        patch.object(
            c.run.feature_pipeline, "replay_info", create=True, return_value={"is_demo": True}
        ),
    ):
        rows = [replace(_row(i), info={"policy_version": 0}) for i in range(2)]
        with pytest.raises(RuntimeError, match=r"INVALID_ARGUMENT.*protect demonstration"):
            _submit(c, 0, rows)
        assert not c.journal.has_history()
        _submit(c, 0, rows[:1])
        c._drain_rollouts(4)
        assert c.run.replay_store.get([0])[0].info["is_demo"] is True
        with pytest.raises(RuntimeError, match=r"INVALID_ARGUMENT.*protect demonstration"):
            _submit(c, 1, rows[1:])


def test_actor_demos_reserve_their_share_and_cancel_on_failed_writes() -> None:
    store = InMemoryReplayStore(4)
    admission = ReplayAdmission()
    first = admission.reserve(store, [transition_to_wire(_row(0, demo=True))])
    with pytest.raises(ValueError, match="protect demonstration"):
        admission.reserve(store, [transition_to_wire(_row(1, demo=True))])
    admission.cancel(first)
    row = _row(1, demo=True)
    admission.reserve(store, [transition_to_wire(row)])
    admission.append(store, [row])
    with pytest.raises(ValueError, match="protect demonstration"):
        admission.reserve(store, [transition_to_wire(_row(2, demo=True))])


def test_admission_preserves_evicted_endpoints_until_the_episode_leaves_replay(
    subtests: pytest.Subtests,
) -> None:
    with subtests.test(episode="complete", stage="restored"):
        store = InMemoryReplayStore(2)
        store.append(_row(1, terminal=True))
        store.append(_row(0))
        store.append(replace(_row(0), episode_id="A/s/1"))
        restored = InMemoryReplayStore(2)
        restored.load_state_dict(store.state_dict())
        with pytest.raises(ValueError, match="endpoint"):
            ReplayAdmission().reserve(restored, [transition_to_wire(_row(2))])

    store = InMemoryReplayStore(3)
    store.append(_row(2, terminal=True))
    store.append(_row(0))
    for step in (0, 1):
        store.append(replace(_row(step), episode_id="B/s/0"))
    checkpoint = store.state_dict()
    with subtests.test(episode="incomplete", stage="live"):
        _assert_incomplete_episode_boundary(store)
    with subtests.test(episode="incomplete", stage="restored"):
        restored = InMemoryReplayStore(3)
        restored.load_state_dict(checkpoint)
        _assert_incomplete_episode_boundary(restored)


def _assert_incomplete_episode_boundary(store: InMemoryReplayStore) -> None:
    admission = ReplayAdmission()
    for rejected in (_row(3), _row(2, terminal=True), _row(1, terminal=True)):
        with pytest.raises(ValueError, match=r"endpoint|duplicate"):
            admission.reserve(store, [transition_to_wire(rejected)])

    # The missing step arrives as the last resident row of this episode is replaced.
    earlier = admission.reserve(store, [transition_to_wire(_row(1))])
    assert earlier is not None
    admission.append(store, earlier)
    with pytest.raises(ValueError, match="endpoint"):
        admission.reserve(store, [transition_to_wire(_row(3))])

    for step in range(store.capacity):
        store.append(replace(_row(step), episode_id="B/s/1"))
    assert admission.reserve(store, [transition_to_wire(_row(3))]) is not None


def test_pending_and_resident_episode_guards_survive_prune(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for drain in (True, False):
        stage = "resident" if drain else "pending"
        with subtests.test(stage=stage):
            _assert_episode_guards(tmp_path / stage, drain=drain)


def _assert_episode_guards(tmp_path: Path, *, drain: bool) -> None:
    with _coordinator(tmp_path, 8) as c:
        missing = replace(_row(1), step=None)
        with pytest.raises(RuntimeError, match=r"INVALID_ARGUMENT.*numbered"):
            _submit(c, 0, [_row(0), missing, _row(1)])
        assert not c.journal.has_history()
        _submit(c, 0, [_row(0)])
        if drain:
            c._drain_rollouts(4)
        with pytest.raises(RuntimeError, match=r"INVALID_ARGUMENT.*numbered"):
            _submit(c, 1, [missing])
        _submit(c, 1, [_row(2, terminal=True)])
        if drain:
            c._drain_rollouts(4)
        for rejected in (_row(3), _row(1, terminal=True), _row(0)):
            with pytest.raises(RuntimeError, match="INVALID_ARGUMENT"):
                _submit(c, 2, [rejected])
        _submit(c, 2, [_row(1)])
        c._drain_rollouts(4)
        assert c.counters.transitions == 3
        path = _save(c)
        assert c.journal.pruned_through == 3
        assert not c.journal.has_rows()
    with _coordinator(tmp_path, 8) as resumed:
        resumed.restore_checkpoint(path)
        assert resumed.counters.transitions == 3
        store = resumed.run.replay_store
        assert [row.step for row in store.get(store.available_ids())] == [0, 2, 1]
        with pytest.raises(RuntimeError, match=r"INVALID_ARGUMENT.*endpoint"):
            _submit(resumed, 3, [_row(3)])
        assert not resumed.journal.has_rows()
