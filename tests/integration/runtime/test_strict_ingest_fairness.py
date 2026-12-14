"""Durable accepted rows must wait for owed updates without being lost or reordered."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np
import pytest

from tests.integration.runtime.distributed_runtime_support import _DISTRIBUTED_TOKEN, _resolved_run
from trackmaniarl.core.config.spec import DistributedSpec
from trackmaniarl.core.data import Transition
from trackmaniarl.distributed.coordinator.rpc import _policy_response
from trackmaniarl.distributed.coordinator.service import Coordinator
from trackmaniarl.distributed.coordinator.types import CoordinatorConfig
from trackmaniarl.distributed.protocol import PROTOCOL_VERSION, transition_to_wire


def _transition(number: int) -> Transition:
    return Transition(
        observation=np.array([number], dtype=np.float32),
        action=0,
        reward=float(number),
        next_observation=np.array([number + 1], dtype=np.float32),
        terminated=True,
        truncated=False,
        episode_id=f"actor/session/{number}",
        step=0,
    )


@pytest.fixture
def coordinator(tmp_path: Path) -> Iterator[Coordinator]:
    run = _resolved_run(
        tmp_path,
        "fairness",
        {
            "total_transitions": 100,
            "batch_size": 1,
            "warmup_transitions": 1,
            "updates_per_transition": 0.25,
            "checkpoint_interval_updates": None,
        },
    )
    spec = run.spec.model_copy(
        update={
            "distributed": DistributedSpec(
                strict_update_budget=True,
                rollout_chunk_transitions=1,
                max_update_credit=2,
            )
        }
    )
    result = Coordinator(
        replace(run, spec=spec), CoordinatorConfig("127.0.0.1:0", _DISTRIBUTED_TOKEN, "fingerprint")
    )
    result.run.replay_store.append(_transition(0))
    result.counters.transitions = 1
    result._last_heartbeats["actor"] = monotonic()
    try:
        yield result
    finally:
        result._checkpoint_writer.close()
        result.journal.close()


def _append(coordinator: Coordinator, count: int) -> None:
    for number in range(1, count + 1):
        payload = coordinator.codec.encode(
            {
                "protocol_version": PROTOCOL_VERSION,
                "fingerprint": "fingerprint",
                "actor_id": "actor",
                "session_id": "session",
                "sequence": number,
                "policy_version": 0,
                "transitions": [transition_to_wire(_transition(number))],
                "episodes": [],
                "evaluations": [],
                "evaluation_snapshot": b"",
            }
        )
        row, inserted = coordinator.journal.append("session", number, payload)
        assert inserted
        coordinator._rollouts.put((row, monotonic()))


def test_owed_updates_preserve_durable_rows_and_release_submit_wakeups(
    coordinator: Coordinator,
) -> None:
    coordinator.counters.update_credit = 2.0
    training = coordinator.run.spec.training
    original = coordinator.run
    spec = original.spec.model_copy(
        update={"training": training.model_copy(update={"batch_size": 2})}
    )
    coordinator.run = replace(original, spec=spec)
    assert _policy_response(coordinator, 0, -1)["collect_allowed"]
    coordinator.run = original
    _append(coordinator, 3)
    coordinator._drain_rollouts(64)
    assert coordinator._rollouts.empty()
    assert coordinator.journal.statistics(0).pending_rows == 3
    assert coordinator.counters.journal_applied_frontier == 0
    assert not _policy_response(coordinator, 0, -1)["collect_allowed"]
    coordinator.counters.update_credit = 0.0
    coordinator._drain_rollouts(64)
    assert coordinator.counters.journal_applied_frontier == 3
    assert coordinator.journal.statistics(3).pending_rows == 0
    assert [row.reward for row in coordinator.run.replay_store.get([0, 1, 2, 3])] == [
        0.0,
        1.0,
        2.0,
        3.0,
    ]
    assert coordinator.counters.update_credit == 0.75
    assert _policy_response(coordinator, 0, -1)["collect_allowed"]


def test_inactive_actor_does_not_change_strict_training_order(coordinator: Coordinator) -> None:
    from trackmaniarl.distributed.coordinator.learning import ready_to_update

    coordinator._last_heartbeats.clear()
    coordinator.counters.update_credit = 1.0
    assert not ready_to_update(coordinator)
    _append(coordinator, 1)
    coordinator._drain_rollouts(64)
    assert coordinator.counters.journal_applied_frontier == 0
    assert ready_to_update(coordinator)
    coordinator.counters.update_credit = 0.0
    coordinator._drain_rollouts(64)
    assert coordinator.counters.journal_applied_frontier == 1


def test_new_heartbeat_survives_stale_timeout(coordinator: Coordinator) -> None:
    from trackmaniarl.distributed.coordinator.metrics import _record_actor_timeout

    fresh = coordinator._last_heartbeats["actor"]
    _record_actor_timeout(coordinator, "actor", fresh - 9999)
    assert coordinator._last_heartbeats["actor"] == fresh
    assert "actor/timeout" not in coordinator.run.logger.events


def test_checkpoint_cannot_skip_acknowledged_row_before_restore(coordinator: Coordinator) -> None:
    path = coordinator._checkpoint()
    coordinator._checkpoint_writer.wait()
    _append(coordinator, 1)
    codec = coordinator.run.checkpoint_codec
    original = codec.load(path)
    original["distributed"]["journal_applied_frontier"] = 1
    codec.save(original, path)
    with pytest.raises(ValueError, match="actor sequences"):
        coordinator.restore_checkpoint(path)
    assert coordinator.counters.journal_applied_frontier == 0
    assert coordinator.journal.has_rows_after(0)
    assert len(coordinator.run.replay_store) == 1


def test_budget_wait_releases_once_before_sleep_and_never_while_allowed() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from trackmaniarl.distributed.actor.collection import CollectionContext, _wait_for_update_budget

    events: list[str] = []
    allowed = Mock()
    allowed.is_set.side_effect = [True, False, False, True]
    stop = Mock()
    stop.is_set.return_value = False
    stop.wait.side_effect = lambda _: events.append("wait")
    runtime = SimpleNamespace(
        spec=SimpleNamespace(distributed=SimpleNamespace(strict_update_budget=True)),
        actor_id="actor",
        stop=stop,
        collect_allowed=allowed,
    )
    environment = SimpleNamespace(
        release_controls=lambda: events.append("controls"),
        release_idle_session=lambda: events.append("idle"),
    )
    context = CollectionContext(runtime, environment, None)
    assert _wait_for_update_budget(context)
    assert not events
    assert _wait_for_update_budget(context)
    assert events == ["controls", "idle", "wait", "wait"]
