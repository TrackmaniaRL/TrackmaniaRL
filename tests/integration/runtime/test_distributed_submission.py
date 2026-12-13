from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from google.protobuf.wrappers_pb2 import BytesValue

from tests.integration.runtime.distributed_runtime_support import (
    _DISTRIBUTED_TOKEN,
    _Context,
    _ephemeral_port,
    _resolved_run,
)
from trackmaniarl.distributed.actor_metrics import summarize_episode
from trackmaniarl.distributed.coordinator import Coordinator
from trackmaniarl.distributed.coordinator_types import CoordinatorConfig
from trackmaniarl.distributed.protocol import PROTOCOL_VERSION


def _coordinator(tmp_path: Path, run_id: str) -> Coordinator:
    training = {
        "total_transitions": 10,
        "warmup_transitions": 10,
        "checkpoint_interval_updates": None,
    }
    run = _resolved_run(tmp_path, run_id, training)
    config = CoordinatorConfig(f"127.0.0.1:{_ephemeral_port()}", _DISTRIBUTED_TOKEN, "fingerprint")
    return Coordinator(run, config)


def _base_payload(sequence: int) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "fingerprint": "fingerprint",
        "actor_id": "actor",
        "session_id": "session",
        "sequence": sequence,
        "policy_version": 0,
        "transitions": [],
        "episodes": [],
        "evaluations": [],
        "evaluation_snapshot": b"",
    }


def _request(coordinator: Coordinator, payload: dict[str, Any]) -> BytesValue:
    return BytesValue(value=coordinator.codec.encode(payload))


def _submit(coordinator: Coordinator, request: BytesValue) -> BytesValue:
    context = cast(Any, _Context(f"Bearer {_DISTRIBUTED_TOKEN}"))
    return coordinator._submit(request, context)


def _close(coordinator: Coordinator) -> None:
    coordinator._checkpoint_writer.close()
    coordinator.journal.close()


def _empty_request(coordinator: Coordinator, sequence: int) -> BytesValue:
    return _request(coordinator, _base_payload(sequence))


def test_reassigned_evaluation_is_counted_once_even_after_recovery(tmp_path: Path) -> None:
    coordinator = _coordinator(tmp_path, "evaluation-deduplicate")
    coordinator._evaluation_due.add("actor")
    coordinator.counters.policy_version = 1
    coordinator._policy_payload = coordinator.codec.encode({"model": {}})
    try:
        first = coordinator.codec.decode(_submit(coordinator, _empty_request(coordinator, 0)).value)
        new_request = _base_payload(0)
        new_request["session_id"] = "new-session"
        _submit(coordinator, _request(coordinator, new_request))
        for session in ("session", "new-session"):
            payload = _base_payload(1)
            payload["session_id"] = session
            summary = summarize_episode(
                0.0,
                {
                    "policy_version": 1,
                    "termination_reason": "finished",
                    "race_time_ms": 10_000.0 if session == "session" else 36_000.0,
                },
                1,
            )
            summary["evaluation_assignment_id"] = first["evaluation_assignment_id"]
            payload["evaluations"] = [summary]
            payload["evaluation_snapshot"] = coordinator._policy_payload
            _submit(coordinator, _request(coordinator, payload))
        coordinator._recovering = True
        for row_id, raw in coordinator.journal.rows_after(0):
            coordinator._ingest(coordinator.codec.decode(raw), row_id)
        assert coordinator.counters.evaluations == 1
        assert coordinator.counters.evaluation_finishes == 1
        assert coordinator.counters.evaluation_bucket_finishes["sub_36"] == 0
    finally:
        _close(coordinator)

    # The durable marker must not suppress replay of the canonical row when a
    # crash occurs before its effects reach a checkpoint.
    coordinator = _coordinator(tmp_path, "evaluation-deduplicate")
    try:
        coordinator._recovering = True
        for row_id, raw in coordinator.journal.rows_after(0):
            coordinator._ingest(coordinator.codec.decode(raw), row_id)
        assert coordinator.counters.evaluations == 1
        assert coordinator.counters.evaluation_finishes == 1
        assert coordinator.counters.evaluation_bucket_finishes["sub_36"] == 0
        coordinator.journal.prune(coordinator.counters.journal_applied_frontier)
    finally:
        _close(coordinator)

    coordinator = _coordinator(tmp_path, "evaluation-deduplicate")
    try:
        assert coordinator.journal.evaluation_row_accepted(3) is False
        assert coordinator.journal.evaluation_row_accepted(4) is True
    finally:
        _close(coordinator)


def test_evaluation_admission_is_atomic_with_journal_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coordinator = _coordinator(tmp_path, "evaluation-admission-atomic")
    coordinator._evaluation_due.add("actor")
    coordinator.counters.policy_version = 1
    coordinator._policy_payload = coordinator.codec.encode({"model": {}})
    try:
        first = coordinator.codec.decode(_submit(coordinator, _empty_request(coordinator, 0)).value)
        payload = _base_payload(1)
        summary = summarize_episode(
            0.0,
            {"policy_version": 1, "termination_reason": "finished", "race_time_ms": 36_000.0},
            1,
        )
        summary["evaluation_assignment_id"] = first["evaluation_assignment_id"]
        payload["evaluations"] = [summary]
        payload["evaluation_snapshot"] = coordinator._policy_payload
        request = _request(coordinator, payload)

        def fail(*_: object) -> bool:
            raise RuntimeError("simulated admission failure")

        with monkeypatch.context() as context:
            context.setattr(coordinator.journal, "_claim_canonical_evaluation", fail)
            with pytest.raises(RuntimeError, match="simulated admission failure"):
                _submit(coordinator, request)
        assert not coordinator.journal.has_receipt("session", 1, request.value)
        assert len(list(coordinator.journal.rows_after(0))) == 1
        response = coordinator.codec.decode(_submit(coordinator, request).value)
        assert response["accepted"] is True
        coordinator._recovering = True
        for row_id, raw in coordinator.journal.rows_after(0):
            coordinator._ingest(coordinator.codec.decode(raw), row_id)
        assert coordinator.counters.evaluations == 1
    finally:
        _close(coordinator)


def test_evaluation_admission_survives_crash_before_ack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trackmaniarl.distributed import coordinator_submission

    coordinator = _coordinator(tmp_path, "evaluation-admission-crash")
    coordinator._evaluation_due.add("actor")
    coordinator.counters.policy_version = 1
    coordinator._policy_payload = coordinator.codec.encode({"model": {}})
    try:
        first = coordinator.codec.decode(_submit(coordinator, _empty_request(coordinator, 0)).value)
        payload = _base_payload(1)
        summary = summarize_episode(
            0.0,
            {"policy_version": 1, "termination_reason": "finished", "race_time_ms": 36_000.0},
            1,
        )
        summary["evaluation_assignment_id"] = first["evaluation_assignment_id"]
        payload["evaluations"] = [summary]
        payload["evaluation_snapshot"] = coordinator._policy_payload
        request = _request(coordinator, payload)

        def fail(*_: object) -> None:
            raise RuntimeError("simulated crash after append")

        with monkeypatch.context() as context:
            context.setattr(coordinator_submission, "_assign_evaluation", fail)
            with pytest.raises(RuntimeError, match="simulated crash after append"):
                _submit(coordinator, request)
        assert coordinator.journal.has_receipt("session", 1, request.value)
    finally:
        _close(coordinator)

    restarted = _coordinator(tmp_path, "evaluation-admission-crash")
    try:
        restarted._recovering = True
        for row_id, raw in restarted.journal.rows_after(0):
            restarted._ingest(restarted.codec.decode(raw), row_id)
        assert restarted.counters.evaluations == 1
        response = restarted.codec.decode(_submit(restarted, request).value)
        assert response["accepted"] is True
        assert response["duplicate"] is True
        assert "actor" not in restarted._evaluation_assignments
    finally:
        _close(restarted)
