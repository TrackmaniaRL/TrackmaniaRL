"""In-process crash tests. No game, gRPC listener or external tracker."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Any, cast

import pytest
import torch
from google.protobuf.wrappers_pb2 import BytesValue

from tests.integration.runtime.distributed_runtime_support import _DISTRIBUTED_TOKEN, _Context
from trackmaniarl.core.checkpoints.schema import prune_checkpoint_family
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.logging import JsonlRunLogger
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.distributed.actor.metrics import summarize_episode
from trackmaniarl.distributed.coordinator import learning
from trackmaniarl.distributed.coordinator import runtime as coordinator_runtime
from trackmaniarl.distributed.coordinator.metrics import emit_metrics_if_ready
from trackmaniarl.distributed.coordinator.policy import PolicyPublicationMode
from trackmaniarl.distributed.coordinator.service import Coordinator
from trackmaniarl.distributed.coordinator.types import CoordinatorConfig
from trackmaniarl.distributed.journal.recovery import recovery_copy
from trackmaniarl.distributed.journal.store import (
    JournalPayloadConflictError,
    JournalSchemaError,
    RolloutJournal,
)
from trackmaniarl.distributed.protocol import PROTOCOL_VERSION
from trackmaniarl.recipes.cpu import cpu_dqn

_BASE = {
    "protocol_version": PROTOCOL_VERSION,
    "fingerprint": "cpu-test",
    "actor_id": "cpu",
    "session_id": "session",
}


def _spec() -> RunSpec:
    settings = cpu_dqn().model_dump()
    settings["runtime"] = "async"
    settings["components"].update(evaluator=None, environment=None)
    settings["components"]["replay_store"]["kwargs"]["capacity"] = 2
    settings["training"].update(
        total_transitions=4,
        warmup_transitions=0,
        batch_size=2,
        metrics_interval_updates=50,
        checkpoint_interval_updates=4,
        checkpoint_milestones=(4,),
        save_final_checkpoint=True,
    )
    settings["distributed"].update(
        strict_update_budget=True,
        max_update_credit=2,
        rollout_chunk_transitions=2,
    )
    return RunSpec.model_validate(settings)


@contextmanager
def _coordinator(
    root: Path, checkpoint: Path | None = None, *, spec: RunSpec | None = None
) -> Iterator[Coordinator]:
    run = resolve_run(spec or _spec(), base_dir=root)
    config = CoordinatorConfig("127.0.0.1:0", _DISTRIBUTED_TOKEN, "cpu-test", checkpoint)
    coordinator = Coordinator(run, config)
    try:
        run.learner.setup(run.learner_context(restoring_checkpoint=checkpoint is not None))
        if checkpoint is not None:
            coordinator.restore_checkpoint(checkpoint)
        coordinator._publish_policy(PolicyPublicationMode.FORCED)
        yield coordinator
    finally:
        coordinator._close_runtime()
        run.logger.close()


def _rollout(coordinator: Coordinator, sequence: int) -> dict[str, Any]:
    episode = f"cpu/session/{sequence}"
    rows = [
        {
            "observation": torch.eye(3)[i],
            "next_observation": torch.eye(3)[i + 1],
            "action": i,
            "reward": float(sequence + 1),
            "terminated": i == 1,
            "truncated": False,
            "info": {"policy_version": 0, "policy_generation": coordinator._policy_generation},
            "episode_id": episode,
            "step": i,
        }
        for i in range(2)
    ]
    info = {
        "termination_reason": "finished",
        "race_time_ms": 40000 - 2580 * sequence,
        "policy_version": 0,
    }
    summary = {
        **summarize_episode(1.0, info, 2),
        "episode_id": episode,
        "policy_generation": coordinator._policy_generation,
    }
    return {
        **_BASE,
        "sequence": sequence,
        "policy_version": 0,
        "transitions": rows,
        "episodes": [summary],
        "evaluations": [],
        "evaluation_snapshot": b"",
    }


def _submit(coordinator: Coordinator, value: Mapping[str, Any]) -> dict[str, Any]:
    request = BytesValue(value=coordinator.codec.encode(value))
    context = cast(Any, _Context(f"Bearer {_DISTRIBUTED_TOKEN}"))
    response = coordinator._submit(request, context)
    return dict(coordinator.codec.decode(response.value))


def _save(coordinator: Coordinator) -> Path:
    path = coordinator._checkpoint()
    coordinator._checkpoint_writer.wait()
    return path


def _events(path: Path, name: str) -> list[dict[str, Any]]:
    records = (json.loads(row) for row in path.read_bytes().splitlines())
    return [record["payload"] for record in records if record["event"] == name]


def assert_metric_tail(root: Path) -> None:
    for count in (49, 50, 51):
        with _coordinator(root / str(count)) as c:
            for index in range(1, count + 1):
                c.counters.updates = index
                metrics = {"critic_updates": 1.0, "actor_updates": float(index % 2 == 0)}
                if index % 2 == 0:
                    metrics["loss/actor"] = 1.0
                c._metrics.add(metrics)
                emit_metrics_if_ready(c)
            emit_metrics_if_ready(c, final=True)
            emit_metrics_if_ready(c, final=True)
            events = _events(c.run.run_dir / "events.jsonl", "train/update")
            assert len(events) == 1 + int(count > 50)
            assert sum(item["window_updates"] for item in events) == count
            assert sum(item["critic_updates"] for item in events) == count
            assert sum(item["actor_updates"] for item in events) == count // 2
            assert ("loss/actor" in events[-1]) == (count != 51)


def assert_strict_recovery(root: Path, *, expired: bool = False) -> None:
    with _coordinator(root) as c:
        baseline = _save(c)
        history = c.run.run_dir / "events.jsonl"
        assert _submit(c, _rollout(c, 0))["accepted"]
        assert _submit(c, _rollout(c, 1))["accepted"]
        # The first two updates must happen before the second chunk
        # completely replaces the first in the two-slot replay.
        c._last_heartbeats["cpu"] = monotonic() - (9999 if expired else 0)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(learning, "_checkpoint_if_due", lambda _c: None)
            c._learn()
        expected = c.run.learner.state_dict()
        assert c.counters.updates == 4
        assert _submit(c, _rollout(c, 1))["duplicate"]
        assert _submit(c, _rollout(c, 2))["reason"] == "admission_closed"
    # Simulate the missing final episode and an interrupted line on disk.
    lines = history.read_bytes().splitlines(keepends=True)
    keep = [line for line in lines if json.loads(line)["event"] != "train/episode"]
    history.write_bytes(b"".join(keep) + b'{"event":')
    for _ in range(2):
        with _coordinator(root, baseline) as resumed:
            assert resumed.counters.updates == 2
            assert resumed.counters.recent_finishes == [True, True]
            assert resumed.counters.best_finish_time_s == pytest.approx(37.42)
            assert not resumed._last_heartbeats
    assert len(_events(history, "train/episode")) == 2
    assert len(_events(history, "train/resumed")) == 2
    assert (
        _events(history, "train/resumed")[0]["checkpoint_sha256"]
        == hashlib.sha256(baseline.read_bytes()).hexdigest()
    )
    resume = _events(history, "train/resumed")[0]
    assert resume["counters_before"]["updates"] == resume["counters_before"]["transitions"] == 0
    assert resume["counters_after"]["updates"] == 2
    assert resume["counters_after"]["transitions"] == 4
    assert resume["metric_segment_id"] != resume["previous_metric_segment_id"]
    assert _events(history, "train/episode")[1]["finish_rate_last_100"] == 1.0
    assert next(history.parent.glob("events.*.partial")).read_bytes() == b'{"event":'
    with _coordinator(root, baseline) as resumed:
        result = coordinator_runtime._run_learning(resumed)
        saved = resumed.run.checkpoint_codec.load(result.checkpoints[-1])
        assert saved["training_completed"] is True
        assert saved["distributed"]["updates"] == 4
        milestone = next(result.checkpoints[-1].parent.glob("milestone-*.pt"))
        assert resumed.run.checkpoint_codec.load(milestone)["training_completed"] is False
        for key in ("online", "target", "optimizers"):
            torch.testing.assert_close(saved["learner"][key], expected[key], rtol=0, atol=0)
        assert _events(history, "train/update")[-1]["window_updates"] == 4


def assert_batch_history(root: Path) -> None:
    with _coordinator(root) as c:
        history = c.run.run_dir / "events.jsonl"
        batch = _rollout(c, 0)
        first = batch["episodes"][0]
        failure = summarize_episode(
            0.0, {"termination_reason": "no_progress", "policy_version": 0}, 1
        )
        batch["episodes"].extend(
            {
                **failure,
                "episode_id": f"cpu/session/{index}",
                "policy_generation": c._policy_generation,
            }
            for index in range(1, 100)
        )
        batch["episodes"].append({**first, "episode_id": "cpu/session/100"})
        batch["evaluations"] = [failure, failure]
        batch["evaluation_snapshot"] = c._policy_payload
        path = _save(c)
        assert _submit(c, batch)["accepted"]
        c._drain_rollouts(1)
        expected = c.counters.recent_finishes
        assert len(expected) == 100
        assert sum(expected) == 1
    # Interrupted writes can leave a gap even within a multi-episode row.
    lines = history.read_bytes().splitlines(keepends=True)
    keep = []
    for line in lines:
        record = json.loads(line)
        if record["event"] == "eval/summary":
            continue
        if record["event"] in {"train/episode", "eval/episode"} and record["payload"]["index"] == 2:
            continue
        keep.append(line)
    history.write_bytes(b"".join(keep))
    for _ in range(2):
        with _coordinator(root, path) as resumed:
            assert resumed.counters.recent_finishes == expected
            assert resumed.counters.recent_finish_metrics()["finish_rate_last_100"] == 0.01
            assert resumed.counters.evaluations == 2
    for event, total in (("train/episode", 101), ("eval/episode", 2), ("eval/summary", 1)):
        rows = _events(history, event)
        assert len(rows) == total
        assert {row["journal_position"] for row in rows} == set(range(total))
        assert sum(row["recovered_from_wal"] for row in rows) == 1
        if event == "eval/episode":
            assert all(row["trial_status"] == "completed" for row in rows)


def assert_rewind_rejected(root: Path) -> None:
    with _coordinator(root) as c:
        earlier = _save(c)
        c.counters.updates = 5
        newer = _save(c)
        assert _submit(c, _rollout(c, 0))["accepted"]
        with pytest.raises(ValueError, match="Cannot rewind"):
            c.restore_checkpoint(earlier)
        assert c.journal.has_rows()
        assert newer.exists()
    for keep in (1, 2):
        directory = root / str(keep) / "checkpoints"
        directory.mkdir(parents=True)
        for update in (1, 2, 3):
            (directory / f"distributed-update-{update:08d}.pt").touch()
        saved = directory / "distributed-update-00000001.pt"
        prune_checkpoint_family(saved, directory, keep)
        assert saved.is_file()
        assert len(list(directory.glob("*.pt"))) == keep
    path = root / "tail"
    path.mkdir()
    history = path / "events.jsonl"
    history.write_bytes(b'{"event":"existing","payload":{}}')
    logger = JsonlRunLogger(path)
    try:
        logger.log("next", {})
    finally:
        logger.close()
    assert _events(history, "existing") == [{}]
    assert _events(history, "next") == [{}]


def assert_bootstrap_checkpoint(root: Path) -> None:
    settings = _spec().model_dump()
    settings["training"].update(
        save_final_checkpoint=False, checkpoint_interval_updates=None, checkpoint_milestones=()
    )
    spec = RunSpec.model_validate(settings)
    with _coordinator(root, spec=spec) as c, pytest.MonkeyPatch.context() as patch:
        baseline = c.run.run_dir / "checkpoints" / "distributed-update-00000000.pt"

        def first_request() -> None:
            assert baseline.is_file()
            assert _submit(c, _rollout(c, 0))["accepted"]
            raise KeyboardInterrupt

        # The fixture has already set up the learner. Interrupt before the loop.
        patch.setattr(c, "_prepare_training", lambda: None)
        patch.setattr(c, "_start_server", first_request)
        with pytest.raises(KeyboardInterrupt):
            coordinator_runtime._run_forever(c)
    with _coordinator(root, baseline, spec=spec) as resumed:
        assert resumed.counters.transitions == 2
        assert _submit(resumed, _rollout(c, 0))["duplicate"]


def assert_damaged_backup_rejected(root: Path) -> None:
    path = root / "rollouts.sqlite3"
    with closing(RolloutJournal(path)) as journal:
        journal.append("session", 0, b"acknowledged")
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE chunks SET payload = ?", (b"other",))
    with (
        closing(RolloutJournal(path)) as journal,
        pytest.raises(JournalSchemaError, match="SHA-256"),
    ):
        list(journal.rows_after(0))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DELETE FROM chunks")
    with pytest.raises(JournalSchemaError, match="missing acknowledged row 1"):
        RolloutJournal(path).close()


def assert_quarantine_copy(root: Path) -> None:
    with _coordinator(root / "source") as c:
        journal_path, parent = c.journal.path, c.journal.identity
        destination = root / "copy" / c.run.run_dir.relative_to(root / "source")
        baseline = _save(c)
        invalid = _rollout(c, 0)
        invalid["transitions"][1]["action"] = torch.ones(3)
        payload = c.codec.encode(invalid)
        row, _ = c.journal.append("session", 0, payload)
        assert _submit(c, _rollout(c, 1))["accepted"]
    with pytest.raises(ValueError, match="SHA-256"):
        recovery_copy(journal_path, baseline, destination, quarantine={row: "0" * 64})
    assert not destination.exists()
    digest = hashlib.sha256(payload).hexdigest()
    fresh = recovery_copy(journal_path, baseline, destination, quarantine={row: digest})
    manifest = json.loads((destination / "recovery.json").read_text(encoding="utf-8"))
    assert manifest["parent_journal_id"] == parent
    assert manifest["quarantined_rows"][0]["sha256"] == digest
    with pytest.raises(FileExistsError):
        recovery_copy(journal_path, baseline, destination, quarantine={row: digest})
    with _coordinator(root / "copy", fresh) as restored:
        assert restored.journal.identity != parent
        assert restored.counters.transitions == 2
        assert restored.counters.journal_applied_frontier == 2
        with pytest.raises(JournalPayloadConflictError, match="quarantined"):
            restored.journal.append("session", 0, payload)
        with pytest.raises(ValueError, match="different rollout journal"):
            restored.restore_checkpoint(baseline)
    with closing(RolloutJournal(journal_path)) as original:
        assert original.identity == parent
        assert original.statistics(0).pending_rows == 2
        assert original.has_receipt("session", 0, payload)


def assert_close_barrier(root: Path) -> None:
    with _coordinator(root) as c, pytest.MonkeyPatch.context() as patch:
        assert _submit(c, _rollout(c, 0))["accepted"]
        assert _submit(c, _rollout(c, 1))["accepted"]
        c._last_heartbeats["cpu"] = monotonic()
        started = Event()
        append = c.journal.append
        original_close = learning.close_admission

        def delayed(*args: Any, **kwargs: Any) -> tuple[int, bool]:
            started.set()
            with c._admission:
                assert c._admission.wait_for(lambda: c._admission_closed, timeout=10)
            return append(*args, **kwargs)

        def close(coordinator: Coordinator) -> None:
            # Release the pending writer only after the learner saw an empty WAL.
            with coordinator._admission:
                coordinator._admission.notify_all()
                original_close(coordinator)

        patch.setattr(c.journal, "append", delayed)
        patch.setattr(learning, "close_admission", close)
        with ThreadPoolExecutor(max_workers=1) as pool:
            late = pool.submit(_submit, c, _rollout(c, 2))
            assert started.wait(timeout=10)
            result = coordinator_runtime._run_learning(c)
            assert late.result(timeout=10)["accepted"]
        assert result.transitions == result.updates == 6
        saved = c.run.checkpoint_codec.load(result.checkpoints[-1])
        assert saved["training_completed"] is True
        assert saved["distributed"]["journal_applied_frontier"] == 3
        assert not c.journal.has_rows()
        assert _submit(c, _rollout(c, 2))["duplicate"]
        assert not _submit(c, _rollout(c, 3))["accepted"]


def assert_admission(root: Path) -> None:
    with _coordinator(root) as c:
        generation = c._policy_generation
        message = _rollout(c, 0)
        incomplete = _rollout(c, 0)
        del incomplete["transitions"][0]["info"]["policy_generation"]
        assert _submit(c, incomplete)["reason"] == "stale_policy_generation"
        assert _submit(c, message)["accepted"]
        assert _submit(c, message)["duplicate"]
        incompatible = _rollout(c, 1)
        incompatible["transitions"][1]["action"] = torch.ones(3)
        duplicate = _rollout(c, 0)
        duplicate["sequence"] = 1
        mismatch = _rollout(c, 1)
        for row in mismatch["transitions"]:
            row["info"]["policy_version"] = 1
        for invalid in (incompatible, duplicate, mismatch):
            with pytest.raises(RuntimeError, match="INVALID_ARGUMENT"):
                _submit(c, invalid)
        assert c.journal.statistics(0).pending_rows == 1
        baseline = _save(c)
    with _coordinator(root, baseline) as c:
        assert c._policy_generation != generation
        assert _submit(c, message)["duplicate"]
        stale = _rollout(c, 1)
        stale["transitions"][0]["info"]["policy_generation"] = generation
        rejected = _submit(c, stale)
        assert rejected["force_refresh"]
        assert rejected["reason"] == "stale_policy_generation"
        assert not _submit(c, {**_rollout(c, 1), "policy_version": 2})["accepted"]
        context = cast(Any, _Context(f"Bearer {_DISTRIBUTED_TOKEN}"))
        for epoch in (generation, c._policy_generation):
            payload = {**_BASE, "current_version": 0, "policy_generation": epoch}
            response = c._policy(BytesValue(value=c.codec.encode(payload)), context)
            policy = c.codec.decode(response.value)
            assert policy["policy_generation"] == c._policy_generation
            assert bool(policy["snapshot"]) == (epoch != c._policy_generation)
