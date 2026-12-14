from __future__ import annotations

import multiprocessing
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from tests.integration.runtime.distributed_runtime_support import (
    _DISTRIBUTED_TOKEN,
    _resolved_run,
    _submit_rollout_then_exit,
)
from trackmaniarl.distributed.coordinator.service import Coordinator
from trackmaniarl.distributed.coordinator.support import _AsyncCheckpointWriter, _CheckpointWrite
from trackmaniarl.distributed.coordinator.types import CoordinatorConfig
from trackmaniarl.distributed.journal.store import RolloutJournal


def _training() -> dict[str, int | None]:
    return {
        "total_transitions": 10,
        "warmup_transitions": 10,
        "checkpoint_interval_updates": None,
    }


def _close(coordinator: Coordinator) -> None:
    coordinator._checkpoint_writer.close()
    coordinator.journal.close()


def test_coordinator_recovers_submit_committed_before_learner_process_exit(
    tmp_path: Path,
) -> None:
    _assert_crashed_submit(tmp_path)
    run = _resolved_run(tmp_path, "learner-crash-after-submit", _training())
    coordinator = Coordinator(
        run, CoordinatorConfig("127.0.0.1:0", _DISTRIBUTED_TOKEN, "fingerprint")
    )
    try:
        assert len(run.replay_store) == 0
        coordinator._recover_journal(0)
        _assert_crash_recovery(coordinator)
    finally:
        _close(coordinator)


def _assert_crashed_submit(tmp_path: Path) -> None:
    context = multiprocessing.get_context("spawn")
    process = context.Process(target=_submit_rollout_then_exit, args=(str(tmp_path),))
    process.start()
    process.join(timeout=15.0)
    assert not process.is_alive()
    assert process.exitcode == 25


def _assert_crash_recovery(coordinator: Coordinator) -> None:
    run = coordinator.run
    assert len(run.replay_store) == 1
    assert coordinator.counters.transitions == 1
    assert coordinator.counters.journal_applied_frontier == 1
    assert run.replay_store.get([0])[0].step == 7
    recovery = dict(run.logger.records)["distributed/wal_recovery"]
    assert recovery["rows"] == 1
    assert recovery["recovered_transitions"] == 1


def test_rollout_receipt_survives_prune_and_rejects_unsafe_rollback(tmp_path: Path) -> None:
    path = tmp_path / "rollouts.sqlite3"
    journal = RolloutJournal(path)
    foreign = RolloutJournal(tmp_path / "foreign.sqlite3")
    try:
        row_id, inserted = journal.append("session", 0, b"payload")
        assert inserted

        journal.prune(row_id)
        journal.close()
        journal = RolloutJournal(path)

        assert journal.pruned_through == row_id
        assert not journal.has_rows()
        assert journal.append("session", 0, b"payload") == (row_id, False)
        _assert_unsafe_rollbacks(journal, foreign, row_id)
    finally:
        foreign.close()
        journal.close()


def _assert_unsafe_rollbacks(journal: RolloutJournal, foreign: RolloutJournal, row_id: int) -> None:
    with pytest.raises(ValueError, match="predates data already pruned"):
        journal.validate_checkpoint(journal.identity, row_id - 1)
    with pytest.raises(ValueError, match="different rollout journal"):
        foreign.validate_checkpoint(journal.identity, 0)
    with pytest.raises(ValueError, match="ahead of durable WAL history"):
        journal.validate_checkpoint(journal.identity, row_id + 1)


class _PartialWriteCodec:
    def save(self, state: Mapping[str, Any], path: Path) -> None:
        del state
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"partial")
        raise OSError("simulated checkpoint crash")


def test_failed_checkpoint_never_advances_the_pruned_frontier(tmp_path: Path) -> None:
    journal = RolloutJournal(tmp_path / "rollouts.sqlite3")
    row_id, _ = journal.append("session", 0, b"payload")
    writer = _AsyncCheckpointWriter(_PartialWriteCodec())
    try:
        writer.submit(
            _CheckpointWrite({}, tmp_path / "checkpoint.pt", lambda: journal.prune(row_id), None)
        )
        with pytest.raises(OSError, match="simulated checkpoint crash"):
            writer.wait()

        assert journal.pruned_through == 0
        assert [stored_id for stored_id, _ in journal.rows_after(0)] == [row_id]
    finally:
        writer.close()
        journal.close()


def test_receipt_history_survives_pruning_and_detects_lost_pairs(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for deleted, prune in ((2, 0), (3, 0), (1, 2)):
        with subtests.test(deleted_row=deleted, pruned_through=prune):
            _assert_incomplete_history(tmp_path / f"rows-{deleted}-{prune}.sqlite3", deleted, prune)


def _assert_incomplete_history(path: Path, deleted: int, prune: int) -> None:
    import sqlite3
    from contextlib import closing

    from trackmaniarl.distributed.journal.store import JournalSchemaError

    with closing(RolloutJournal(path)) as journal:
        for index in (7, 2, 10):
            journal.append("session", index, bytes([index]))
        journal.prune(prune)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("DELETE FROM chunks WHERE id=?", (deleted,))
        db.execute("DELETE FROM receipts WHERE row_id=?", (deleted,))
    with pytest.raises(JournalSchemaError, match="receipt history"):
        RolloutJournal(path)


def test_frontier_binds_out_of_order_sessions_and_quarantine(tmp_path: Path) -> None:
    from contextlib import closing
    from hashlib import sha256

    from trackmaniarl.distributed.journal.store import position_digest

    with closing(RolloutJournal(tmp_path / "rows.sqlite3")) as journal:
        for index in (8, 12, 4):
            journal.append("session", index, bytes([index]))
        with journal._connection as db:
            db.execute("DELETE FROM chunks WHERE id=2")
            db.execute(
                "INSERT INTO metadata VALUES ('quarantined:2',?)",
                (sha256(bytes([12])).hexdigest(),),
            )
        counters = {
            "journal_applied_frontier": 1,
            "actor_sequences": {"session": 8},
            "update_credit": 0.5,
            "updates": 0,
            "transitions": 1,
        }
        state = {"journal_id": journal.identity, "distributed": counters}
        with pytest.raises(ValueError, match="position digest"):
            journal.validate_snapshot(state)
        state["journal_position_sha256"] = position_digest(state)
        counters["journal_applied_frontier"] = 3
        with pytest.raises(ValueError, match="position digest"):
            journal.validate_snapshot(state)
        state["journal_position_sha256"] = position_digest(state)
        journal.validate_snapshot(state)
        counters["update_credit"] = 0.0
        with pytest.raises(ValueError, match="position digest"):
            journal.validate_snapshot(state)
        for credit in (float("nan"), float("inf"), -0.5, True):
            counters["update_credit"] = credit
            with pytest.raises(ValueError, match="update_credit"):
                journal.validate_snapshot(state)
        counters["update_credit"] = 0.5
        for invalid in (True, 1.0, "1", -1):
            counters["journal_applied_frontier"] = invalid
            with pytest.raises(ValueError, match="nonnegative integer"):
                journal.validate_snapshot(state)
