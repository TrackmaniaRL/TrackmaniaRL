from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from trackmaniarl.distributed.journal.store import JournalPayloadConflictError, RolloutJournal


def test_concurrent_append_keeps_one_durable_row_per_session_and_sequence(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    with subtests.test(sessions="distinct", journal="new"):
        _assert_concurrent_initialization(tmp_path / "new-journal.sqlite")
    with subtests.test(sessions="same", journal="existing"):
        _assert_concurrent_deduplication(tmp_path / "journal.sqlite")


def _assert_concurrent_initialization(path: Path) -> None:
    barrier = Barrier(2)

    def open_and_append(index: int) -> str:
        barrier.wait(timeout=5)
        journal = RolloutJournal(path)
        try:
            journal.append(f"session-{index}", 0, b"payload")
            return journal.identity
        finally:
            journal.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        identities = list(pool.map(open_and_append, range(2)))
    assert identities[0] == identities[1]
    journal = RolloutJournal(path)
    try:
        assert len(list(journal.rows_after(0))) == 2
    finally:
        journal.close()


def _assert_concurrent_deduplication(path: Path) -> None:
    journals = [RolloutJournal(path), RolloutJournal(path)]
    barrier = Barrier(2)

    def append(journal: RolloutJournal) -> tuple[int, bool]:
        barrier.wait(timeout=5)
        return journal.append("session", 0, b"payload")

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(append, journals))
        assert {row for row, _ in results} == {1}
        assert sorted(created for _, created in results) == [False, True]
    finally:
        for journal in journals:
            journal.close()

    reopened = RolloutJournal(path)
    try:
        assert list(reopened.rows_after(0)) == [(1, b"payload")]
        assert reopened.append("session", 0, b"payload") == (1, False)
        with pytest.raises(JournalPayloadConflictError):
            reopened.append("session", 0, b"different")
    finally:
        reopened.close()
