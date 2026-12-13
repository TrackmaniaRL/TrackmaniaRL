"""Transient Windows WAL index mappings can outlive a terminated writer."""

import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from trackmaniarl.distributed import journal


def test_unsupported_journal_is_rejected_without_upgrading(tmp_path: Path) -> None:
    path = tmp_path / "rollouts.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        connection.execute("INSERT INTO metadata VALUES ('schema_version', '1')")
    try:
        with pytest.raises(journal.JournalSchemaError, match="schema"):
            journal.RolloutJournal(path)
        assert connection.execute("SELECT value FROM metadata").fetchall() == [("1",)]
    finally:
        connection.close()


def _failure(code: int) -> sqlite3.OperationalError:
    error = sqlite3.OperationalError("startup failure")
    error.sqlite_errorcode = code
    return error


def test_windows_retries_only_the_wal_pragma_on_a_mapped_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(journal, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(journal, "sleep", Mock())
    instance = object.__new__(journal.RolloutJournal)
    instance._connection = Mock()
    instance._connection.execute.side_effect = [
        _failure(sqlite3.SQLITE_IOERR_TRUNCATE),
        None,
        None,
        None,
    ]
    instance._configure_connection()
    assert instance._connection.execute.call_args_list == [
        call("PRAGMA journal_mode=WAL"),
        call("PRAGMA journal_mode=WAL"),
        call("PRAGMA synchronous=FULL"),
        call("PRAGMA foreign_keys=ON"),
    ]


@pytest.mark.parametrize(
    "case",
    [
        ("linux", sqlite3.SQLITE_IOERR_TRUNCATE, 0.0),
        ("win32", sqlite3.SQLITE_IOERR_WRITE, 0.0),
        ("win32", sqlite3.SQLITE_IOERR_TRUNCATE, 5.0),
    ],
)
def test_recovery_propagates_unrelated_errors_and_honors_the_deadline(
    monkeypatch: pytest.MonkeyPatch, case: tuple[str, int, float]
) -> None:
    platform, code, elapsed = case
    monkeypatch.setattr(journal, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(journal, "monotonic", Mock(side_effect=[0.0, elapsed]))
    instance = object.__new__(journal.RolloutJournal)
    instance._connection = Mock()
    instance._connection.execute.side_effect = _failure(code)
    with pytest.raises(sqlite3.OperationalError, match="startup failure"):
        instance._configure_connection()
    instance._connection.execute.assert_called_once_with("PRAGMA journal_mode=WAL")
