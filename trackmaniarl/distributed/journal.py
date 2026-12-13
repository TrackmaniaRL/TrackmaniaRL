"""Durable idempotency journal for accepted rollout chunks."""

from __future__ import annotations

import json
import sqlite3
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import RLock
from time import monotonic, sleep
from typing import Any
from uuid import uuid4

from trackmaniarl.distributed.journal_errors import (
    JournalPayloadConflictError as JournalPayloadConflictError,
)
from trackmaniarl.distributed.journal_errors import JournalSchemaError as JournalSchemaError
from trackmaniarl.distributed.journal_evaluation import EvaluationJournalMixin

_RECOVERY_BATCH_ROWS = 256
_JOURNAL_SCHEMA_VERSION = "2"
_SCHEMA_TABLES = {
    "chunks",
    "actor_profiles",
    "receipts",
    "metadata",
    "evaluation_due",
    "evaluation_snapshots",
    "evaluation_assignments",
}
_EVALUATION_SCHEMA = (
    "CREATE TABLE evaluation_due (actor_id TEXT PRIMARY KEY)",
    "CREATE TABLE evaluation_snapshots (digest BLOB PRIMARY KEY, payload BLOB NOT NULL)",
    """CREATE TABLE evaluation_assignments (
        actor_id TEXT PRIMARY KEY, details TEXT NOT NULL, snapshot_digest BLOB NOT NULL,
        FOREIGN KEY(snapshot_digest) REFERENCES evaluation_snapshots(digest)
    )""",
)
_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        sequence INTEGER NOT NULL,
        payload BLOB NOT NULL,
        UNIQUE(session_id, sequence)
    )
    """,
    """
    CREATE TABLE actor_profiles (
        actor_id TEXT PRIMARY KEY,
        profile_index INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE receipts (
        session_id TEXT NOT NULL,
        sequence INTEGER NOT NULL,
        row_id INTEGER NOT NULL,
        payload_sha256 BLOB NOT NULL,
        PRIMARY KEY(session_id, sequence)
    )
    """,
    """
    CREATE TABLE metadata (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
)
_INSERT_RECEIPT_QUERY = """
    INSERT INTO receipts(session_id, sequence, row_id, payload_sha256)
    VALUES (?, ?, ?, ?)
"""


@dataclass(frozen=True, slots=True)
class JournalStatistics:
    pending_rows: int
    pending_payload_bytes: int
    receipt_rows: int
    database_bytes: int
    wal_bytes: int


@dataclass(frozen=True, slots=True)
class _JournalChunk:
    session_id: str
    sequence: int
    payload: bytes
    digest: bytes


@dataclass(frozen=True, slots=True)
class _Receipt:
    row_id: int
    digest: bytes


@dataclass(frozen=True, slots=True)
class _JournalCounts:
    pending_rows: int
    pending_payload_bytes: int
    receipt_rows: int


def position_digest(state: Mapping[str, Any]) -> str:
    """Bind the saved learner clocks and session high-water marks to one WAL position."""
    counters = state["distributed"]
    position = [
        state["journal_id"],
        counters["journal_applied_frontier"],
        counters["actor_sequences"],
        counters["update_credit"],
        counters["updates"],
        counters["transitions"],
    ]
    return sha256(json.dumps(position, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class RolloutJournal(EvaluationJournalMixin):
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._lock = RLock()
        try:
            self._initialize_database()
        except BaseException:
            self._connection.close()
            raise
        self.identity = self._read_identity()

    def _initialize_database(self) -> None:
        self._configure_connection()
        # Serialize first-time schema creation across independent connections.
        with self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            if self._database_tables():
                self._validate_schema()
            else:
                self._create_schema()
                self._initialize_metadata()

    def _configure_connection(self) -> None:
        # Switching a new database to WAL can report SQLITE_BUSY immediately
        # when another connection is doing the same, even with busy_timeout.
        deadline = monotonic() + 5.0
        while True:
            try:
                self._connection.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError as error:
                code = getattr(error, "sqlite_errorcode", None)
                # On Windows the previous process can still have the WAL index
                # mapped briefly after exit. Only retry initialization, never writes.
                busy = code is not None and code & 0xFF == sqlite3.SQLITE_BUSY
                mapped = sys.platform == "win32" and code == sqlite3.SQLITE_IOERR_TRUNCATE
                if not (busy or mapped) or monotonic() >= deadline:
                    raise
                sleep(min(0.05, max(0.0, deadline - monotonic())))
        self._connection.execute("PRAGMA synchronous=FULL")
        self._connection.execute("PRAGMA foreign_keys=ON")

    def _create_schema(self) -> None:
        for statement in _SCHEMA_STATEMENTS:
            self._connection.execute(statement)
        for statement in _EVALUATION_SCHEMA:
            self._connection.execute(statement)
        self._connection.execute("CREATE INDEX receipts_row_id ON receipts(row_id)")

    def _initialize_metadata(self) -> None:
        self._connection.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            (
                ("schema_version", _JOURNAL_SCHEMA_VERSION),
                ("journal_id", uuid4().hex),
                ("pruned_through", "0"),
            ),
        )

    def _database_tables(self) -> frozenset[str]:
        rows = self._connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return frozenset(str(row[0]) for row in rows)

    def _validate_schema(self) -> None:
        tables = self._database_tables()
        if (
            "metadata" in tables
            and self._metadata_value("schema_version") != _JOURNAL_SCHEMA_VERSION
        ):
            raise JournalSchemaError("unsupported rollout journal schema, expected version 2")
        if tables != _SCHEMA_TABLES:
            raise JournalSchemaError(
                f"rollout journal tables differ: expected={sorted(_SCHEMA_TABLES)}, "
                f"actual={sorted(tables)}"
            )
        self._validate_receipts()

    def _validate_receipts(self) -> None:
        row = self._connection.execute(
            """
            SELECT 1 FROM chunks
            LEFT JOIN receipts
              ON receipts.session_id = chunks.session_id
             AND receipts.sequence = chunks.sequence
            WHERE receipts.session_id IS NULL OR receipts.row_id != chunks.id
            LIMIT 1
            """
        ).fetchone()
        if row is not None:
            raise JournalSchemaError("rollout journal contains chunks without current receipts")
        # A partial backup can retain an ACK while losing its still-pending
        # payload. Only an explicit recovery copy may omit such a row.
        missing = self._connection.execute(
            """
            SELECT r.row_id FROM receipts r
            LEFT JOIN chunks c
              ON c.id = r.row_id AND c.session_id = r.session_id AND c.sequence = r.sequence
            WHERE r.row_id > ? AND c.id IS NULL AND NOT EXISTS (
                SELECT 1 FROM metadata
                WHERE key = 'quarantined:' || r.row_id AND value = lower(hex(r.payload_sha256))
            )
            LIMIT 1
            """,
            (self.pruned_through,),
        ).fetchone()
        if missing is not None:
            raise JournalSchemaError(f"rollout journal missing acknowledged row {missing[0]}")

        self._validate_receipt_history()

    def _validate_receipt_history(self) -> None:
        # IDs are allocated only after the duplicate check, inside the receipt
        # transaction. Neither pruning nor quarantine removes a receipt.
        sequence = self._connection.execute(
            "SELECT seq FROM sqlite_sequence WHERE name='chunks'"
        ).fetchone()
        high = sequence[0] if sequence else 0
        count, distinct, first, last, invalid = self._connection.execute(
            """SELECT COUNT(*), COUNT(DISTINCT row_id), MIN(row_id), MAX(row_id),
                      MAX(typeof(row_id) != 'integer') FROM receipts"""
        ).fetchone()
        if (
            type(high) is not int
            or not 0 <= self.pruned_through <= high
            or count != high
            or distinct != count
            or (count and (first != 1 or last != high or invalid))
        ):
            raise JournalSchemaError("rollout receipt history differs from durable chunk IDs")

    def _metadata_value(self, key: str) -> str:
        row = self._connection.execute(
            "SELECT value FROM metadata WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            raise JournalSchemaError(f"rollout journal metadata is missing {key!r}")
        return str(row[0])

    def _read_identity(self) -> str:
        return self._metadata_value("journal_id")

    def has_receipt(self, session_id: str, sequence: int, payload: bytes) -> bool:
        chunk = _JournalChunk(session_id, sequence, payload, sha256(payload).digest())
        with self._lock:
            receipt = self._find_receipt(chunk)
            if receipt is None:
                return False
            self._receipt_row_id(chunk, receipt)
            return True

    def append(  # noqa: PLR0913
        self,
        session_id: str,
        sequence: int,
        payload: bytes,
        *,
        evaluation: tuple[str, str, bool, int] | None = None,
    ) -> tuple[int, bool]:
        chunk = _JournalChunk(session_id, sequence, payload, sha256(payload).digest())
        with self._lock, self._connection:
            # Serialize the receipt check and insert across independent journal
            # connections, not just threads sharing this instance's lock.
            self._connection.execute("BEGIN IMMEDIATE")
            receipt = self._find_receipt(chunk)
            if receipt is not None:
                return self._receipt_row_id(chunk, receipt), False
            row_id = self._insert_chunk(chunk)
            if evaluation is not None:
                actor_id, assignment_id, eligible, assignment_row = evaluation
                accepted = (
                    eligible
                    and row_id > assignment_row
                    and self._claim_canonical_evaluation(actor_id, assignment_id, row_id)
                )
                self._connection.execute(
                    "INSERT INTO metadata(key, value) VALUES (?, ?)",
                    (f"evaluation_row:{row_id}", "1" if accepted else "0"),
                )
        return row_id, True

    def _find_receipt(self, chunk: _JournalChunk) -> _Receipt | None:
        row = self._connection.execute(
            """
            SELECT row_id, payload_sha256 FROM receipts
            WHERE session_id = ? AND sequence = ?
            """,
            (chunk.session_id, chunk.sequence),
        ).fetchone()
        return None if row is None else _Receipt(int(row[0]), bytes(row[1]))

    def _receipt_row_id(self, chunk: _JournalChunk, receipt: _Receipt) -> int:
        if self._connection.execute(
            "SELECT 1 FROM metadata WHERE key = ?", (f"quarantined:{receipt.row_id}",)
        ).fetchone():
            raise JournalPayloadConflictError(
                f"rollout row {receipt.row_id} was explicitly quarantined in this recovery copy"
            )
        if receipt.digest != chunk.digest:
            raise JournalPayloadConflictError(
                f"rollout {chunk.session_id!r} sequence {chunk.sequence} "
                "reused with different payload"
            )
        return receipt.row_id

    def _insert_chunk(self, chunk: _JournalChunk) -> int:
        cursor = self._connection.execute(
            "INSERT INTO chunks(session_id, sequence, payload) VALUES (?, ?, ?)",
            (chunk.session_id, chunk.sequence, chunk.payload),
        )
        if cursor.lastrowid is None:
            raise RuntimeError("rollout journal failed to assign a row ID")
        row_id = int(cursor.lastrowid)
        self._connection.execute(
            _INSERT_RECEIPT_QUERY,
            (chunk.session_id, chunk.sequence, row_id, chunk.digest),
        )
        return row_id

    def rows_after(self, watermark: int) -> Iterator[tuple[int, bytes]]:
        last = watermark
        while True:
            with self._lock:
                rows = self._connection.execute(
                    """
                    SELECT c.id, c.payload, r.payload_sha256 FROM chunks c
                    LEFT JOIN receipts r
                      ON r.session_id = c.session_id AND r.sequence = c.sequence AND r.row_id = c.id
                    WHERE c.id > ? ORDER BY c.id LIMIT ?
                    """,
                    (last, _RECOVERY_BATCH_ROWS),
                ).fetchall()
            if not rows:
                return
            for row in rows:
                last = int(row[0])
                payload = bytes(row[1])
                if sha256(payload).digest() != row[2]:
                    raise JournalSchemaError(
                        f"rollout journal row {last} SHA-256 differs from receipt"
                    )
                yield last, payload

    def has_rows(self) -> bool:
        with self._lock:
            return self._connection.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is not None

    def has_history(self) -> bool:
        with self._lock:
            return (
                self._connection.execute("SELECT 1 FROM receipts LIMIT 1").fetchone() is not None
                or self.pruned_through > 0
            )

    def has_rows_after(self, watermark: int) -> bool:
        with self._lock:
            return (
                self._connection.execute(
                    "SELECT 1 FROM chunks WHERE id > ? LIMIT 1", (watermark,)
                ).fetchone()
                is not None
            )

    def statistics(self, applied_frontier: int) -> JournalStatistics:
        if applied_frontier < 0:
            raise ValueError("journal applied frontier cannot be negative")
        with self._lock:
            counts = self._statistics_rows(applied_frontier)
        return JournalStatistics(
            pending_rows=counts.pending_rows,
            pending_payload_bytes=counts.pending_payload_bytes,
            receipt_rows=counts.receipt_rows,
            database_bytes=self._file_size(self.path),
            wal_bytes=self._file_size(self.path.with_name(f"{self.path.name}-wal")),
        )

    def _statistics_rows(self, applied_frontier: int) -> _JournalCounts:
        pending = self._connection.execute(
            "SELECT COUNT(*), COALESCE(SUM(LENGTH(payload)), 0) FROM chunks WHERE id > ?",
            (applied_frontier,),
        ).fetchone()
        receipt = self._connection.execute("SELECT COUNT(*) FROM receipts").fetchone()
        if pending is None or receipt is None:
            raise RuntimeError("rollout journal statistics query returned no row")
        return _JournalCounts(int(pending[0]), int(pending[1]), int(receipt[0]))

    @staticmethod
    def _file_size(path: Path) -> int:
        try:
            return path.stat().st_size
        except FileNotFoundError:
            return 0

    @property
    def pruned_through(self) -> int:
        with self._lock:
            return int(self._metadata_value("pruned_through"))

    def validate_checkpoint(self, journal_id: object, applied_frontier: int) -> None:
        """Reject checkpoints that cannot resume without losing or duplicating rows."""

        if type(applied_frontier) is not int or applied_frontier < 0:
            raise ValueError("journal applied frontier must be a nonnegative integer")
        with self._lock:
            self._validate_journal_identity(journal_id)
            self._validate_frontier(applied_frontier)

    def validate_snapshot(self, state: Mapping[str, Any]) -> None:
        counters = state["distributed"]
        frontier = counters["journal_applied_frontier"]
        sequences = counters["actor_sequences"]
        credit = counters["update_credit"]
        if type(credit) not in (int, float) or not 0 <= credit < 2**63:
            raise ValueError("checkpoint update_credit must be finite and nonnegative")
        for key in ("updates", "transitions"):
            if type(counters[key]) is not int or not 0 <= counters[key] < 2**63:
                raise ValueError(f"checkpoint {key} must be a nonnegative integer")
        with self._lock:
            self.validate_checkpoint(state["journal_id"], frontier)
            expected = dict(
                self._connection.execute(
                    """SELECT session_id, MAX(sequence) FROM receipts r
                   WHERE row_id <= ? AND NOT EXISTS (
                     SELECT 1 FROM metadata WHERE key = 'quarantined:' || r.row_id
                         AND value = lower(hex(r.payload_sha256))
                   ) GROUP BY session_id""",
                    (frontier,),
                )
            )
        if (
            not isinstance(sequences, Mapping)
            or any(type(value) is not int or value < 0 for value in sequences.values())
            or sequences != expected
        ):
            raise ValueError("checkpoint actor sequences differ from receipts at journal frontier")
        key = "journal_position_sha256"
        if key in state and state[key] != position_digest(state):
            raise ValueError("checkpoint journal position digest mismatch")

    def _validate_journal_identity(self, journal_id: object) -> None:
        if journal_id != self.identity:
            raise ValueError("checkpoint belongs to a different rollout journal")

    def _validate_frontier(self, applied_frontier: int) -> None:
        if applied_frontier < self.pruned_through:
            raise ValueError(
                "checkpoint journal frontier predates data already pruned from the WAL"
            )
        maximum = self._connection.execute("SELECT MAX(row_id) FROM receipts").fetchone()
        maximum_row_id = 0 if maximum is None or maximum[0] is None else int(maximum[0])
        if applied_frontier > maximum_row_id:
            raise ValueError("checkpoint journal frontier is ahead of durable WAL history")

    def prune(self, watermark: int) -> None:
        if watermark < 0:
            raise ValueError("journal prune frontier cannot be negative")
        with self._lock, self._connection:
            # The frontier check and deletion must be serialized across journal
            # connections; otherwise a stale smaller prune can move it backward.
            self._connection.execute("BEGIN IMMEDIATE")
            if watermark < self.pruned_through:
                return
            maximum = self._connection.execute("SELECT MAX(row_id) FROM receipts").fetchone()
            maximum_row_id = 0 if maximum is None or maximum[0] is None else int(maximum[0])
            if watermark > maximum_row_id:
                raise ValueError("journal prune frontier is ahead of durable WAL history")
            self._connection.execute("DELETE FROM chunks WHERE id <= ?", (watermark,))
            self._connection.execute(
                "UPDATE metadata SET value = ? WHERE key = 'pruned_through'",
                (str(watermark),),
            )

    def actor_profile(self, actor_id: str, profile_count: int) -> int:
        with self._lock:
            row = self._connection.execute(
                "SELECT profile_index FROM actor_profiles WHERE actor_id = ?", (actor_id,)
            ).fetchone()
            if row is not None:
                return int(row[0])
            count = int(
                self._connection.execute("SELECT COUNT(*) FROM actor_profiles").fetchone()[0]
            )
            profile = count % profile_count
            self._connection.execute(
                "INSERT INTO actor_profiles(actor_id, profile_index) VALUES (?, ?)",
                (actor_id, profile),
            )
            self._connection.commit()
            return profile

    def close(self) -> None:
        self._connection.close()
