"""Create an isolated recovery branch for explicitly identified bad WAL rows."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.distributed.coordinator.history import load_with_identity
from trackmaniarl.distributed.journal.store import RolloutJournal, position_digest


def recovery_copy(  # noqa: PLR0913 - the rejected row digests must be explicit
    source: Path, checkpoint: Path, destination: Path, *, quarantine: Mapping[int, str]
) -> Path:
    """Copy a stopped run's SQLite journal and full Torch checkpoint to a new run directory.

    Only rows after the checkpoint can be quarantined. No source receipt,
    checkpoint, or event history is rewritten. Resume using the returned path.
    """
    if destination.exists():
        raise FileExistsError(destination)
    if not quarantine or any(type(key) is not int or key <= 0 for key in quarantine):
        raise ValueError("specify each rejected WAL row ID and payload SHA-256")
    codec = TorchCheckpointCodec()
    state, digest = load_with_identity(codec, checkpoint)
    if (
        state.get("schema_version") != "2.0"
        or state.get("journal_contract_version") != 2
        or not state.get("training_run_id")
        or type(state.get("training_seed")) is not int
        or state["evaluated_policy_version"] is not None
        or state.get("pending_evaluation_promotions")
    ):
        raise ValueError("recovery requires a full distributed training checkpoint")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "copy"
        journal_path = stage / "distributed" / "rollouts.sqlite3"
        journal_path.parent.mkdir(parents=True)
        uri = source.resolve(strict=True).as_uri() + "?mode=ro"
        with (
            closing(sqlite3.connect(uri, uri=True)) as reader,
            closing(sqlite3.connect(journal_path)) as writer,
        ):
            reader.backup(writer)
        manifest = _quarantine_rows(journal_path, state, quarantine)
        manifest["parent_checkpoint_sha256"] = digest
        manifest["parent_training_run_id"] = state["training_run_id"]
        manifest["training_run_id"] = uuid4().hex
        # The two branches cannot consume one another's future snapshots.
        branch = {
            **state,
            "training_completed": False,
            "journal_id": manifest["journal_id"],
            "training_run_id": manifest["training_run_id"],
        }
        branch["journal_position_sha256"] = position_digest(branch)
        name = f"distributed-update-{state['distributed']['updates']:08d}.pt"
        path = stage / "checkpoints" / name
        codec.save(branch, path, overwrite=False)
        with (stage / "recovery.json").open("x", encoding="utf-8") as output:
            json.dump(manifest, output, sort_keys=True, indent=2)
            output.flush()
            os.fsync(output.fileno())
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)
    return destination / "checkpoints" / name


def _quarantine_rows(
    path: Path, state: Mapping[str, Any], rejected: Mapping[int, str]
) -> dict[str, Any]:
    frontier = state["distributed"]["journal_applied_frontier"]
    with closing(RolloutJournal(path)) as journal:
        journal.validate_snapshot(state)
        if min(rejected) <= frontier:
            raise ValueError("cannot quarantine an already applied row")
        delivery = journal.evaluation_delivery()
        if journal.pending_evaluation_promotions() or (
            delivery and (delivery[1] or delivery[2] > frontier)
        ):
            raise ValueError("cannot detach pending evaluation state during recovery")
    identity = uuid4().hex
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        records = [_quarantine_row(db, row_id, rejected[row_id]) for row_id in sorted(rejected)]
        db.execute("UPDATE metadata SET value = ? WHERE key = 'journal_id'", (identity,))
    return {
        "journal_id": identity,
        "parent_journal_id": state["journal_id"],
        "journal_applied_frontier": frontier,
        "quarantined_rows": records,
    }


def _quarantine_row(db: sqlite3.Connection, row_id: int, expected: str) -> dict[str, Any]:
    if db.execute(
        "SELECT 1 FROM metadata WHERE key = ? OR (key LIKE 'evaluation_result:%' AND value = ?)",
        (f"evaluation_row:{row_id}", str(row_id)),
    ).fetchone():
        raise ValueError(f"cannot quarantine evaluation row {row_id}")
    row = db.execute(
        """SELECT c.session_id, c.sequence, c.payload, r.payload_sha256
           FROM chunks c JOIN receipts r
             ON r.row_id=c.id AND r.session_id=c.session_id AND r.sequence=c.sequence
           WHERE c.id=?""",
        (row_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"unknown pending row {row_id}")
    session, sequence, payload, receipt = row
    if sha256(payload).hexdigest() != expected or receipt.hex() != expected:
        raise ValueError(f"row {row_id} SHA-256 differs from payload or receipt")
    db.execute("INSERT INTO metadata VALUES (?, ?)", (f"quarantined:{row_id}", expected))
    db.execute("DELETE FROM chunks WHERE id=?", (row_id,))
    return {"row_id": row_id, "session_id": session, "sequence": sequence, "sha256": expected}
