"""Idempotently fill missing local episode records when replaying acknowledged rows."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from os import stat_result
from pathlib import Path
from typing import TYPE_CHECKING, Any

from trackmaniarl.core.builtins import CompositeRunLogger, JsonlRunLogger
from trackmaniarl.core.contracts import CheckpointCodec

if TYPE_CHECKING:
    from trackmaniarl.distributed.coordinator import Coordinator

_HISTORY_EVENTS = {"train/episode", "eval/episode", "eval/summary"}


class RecoveryHistory:
    """Only keep identities newer than the restored checkpoint in memory."""

    def __init__(self, coordinator: Coordinator) -> None:
        logger = coordinator.run.logger
        local = logger.local_history() if isinstance(logger, CompositeRunLogger) else logger
        self.local = local if isinstance(local, JsonlRunLogger) else None
        self.existing: set[tuple[str, int, int | None]] = set()
        if self.local is None:
            return
        path = self.local.run_dir / "events.jsonl"
        frontier = coordinator.counters.journal_applied_frontier
        if not path.is_file() or not coordinator.journal.has_rows_after(frontier):
            return
        with path.open("rb") as stream:
            last_eval = 0
            for line in stream:
                try:
                    record = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if (
                    isinstance(record, dict)
                    and isinstance(record.get("event"), str)
                    and record["event"] in _HISTORY_EVENTS
                ):
                    last_eval = self._remember(coordinator, record, last_eval)

    def _remember(self, coordinator: Coordinator, record: dict[str, Any], last_eval: int) -> int:
        event = record["event"]
        payload = record.get("payload")
        if not isinstance(payload, dict):
            return last_eval
        if payload.get("journal_id", coordinator.journal.identity) != coordinator.journal.identity:
            return last_eval
        # Older JSONL has no journal identity. Its summary immediately
        # follows that batch's final evaluation episode.
        index = payload.get("index", last_eval if event == "eval/summary" else None)
        if not isinstance(index, int):
            return last_eval
        previous = (
            coordinator.counters.episodes
            if event == "train/episode"
            else coordinator.counters.evaluations
        )
        row = payload.get("journal_row_id")
        position = payload.get("journal_position")
        if type(row) is int and type(position) is int:
            if row > coordinator.counters.journal_applied_frontier:
                self.existing.add((event, position, row))
        elif index > previous:
            self.existing.add((event, index, None))
        return index if event == "eval/episode" else last_eval


def log_history(  # noqa: PLR0913 - event plus its durable identity
    coordinator: Coordinator, event: str, payload: Mapping[str, Any], row_id: int
) -> None:
    index = (
        coordinator.counters.episodes
        if event == "train/episode"
        else coordinator.counters.evaluations
    )
    position = int(payload.get("journal_position", 0))
    logger = coordinator.run.logger
    if coordinator._recovering:
        history = coordinator._recovery_history
        if history is None or history.local is None:
            return
        if (event, position, row_id) in history.existing or (
            event,
            index,
            None,
        ) in history.existing:
            return
        logger = history.local
    logger.log(
        event,
        {
            **payload,
            "index": index,
            "journal_id": coordinator.journal.identity,
            "journal_row_id": row_id,
            "journal_position": position,
            "recovered_from_wal": coordinator._recovering,
            "metric_segment_id": coordinator._metric_segment_id,
            "accepted_transitions_at_ingest": coordinator.counters.transitions,
        },
        step=coordinator.counters.updates,
    )


def _file_identity(stat: stat_result) -> tuple[int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def load_with_identity(codec: CheckpointCodec, path: Path) -> tuple[Mapping[str, Any], str | None]:
    """Hash the restored file before WAL recovery can replace a leader snapshot."""
    if not path.is_file():
        # A custom codec can serve an in-memory checkpoint with no file bytes.
        return codec.load(path), None
    before = _file_identity(path.stat())
    state = codec.load(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if _file_identity(path.stat()) != before:
        raise ValueError("checkpoint file changed during restore")
    return state, digest


_RESUME_COUNTERS = (
    "transitions",
    "updates",
    "update_credit",
    "episodes",
    "finishes",
    "evaluations",
    "evaluation_finishes",
    "best_finish_time_s",
    "journal_applied_frontier",
)


def log_resume(  # noqa: PLR0913 - include source and restored counters
    coordinator: Coordinator, path: Path, mode: str, state: Mapping[str, Any], digest: str | None
) -> None:
    prior = state["distributed"]
    counters = coordinator.counters
    coordinator.run.logger.log(
        "train/resumed",
        {
            "checkpoint_path": str(path),
            "checkpoint_sha256": digest,
            "restore_mode": mode,
            "training_run_id": coordinator.training_run_id,
            "previous_metric_segment_id": state.get("metric_segment_id"),
            "metric_segment_id": coordinator._metric_segment_id,
            "checkpoint_journal_id": state["journal_id"],
            "journal_id": coordinator.journal.identity,
            "from_frontier": prior.get("journal_applied_frontier"),
            "to_frontier": counters.journal_applied_frontier,
            "checkpoint_transitions": prior.get("transitions"),
            "checkpoint_updates": prior.get("updates"),
            "counters_before": {name: prior.get(name) for name in _RESUME_COUNTERS},
            "counters_after": {name: getattr(counters, name) for name in _RESUME_COUNTERS},
            "total_transitions": counters.transitions,
            "episodes": counters.episodes,
            "best_finish_time_s": counters.best_finish_time_s,
            **counters.recent_finish_metrics(),
        },
        step=counters.updates,
    )
