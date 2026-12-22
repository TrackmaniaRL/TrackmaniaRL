"""Structured local event logs and logger composition."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4


def _repair_jsonl_tail(path: Path) -> None:
    """Preserve complete records and quarantine only an interrupted final write."""
    if not path.exists():
        return
    with path.open("r+b") as stream:
        end = stream.seek(0, os.SEEK_END)
        if not end:
            return
        offset = end
        while offset:
            start = max(0, offset - 8192)
            stream.seek(start)
            newline = stream.read(offset - start).rfind(b"\n")
            if newline >= 0:
                offset = start + newline + 1
                break
            offset = start
        if offset == end:
            return
        stream.seek(offset)
        tail = stream.read()
        try:
            complete = isinstance(json.loads(tail.decode("utf-8")), dict)
        except (ValueError, RecursionError):
            complete = False
        if complete:
            stream.write(b"\n")
        else:
            backup = path.with_suffix(f".{uuid4().hex}.partial")
            with backup.open("xb") as output:
                output.write(tail)
                output.flush()
                os.fsync(output.fileno())
            stream.truncate(offset)
        stream.flush()
        os.fsync(stream.fileno())


class JsonlRunLogger:
    """Always-on local run logger; remote adapters remain optional components."""

    def __init__(self, run_dir: str | Path = "artifacts", run_id: str | None = None) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._path = self.run_dir / "events.jsonl"
        self._run_id = run_id
        self._segment_id = uuid4().hex
        self._started_at = datetime.now(UTC)
        self._write_lock = threading.Lock()
        self._file: TextIO | None = None

    def log(self, event: str, payload: Mapping[str, Any], *, step: int | None = None) -> None:
        item = {
            "schema_version": "1.0",
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "elapsed_s": (datetime.now(UTC) - self._started_at).total_seconds(),
            "run_id": self._run_id,
            "segment_id": self._segment_id,
            "event": event,
            "payload": dict(payload),
            "step": step,
        }
        line = json.dumps(item, default=str, sort_keys=True) + "\n"
        with self._write_lock:
            if self._file is None:
                _repair_jsonl_tail(self._path)
                self._file = self._path.open("a", encoding="utf-8")
            self._file.write(line)
            self._file.flush()

    def close(self) -> None:
        with self._write_lock:
            if self._file is not None:
                self._file.close()
                self._file = None


class CompositeRunLogger:
    """Fan out neutral events while retaining local JSONL as the source of truth."""

    def __init__(self, *loggers: Any) -> None:
        self._loggers = tuple(loggers)

    def local_history(self) -> JsonlRunLogger | None:
        """Return the local event sink for idempotent WAL backfill."""
        return next((item for item in self._loggers if isinstance(item, JsonlRunLogger)), None)

    def log(self, event: str, payload: Mapping[str, Any], *, step: int | None = None) -> None:
        for logger in self._loggers:
            logger.log(event, payload, step=step)

    def close(self) -> None:
        errors: list[BaseException] = []
        for logger in reversed(self._loggers):
            try:
                logger.close()
            except BaseException as exc:
                errors.append(exc)
        if errors:
            raise errors[0]
