"""Validate cleanup receipts and recover a stopped actor after a failed round."""

from __future__ import annotations

import json
import os
import stat
import time
from copy import deepcopy
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

from trackmaniarl.trackmania.native_headless._runtime import ownership
from trackmaniarl.trackmania.native_headless._runtime.posix_api import linux_os
from trackmaniarl.trackmania.native_headless.concurrent.transport import MAX_IPC_BYTES


@dataclass
class ActorHandle:
    process: BaseProcess
    connection: Connection
    identity: dict[str, Any] | None
    metadata: dict[str, Any]
    cleanup: dict[str, Any] | None = None
    closed: bool = False
    exitcode: int | None = None


def _regular_json(path: Path) -> dict[str, Any]:
    if path.parent.resolve() != path.parent:
        raise ValueError("canonical owned actor receipt parent required")
    directory = os.open(path.parent, os.O_RDONLY | linux_os.O_DIRECTORY | linux_os.O_NOFOLLOW)
    try:
        fd = os.open(
            path.name, os.O_RDONLY | linux_os.O_NOFOLLOW | linux_os.O_NONBLOCK, dir_fd=directory
        )
        with os.fdopen(fd, "rb") as stream:
            metadata = os.fstat(stream.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > MAX_IPC_BYTES:
                raise ValueError("bounded regular actor receipt required")
            raw = stream.read(MAX_IPC_BYTES + 1)
            if len(raw) > MAX_IPC_BYTES:
                raise ValueError("actor receipt grew beyond bound")
    finally:
        os.close(directory)
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("actor receipt object required")
    return value


def identity_gone(row: Any) -> bool:
    return not ownership.same_identity(row, ownership.process_identity(row["pid"]))


def recover_actor(actor: ActorHandle, deadline: float) -> dict[str, Any]:
    metadata = actor.metadata
    trace = metadata.get("trace_dir")
    previous = actor.cleanup
    if (
        metadata.get("prepared")
        and previous is not None
        and any(previous.get(key) != metadata.get(key) for key in ("trace_dir", "work_dir"))
    ):
        previous = None
    if not metadata.get("prepared") and previous is not None:
        return deepcopy(previous)
    if trace is None or not Path(trace).exists():
        return {
            "verified": previous.get("verified", True) if previous else True,
            "owned_processes_gone": True,
            "native_execution_started": False,
            "close_errors": [],
            "retained_local_directory": None,
            **metadata,
        }
    errors: list[str] = []
    receipt: dict[str, Any] | None = None
    path = Path(trace) / "native-supervisor.json"
    while True:
        try:
            receipt = _regular_json(path)
            break
        except (FileNotFoundError, json.JSONDecodeError):
            if time.monotonic() >= deadline:
                break
            time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
        except Exception as error:
            errors.append(repr(error))
            break
    gone = False
    if receipt is not None:
        try:
            owner = receipt["supervisorIdentity"]
            expected = metadata.get("supervisor_identity")
            if (
                receipt.get("schema") != "tmrl.native-headless.supervisor/v1"
                or actor.identity is None
                or owner["ppid"] != actor.identity["pid"]
                or owner["uid"] != actor.identity["uid"]
                or owner["birth"] < actor.identity["birth"]
                or (expected is not None and not ownership.same_identity(owner, expected))
                or receipt.get("remainingOwned") != []
                or receipt.get("cleanupErrors") != []
                or receipt.get("supervisorError")
                or receipt.get("publicationError")
            ):
                raise ValueError("native actor recovery receipt identity/cleanup mismatch")
            rows = [owner, receipt["driverIdentity"], *receipt["capturedOwned"]]
            while not all(identity_gone(row) for row in rows if row is not None):
                if time.monotonic() >= deadline:
                    raise TimeoutError("recorded native actor identity still exists")
                time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
            gone = True
        except Exception as error:
            errors.append(repr(error))
    else:
        errors.append("native supervisor recovery receipt unavailable")
    retained = None
    try:
        launch = _regular_json(Path(trace) / "launch-v7.json")
        candidate = Path(launch["environment"]["TMRE_TREE_DIR"])
        if (
            candidate.parent != Path("/tmp")
            or not candidate.name.startswith("tmre-immediate-v7-")
            or candidate.resolve() != candidate
        ):
            raise ValueError("invalid recovered private native directory")
        retained = str(candidate)
    except Exception as error:
        errors.append(repr(error))
    return {
        **(previous or {}),
        "verified": bool(previous and previous.get("verified") and not errors),
        "owned_processes_gone": gone,
        "close_errors": [*(previous or {}).get("close_errors", []), *errors],
        "retained_local_directory": retained,
        "supervisor": receipt,
        "native_execution_started": True,
        **metadata,
    }
