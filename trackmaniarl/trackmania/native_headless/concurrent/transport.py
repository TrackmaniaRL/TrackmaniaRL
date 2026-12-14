"""Bounded JSON frames with deadlines for native actor commands."""

from __future__ import annotations

import json
import os
import select
import struct
import time
from collections.abc import Mapping
from multiprocessing.connection import Connection
from typing import Any

SCHEMA = "tmrl.native-actor-pool/v1"
MAX_IPC_BYTES = 4 * 1024 * 1024


def _wire_ready(descriptor: int, deadline: float | None, *, writing: bool) -> None:
    remaining = None if deadline is None else deadline - time.monotonic()
    if remaining is not None and remaining <= 0:
        raise TimeoutError("native actor framed IPC deadline")
    reads, writes, _ = select.select(
        [] if writing else [descriptor], [descriptor] if writing else [], [], remaining
    )
    if not (writes if writing else reads):
        raise TimeoutError("native actor framed IPC deadline")


def send(
    connection: Connection, value: Mapping[str, Any], *, deadline: float | None = None
) -> None:
    raw = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    if len(raw) > MAX_IPC_BYTES:
        raise ValueError("bounded native actor IPC message required")
    descriptor = connection.fileno()
    os.set_blocking(descriptor, False)
    pending = memoryview(struct.pack("!I", len(raw)) + raw)
    while pending:
        _wire_ready(descriptor, deadline, writing=True)
        try:
            written = os.write(descriptor, pending)
        except BlockingIOError:
            continue
        if written <= 0:
            raise EOFError("native actor IPC write made no progress")
        pending = pending[written:]


def receive(connection: Connection, *, deadline: float | None = None) -> dict[str, Any]:
    descriptor = connection.fileno()
    os.set_blocking(descriptor, False)

    def exact(size: int) -> bytes:
        raw = bytearray()
        while len(raw) < size:
            _wire_ready(descriptor, deadline, writing=False)
            try:
                chunk = os.read(descriptor, min(size - len(raw), 65536))
            except BlockingIOError:
                continue
            if not chunk:
                raise EOFError("native actor IPC EOF")
            raw.extend(chunk)
        return bytes(raw)

    size = struct.unpack("!I", exact(4))[0]
    if size > MAX_IPC_BYTES:
        raise ValueError("native actor IPC frame exceeds byte limit")
    value = json.loads(exact(size))
    if not isinstance(value, dict):
        raise ValueError("native actor IPC object required")
    return value
