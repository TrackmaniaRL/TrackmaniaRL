from __future__ import annotations

import multiprocessing
import threading
from collections.abc import Mapping
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from typing import Any, cast

import grpc
import pytest

from tests.integration.runtime.distributed_runtime_support import (
    _persist_spool_then_exit,
    _RpcFailure,
)
from trackmaniarl.distributed.actor.runtime import (
    ActorBackgroundError,
    ActorRuntime,
)
from trackmaniarl.distributed.codec import WireCodec


class _AcknowledgingClient:
    def __init__(self, path: Path, stop: threading.Event) -> None:
        self.path = path
        self.stop = stop
        self.calls = 0

    def call(self, method: str, value: Mapping[str, Any]) -> Mapping[str, Any]:
        assert method == "Submit"
        assert value["identity"] == "durable-rollout"
        assert self.path.exists()
        self.calls += 1
        self.stop.set()
        return {
            "accepted": True,
            "force_refresh": False,
            "evaluate": False,
            "stop": False,
        }


def _sender_actor(path: Path, codec: WireCodec, client: Any) -> ActorRuntime:
    actor = object.__new__(ActorRuntime)
    actor.actor_id = "actor"
    actor.stop = client.stop
    actor.force_refresh = threading.Event()
    actor.stop_reason = "running"
    actor.queue = Queue()
    actor.queue.put(path)
    actor.codec = codec
    actor.client = client
    actor._spool_lock = threading.Lock()
    actor._spool_bytes_total = path.stat().st_size
    actor._background_failure_lock = threading.Lock()
    actor._background_failure = None
    return actor


def _persisted_spool(tmp_path: Path) -> tuple[Path, bytes, WireCodec]:
    codec = WireCodec(1024 * 1024)
    path = tmp_path / "00000000000000000000.rollout"
    payload = codec.encode({"sequence": 0, "identity": "durable-rollout"})
    context = multiprocessing.get_context("spawn")
    process = context.Process(target=_persist_spool_then_exit, args=(str(path), payload))
    process.start()
    process.join(timeout=15.0)
    assert not process.is_alive()
    assert process.exitcode == 24
    assert path.read_bytes() == payload
    return path, payload, codec


def test_fsynced_actor_spool_survives_exit_and_is_removed_only_after_ack(
    tmp_path: Path,
) -> None:
    path, _, codec = _persisted_spool(tmp_path)
    stop = threading.Event()
    actor = _sender_actor(path, codec, _AcknowledgingClient(path, stop))

    actor._sender_loop()

    assert actor.client.calls == 1
    assert not path.exists()
    assert actor._spool_bytes_total == 0
    actor.base_dir = tmp_path
    actor.spec = SimpleNamespace(artifacts_dir="artifacts", run_id="run")
    legacy = actor._spool_directory(actor.actor_id)
    legacy.mkdir(parents=True)
    pending = legacy / "00000000000000000007.rollout"
    pending.write_bytes(b"pending")
    with pytest.raises(RuntimeError, match="spool"):
        actor._initialize_spool()
    assert pending.read_bytes() == b"pending"


class _ImmediateStop:
    def __init__(self) -> None:
        self.stopped = False

    def is_set(self) -> bool:
        return self.stopped

    def set(self) -> None:
        self.stopped = True

    def wait(self, timeout: float) -> bool:
        del timeout
        return self.stopped


class _FailingSubmitClient:
    def __init__(self) -> None:
        self.calls = 0
        self.stop = _ImmediateStop()

    def call(self, method: str, value: Mapping[str, Any]) -> Mapping[str, Any]:
        assert method == "Submit"
        assert value["sequence"] == 0
        self.calls += 1
        code = grpc.StatusCode.UNAVAILABLE
        if self.calls > 1:
            code = grpc.StatusCode.UNAUTHENTICATED
        raise _RpcFailure(code)


def test_actor_sender_retries_transient_rpc_but_preserves_spool_on_permanent_rpc(
    tmp_path: Path,
) -> None:
    codec = WireCodec(1024 * 1024)
    path = tmp_path / "00000000000000000000.rollout"
    path.write_bytes(codec.encode({"sequence": 0}))
    client = _FailingSubmitClient()
    actor = _sender_actor(path, codec, cast(Any, client))

    actor._sender_loop()

    assert client.calls == 2
    assert path.exists()
    assert actor._spool_bytes_total == path.stat().st_size
    with pytest.raises(ActorBackgroundError, match="rollout sender failed"):
        actor._raise_background_failure()
