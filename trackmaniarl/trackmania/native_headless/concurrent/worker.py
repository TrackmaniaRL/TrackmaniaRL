"""Run a single native environment in its owning child process."""

from __future__ import annotations

import contextlib
import ctypes
import os
from collections.abc import Callable
from dataclasses import replace
from multiprocessing.connection import Connection
from typing import Any

from trackmaniarl.trackmania.native_headless._runtime import ownership
from trackmaniarl.trackmania.native_headless._runtime.posix_api import linux_signal
from trackmaniarl.trackmania.native_headless.concurrent.transport import SCHEMA, receive, send
from trackmaniarl.trackmania.native_headless.config import NativeRuntimeConfig
from trackmaniarl.trackmania.native_headless.training.storage import (
    verify_native_cleanup,
)

EnvironmentFactory = Callable[[NativeRuntimeConfig, int], Any]


def native_environment(config: NativeRuntimeConfig, seed: int) -> Any:
    from trackmaniarl.trackmania.native_headless.environments.immediate import (
        NativeImmediateEnvironmentFactory,
    )

    return NativeImmediateEnvironmentFactory(config).create(seed=seed)


def _parent_death_guard(parent: dict[str, Any]) -> None:
    """Arm before any engine can start, then close the parent-exit race."""
    if os.getppid() != parent["pid"]:
        raise RuntimeError("native actor parent changed before lifetime guard")
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    prctl.restype = ctypes.c_int
    if prctl(1, linux_signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "native actor parent-death guard")
    if os.getppid() != parent["pid"] or not ownership.same_identity(
        parent, ownership.process_identity(parent["pid"])
    ):
        raise RuntimeError("native actor parent identity changed during lifetime guard")


def _metadata(  # noqa: PLR0913
    actor_id: int,
    identity: dict[str, Any],
    environment: Any,
    active: bool,  # noqa: FBT001
) -> dict[str, Any]:
    session = getattr(environment, "_session", None)
    process = getattr(session, "proc", None)
    return {
        "actor_id": actor_id,
        "worker_identity": identity,
        "prepared": environment is not None,
        "episode_active": active,
        "trace_dir": None if environment is None else str(environment.config.trace_dir),
        "work_dir": None if environment is None else str(environment.config.work_dir),
        "journal_path": (
            None
            if getattr(environment, "journal_path", None) is None
            else str(environment.journal_path)
        ),
        "driver_identity": getattr(process, "driver_identity", None),
        "supervisor_identity": getattr(process, "supervisor_identity", None),
        "session_deadline": getattr(session, "deadline", None),
    }


def _close_environment(environment: Any, metadata: dict[str, Any]) -> dict[str, Any]:
    if environment is None:
        result: dict[str, Any] = {
            "verified": True,
            "owned_processes_gone": True,
            "close_errors": [],
            "native_failures": [],
            "retained_local_directory": None,
            "supervisor": None,
            "native_execution_started": False,
        }
    elif (
        getattr(environment, "_session", None) is None and not environment.config.trace_dir.exists()
    ):
        environment.close()
        result = {
            "verified": True,
            "owned_processes_gone": True,
            "close_errors": [],
            "native_failures": [],
            "retained_local_directory": None,
            "supervisor": None,
            "native_execution_started": False,
        }
    else:
        result = verify_native_cleanup(environment)
        result["native_execution_started"] = True
    return {
        **result,
        **{
            key: metadata.get(key)
            for key in (
                "actor_id",
                "worker_identity",
                "trace_dir",
                "work_dir",
                "journal_path",
            )
        },
    }


def run_worker(  # noqa: PLR0913
    actor_id: int,
    connection: Connection,
    config: NativeRuntimeConfig,
    parent: dict[str, Any],
    factory: EnvironmentFactory,
) -> None:
    environment, active, request_id, operation = None, False, 0, "hello"
    identity = ownership.process_identity(os.getpid())
    if identity is None:
        connection.close()
        return
    try:
        _parent_death_guard(parent)
        send(
            connection,
            {
                "schema": SCHEMA,
                "actor_id": actor_id,
                "request_id": 0,
                "op": "hello",
                "kind": "result",
                "payload": _metadata(actor_id, identity, None, False),
            },
        )
        last_request = 0
        while True:
            command = receive(connection)
            next_request, next_operation = command.get("request_id"), command.get("op")
            if (
                command.get("schema") != SCHEMA
                or command.get("actor_id") != actor_id
                or type(next_request) is not int
                or next_request <= last_request
                or not isinstance(next_operation, str)
            ):
                raise ValueError("native actor request identity/sequence mismatch")
            request_id, operation = next_request, next_operation
            last_request = request_id
            fields = command["payload"]
            stop = False
            if operation == "prepare":
                if environment is not None:
                    raise RuntimeError("close_session is required before preparing a replacement")
                selected = replace(config, timeout_s=fields.get("timeout_s", config.timeout_s))
                environment = factory(selected, fields["seed"])
                payload = _metadata(actor_id, identity, environment, False)
            elif operation == "reset":
                if environment is None or active:
                    raise RuntimeError("prepared environment and ended episode required for reset")
                state, info = environment.reset(**fields)
                active = True
                payload = {
                    "state": state,
                    "info": info,
                    "metadata": _metadata(actor_id, identity, environment, active),
                }
            elif operation == "step":
                if environment is None or not active:
                    raise RuntimeError("active native actor episode required")
                payload = environment.step_native(**fields)
                active = not (payload["terminated"] or payload["truncated"])
            elif operation == "session_reuse_status":
                if environment is None:
                    raise RuntimeError("prepared native actor environment required")
                payload = environment.session_reuse_status(**fields)
            elif operation in ("close_session", "close"):
                metadata = _metadata(actor_id, identity, environment, active)
                payload = _close_environment(environment, metadata)
                if payload["verified"] is not True:
                    raise RuntimeError("native actor session cleanup was not verified")
                environment, active = None, False
                stop = operation == "close"
            else:
                raise ValueError("unknown native actor operation")
            send(
                connection,
                {
                    "schema": SCHEMA,
                    "actor_id": actor_id,
                    "request_id": request_id,
                    "op": operation,
                    "kind": "result",
                    "payload": payload,
                    "metadata": _metadata(actor_id, identity, environment, active),
                },
            )
            if stop:
                break
    except BaseException as error:
        metadata = _metadata(actor_id, identity, environment, active)
        try:
            cleanup = _close_environment(environment, metadata)
        except BaseException as cleanup_error:
            cleanup = {
                "verified": False,
                "owned_processes_gone": False,
                "close_errors": [repr(cleanup_error)],
                **metadata,
            }
        environment = None
        with contextlib.suppress(Exception):
            send(
                connection,
                {
                    "schema": SCHEMA,
                    "actor_id": actor_id,
                    "request_id": request_id,
                    "op": operation,
                    "kind": "error",
                    "payload": {"error": repr(error), "cleanup": cleanup, "metadata": metadata},
                },
            )
    finally:
        if environment is not None:
            with contextlib.suppress(BaseException):
                _close_environment(environment, _metadata(actor_id, identity, environment, active))
        connection.close()
