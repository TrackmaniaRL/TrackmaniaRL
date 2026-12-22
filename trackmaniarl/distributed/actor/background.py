"""Required background workers for distributed actors."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from queue import Empty
from time import monotonic
from typing import Any, Protocol

import grpc

import trackmaniarl.distributed.actor.watchdog as actor_watchdog
from trackmaniarl.core.contracts import ExploratoryPolicy, ReplicablePolicy
from trackmaniarl.distributed.actor.errors import ActorBackgroundError
from trackmaniarl.distributed.actor.spool import SpoolRuntime
from trackmaniarl.distributed.actor.transport import (
    Client,
    PolicyReference,
    is_retryable_rpc_error,
)
from trackmaniarl.distributed.actor.watchdog import ProgressWatchdog

logger = logging.getLogger(__name__)


class BackgroundRuntime(SpoolRuntime, Protocol):
    watchdog: ProgressWatchdog
    target: str
    stop_reason: str
    force_refresh: threading.Event
    evaluate: threading.Event
    collect_allowed: threading.Event
    external_stop: Any | None
    client: Client
    _policy_ref: PolicyReference | None
    _evaluation_request: tuple[bytes, int, str] | None
    _evaluation_request_lock: Any
    _background_failure: ActorBackgroundError | None
    _background_failure_lock: Any

    def _policy(self) -> tuple[ReplicablePolicy, float, int, str]: ...

    def _new_policy(self) -> ReplicablePolicy: ...

    def _refresh_policy(self) -> None: ...

    def _sender_loop(self) -> None: ...

    def _policy_loop(self) -> None: ...

    def _heartbeat_loop(self) -> None: ...

    def _external_stop_loop(self) -> None: ...

    def _send_spooled_rollouts(self) -> None: ...

    def _discard_spooled(self, path: Path, size: int) -> None: ...

    def _stop_from_thread(self, stage: str, exc: BaseException) -> None: ...


@dataclass(frozen=True, slots=True)
class SubmittedRollout:
    path: Path
    size: int
    response: Mapping[str, Any]


def register(runtime: BackgroundRuntime) -> Mapping[str, Any]:
    while not runtime.stop.is_set():
        try:
            return runtime.client.call("Register", runtime._request_base())
        except grpc.RpcError as exc:
            if not is_retryable_rpc_error(exc):
                raise RuntimeError(f"actor registration rejected: {exc.details()}") from exc
            logger.info(
                "Actor %s (pid=%d): learner not ready at %s; retrying...",
                runtime.actor_id,
                os.getpid(),
                runtime.target,
            )
            runtime.stop.wait(1.0)
    raise RuntimeError("actor stopped before registering")


def start_background_workers(runtime: BackgroundRuntime) -> list[threading.Thread]:
    senders = _sender_workers(runtime)
    workers = [*senders, *_service_workers(runtime)]
    for worker in workers:
        worker.start()
    # Policy refresh can still be decoding/loading Torch tensors at shutdown.
    # Its lifetime must be joined alongside the spool senders, before Python
    # tears down the tensor runtime or the external stop mapping is closed.
    return workers


def _sender_workers(runtime: BackgroundRuntime) -> list[threading.Thread]:
    return [
        threading.Thread(
            target=runtime._sender_loop,
            name=f"trackmaniarl-rollout-sender-{index}",
            daemon=True,
        )
        for index in range(runtime.spec.distributed.max_inflight_chunks)
    ]


def _service_workers(runtime: BackgroundRuntime) -> list[threading.Thread]:
    return [
        threading.Thread(
            target=runtime._policy_loop,
            name="trackmaniarl-policy-refresh",
            daemon=True,
        ),
        threading.Thread(
            target=runtime._heartbeat_loop,
            name="trackmaniarl-actor-heartbeat",
            daemon=True,
        ),
        threading.Thread(
            target=runtime._external_stop_loop,
            name="trackmaniarl-actor-shutdown",
            daemon=True,
        ),
    ]


def sender_loop(runtime: BackgroundRuntime) -> None:
    try:
        runtime._send_spooled_rollouts()
    except Exception as exc:
        runtime._stop_from_thread("rollout sender", exc)


def send_spooled_rollouts(runtime: BackgroundRuntime) -> None:
    # A stop request can arrive while collection still owns an unflushed
    # buffer. Keep senders alive until collection has published that buffer.
    collection_done = getattr(runtime, "collection_done", runtime.stop)
    while not collection_done.is_set() or not runtime.queue.empty():
        try:
            path = runtime.queue.get(timeout=0.2)
        except Empty:
            continue
        _send_spooled_path(runtime, path)
        runtime.queue.task_done()


def _send_spooled_path(runtime: BackgroundRuntime, path: Path) -> None:
    while path.exists():
        try:
            payload = path.read_bytes()
            request = runtime.codec.decode(payload)
            response = runtime.client.call("Submit", request)
            submitted = SubmittedRollout(path, len(payload), response)
            if _handle_submit_response(runtime, submitted):
                break
        except grpc.RpcError as exc:
            if not is_retryable_rpc_error(exc):
                raise
            if runtime.stop.wait(1.0):
                # The durable file remains recoverable, but the launcher must
                # not treat this as a successfully drained actor.
                raise RuntimeError(f"could not drain rollout {path} during shutdown") from exc


def _handle_submit_response(runtime: BackgroundRuntime, submitted: SubmittedRollout) -> bool:
    response = submitted.response
    _handle_learner_signals(runtime, response)
    if response["accepted"]:
        runtime._discard_spooled(submitted.path, submitted.size)
        return False
    return _handle_rejected_rollout(runtime, submitted)


def _handle_learner_signals(runtime: BackgroundRuntime, response: Mapping[str, Any]) -> None:
    if response["force_refresh"]:
        runtime.force_refresh.set()
    if response["evaluate"]:
        _accept_evaluation_request(runtime, response)
    if response["stop"]:
        runtime.stop_reason = "learner requested stop"
        runtime.stop.set()


def _handle_rejected_rollout(runtime: BackgroundRuntime, submitted: SubmittedRollout) -> bool:
    response = submitted.response
    if response["reason"] == "admission_closed":
        # No ACK was issued. Preserve this spool file for a later retry.
        return True
    if response["reason"] not in {
        "hard_policy_lag",
        "stale_policy_generation",
        "future_policy_version",
    }:
        raise ValueError(f"unsupported rollout rejection: {response['reason']!r}")
    runtime._discard_spooled(submitted.path, submitted.size)
    runtime.force_refresh.set()
    return True


def _accept_evaluation_request(runtime: BackgroundRuntime, response: Mapping[str, Any]) -> None:
    snapshot = response["evaluation_snapshot"]
    version = response["evaluation_policy_version"]
    assignment_id = response.get("evaluation_assignment_id", "")
    if not isinstance(snapshot, bytes) or not snapshot or version < 0:
        raise ValueError("evaluation request requires a policy snapshot/version")
    if not isinstance(assignment_id, str):
        raise ValueError("invalid evaluation assignment ID")
    with runtime._evaluation_request_lock:
        runtime._evaluation_request = (snapshot, version, assignment_id)
    runtime.evaluate.set()


def policy_loop(runtime: BackgroundRuntime) -> None:
    refresh_at = monotonic()
    while not runtime.stop.wait(0.1):
        if not runtime.force_refresh.is_set() and monotonic() < refresh_at:
            continue
        try:
            runtime._refresh_policy()
            runtime.force_refresh.clear()
            refresh_at = monotonic() + runtime.spec.distributed.policy_refresh_s
        except grpc.RpcError as exc:
            if is_retryable_rpc_error(exc):
                continue
            runtime._stop_from_thread("policy refresh", exc)
            return
        except Exception as exc:
            runtime._stop_from_thread("policy refresh", exc)
            return


def refresh_policy(runtime: BackgroundRuntime) -> None:
    reference = runtime._policy_ref
    if reference is None:
        raise RuntimeError("actor policy is not initialized")
    _, _, current, generation = reference.snapshot()
    response = runtime.client.call(
        "Policy",
        {**runtime._request_base(), "current_version": current, "policy_generation": generation},
    )
    strict = runtime.spec.distributed.strict_update_budget
    if strict and not response["collect_allowed"]:
        runtime.collect_allowed.clear()
    if response["stop"]:
        runtime.stop_reason = "learner requested stop"
        runtime.stop.set()
    epsilon = float(response["epsilon"])
    version = int(response["policy_version"])
    new_generation = response.get("policy_generation")
    if not isinstance(new_generation, str) or not new_generation:
        raise ValueError("policy response requires a generation")
    if (generation != new_generation or version != current) and not response["snapshot"]:
        raise ValueError("policy generation or version changed without a snapshot")
    policy = _refreshed_policy(runtime, response["snapshot"])
    if isinstance(policy, ExploratoryPolicy):
        policy.set_exploration_epsilon(epsilon)
    reference.replace(policy, epsilon, version, new_generation)
    # A resumed actor keeps this snapshot for its entire next episode.
    if strict and response["collect_allowed"]:
        runtime.collect_allowed.set()


def _refreshed_policy(runtime: BackgroundRuntime, snapshot: Any) -> ReplicablePolicy:
    policy = runtime._new_policy()
    if snapshot:
        state = runtime.codec.decode(snapshot)
        if not isinstance(state, Mapping):
            raise ValueError("policy snapshot must decode to a mapping")
        policy.load_state(state)
    else:
        current_policy, _, _, _ = runtime._policy()
        policy.load_state(current_policy.export_state())
    return policy


def heartbeat_loop(runtime: BackgroundRuntime) -> None:
    while not runtime.stop.wait(runtime.spec.distributed.heartbeat_s):
        try:
            if _heartbeat_once(runtime):
                return
        except Exception as exc:
            runtime._stop_from_thread("heartbeat", exc)
            return


def _heartbeat_once(runtime: BackgroundRuntime) -> bool:
    try:
        _send_heartbeat(runtime)
    except grpc.RpcError as exc:
        if not is_retryable_rpc_error(exc):
            raise
    if runtime.stop.is_set():
        return True
    return _stop_on_collection_stall(runtime)


def _send_heartbeat(runtime: BackgroundRuntime) -> None:
    _, _, version, _ = runtime._policy()
    response = runtime.client.call(
        "Heartbeat",
        {
            **runtime._request_base(),
            "policy_version": version,
            "spool_bytes": runtime._current_spool_bytes(),
        },
    )
    if response["stop"]:
        runtime.stop_reason = "learner requested stop"
        runtime.stop.set()


def _stop_on_collection_stall(runtime: BackgroundRuntime) -> bool:
    watchdog = actor_watchdog.watchdog_of(runtime)
    if watchdog is None:
        return False
    error = actor_watchdog.stall(watchdog, runtime.spec.distributed.actor_stall_timeout_s)
    if error is None:
        return False
    runtime._stop_from_thread("collection watchdog", error)
    actor_watchdog.terminate_after_grace(actor_watchdog.STALL_EXIT_GRACE_S)
    return True


def stop_from_thread(runtime: BackgroundRuntime, stage: str, exc: BaseException) -> None:
    logger.exception("Actor %s %s failed; stopping the actor", runtime.actor_id, stage)
    failure = ActorBackgroundError(stage, exc)
    with runtime._background_failure_lock:
        if runtime._background_failure is None:
            runtime._background_failure = failure
            runtime.stop_reason = str(failure)
    runtime.stop.set()


def raise_background_failure(runtime: BackgroundRuntime) -> None:
    with runtime._background_failure_lock:
        failure = runtime._background_failure
    if failure is not None:
        raise failure from failure.cause


def external_stop_loop(runtime: BackgroundRuntime) -> None:
    if runtime.external_stop is None:
        return
    while not runtime.stop.is_set():
        if runtime.external_stop.wait(0.1):
            runtime.stop_reason = "local launcher shutdown"
            runtime.stop.set()
            return


def policy(runtime: BackgroundRuntime) -> tuple[ReplicablePolicy, float, int, str]:
    if runtime._policy_ref is None:
        raise RuntimeError("actor policy is not initialized")
    return runtime._policy_ref.snapshot()
