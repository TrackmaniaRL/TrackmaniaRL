"""Local and offline training commands."""

from __future__ import annotations

import argparse
import secrets
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic, sleep, time_ns
from typing import Any

from trackmaniarl.commands.common import (
    _new_attempt_spec,
    _resumed_attempt_spec,
    _spawn_context,
    _with_model_initialization_checkpoint,
)
from trackmaniarl.commands.distributed import (
    _actor_process,
    _configure_child_process,
    _learner_process,
)
from trackmaniarl.core.runtime import import_symbol, resolve_run
from trackmaniarl.core.spec import RunSpec
from trackmaniarl.distributed.actor_requests import ActorProcessRequest
from trackmaniarl.distributed.coordinator_types import (
    CoordinatorConfig,
    LearnerProcessRequest,
    ReplayRestoreMode,
)
from trackmaniarl.distributed.stop_signal import ProcessStopSignal
from trackmaniarl.trackmania.demonstrations import resolve_demonstration_paths

# Actor teardown includes native environment close, trace archiving, sender
# drain and background-worker joins. Its internal sender and worker grace
# periods are each 10 s, so the launcher's bound must exceed their sum.
_ACTOR_SHUTDOWN_GRACE_S = 60.0


@dataclass(frozen=True, slots=True)
class _LocalProcesses:
    learner: Any
    actor: Any
    shutdown: Any
    endpoint: str
    stop_file: Path | None = None
    actor_shutdown: Any | None = None


@dataclass(frozen=True, slots=True)
class _TrainingPlan:
    config: Path
    configured_spec: RunSpec
    spec: RunSpec


@dataclass(frozen=True, slots=True)
class _LocalRuntime:
    config: Path
    endpoint: str
    token: str
    shutdown: Any


def _train(args: argparse.Namespace) -> None:
    plan = _training_plan(args)
    learner_factory = import_symbol(plan.spec.components.learner.class_path)
    local = plan.spec.runtime == "local" or getattr(args, "local", False)
    if local or bool(getattr(learner_factory, "on_policy", False)):
        if plan.spec.runtime == "async":
            raise ValueError("runtime: async conflicts with --local or an on-policy learner")
        _train_locally(plan, args)
        return
    _train_asynchronously(plan, args)


def _training_plan(args: argparse.Namespace) -> _TrainingPlan:
    config = args.config.resolve()
    configured_spec = RunSpec.from_yaml(config)
    initialization = getattr(args, "model_initialization_checkpoint", None)
    source_spec = configured_spec
    if initialization is not None:
        source_spec = _with_model_initialization_checkpoint(
            configured_spec, initialization.resolve()
        )
    spec = _resumed_attempt_spec(config, source_spec, args)
    return _TrainingPlan(config, configured_spec, _new_attempt_spec(config, spec, args))


def _train_locally(plan: _TrainingPlan, args: argparse.Namespace) -> None:
    from trackmaniarl.api import fit

    if getattr(args, "demo", ()) or getattr(args, "reset_replay", False):
        raise ValueError("--demo and --reset-replay require the asynchronous runtime")
    if plan.spec.training.offline_pretrain_updates:
        raise ValueError("Local training does not import demonstrations. Use offline-pretrain.")
    stop_file = getattr(args, "stop_file", None)
    if stop_file is not None and stop_file.exists():
        raise ValueError(f"Stop file already exists; remove it before starting: {stop_file}")
    result = fit(
        plan.spec,
        directory=plan.config.parent,
        resume=getattr(args, "checkpoint", None),
        stop_file=stop_file,
    )
    print(
        f"Finished local run {plan.spec.run_id}: "
        f"transitions={result.transitions}, updates={result.updates}. "
        f"Artifacts: {plan.config.parent / plan.spec.artifacts_dir / plan.spec.run_id}"
    )


def _train_asynchronously(plan: _TrainingPlan, args: argparse.Namespace) -> None:
    config, temporary = _materialize_run_spec(plan)
    stopped_by_user = False
    try:
        processes = _spawn_local_processes(plan.spec, config, args)
        try:
            stopped_by_user = _supervise_local_processes(processes)
        finally:
            stop = _stop_local_processes_with_notice if stopped_by_user else _stop_local_processes
            stop(processes)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    if stopped_by_user:
        return
    _raise_process_failures(processes)
    print(
        f"Finished async run {plan.spec.run_id}. "
        f"Artifacts: {config.parent / plan.spec.artifacts_dir}"
    )


def _materialize_run_spec(plan: _TrainingPlan) -> tuple[Path, Path | None]:
    if plan.spec == plan.configured_spec:
        return plan.config, None
    temporary = plan.config.with_name(f".trackmaniarl-{plan.spec.run_id}-{time_ns()}.yaml")
    temporary.write_text(plan.spec.to_yaml(), encoding="utf-8")
    return temporary, temporary


def _spawn_local_processes(
    spec: RunSpec, config: Path, args: argparse.Namespace
) -> _LocalProcesses:
    stop_file = getattr(args, "stop_file", None)
    if stop_file is not None:
        stop_file = stop_file.resolve()
        if stop_file.exists():
            raise ValueError(f"Stop file already exists; remove it before starting: {stop_file}")
    context = _spawn_context()
    shutdown = ProcessStopSignal(context, wait_for_actor_drain=True)
    actor_shutdown = ProcessStopSignal(context)
    port = spec.distributed.port if "port" in spec.distributed.model_fields_set else 0
    endpoint = f"127.0.0.1:{port}"
    token = secrets.token_urlsafe(32)
    # One writer, one reader. A dead learner cannot strand the actor on
    # a shared lock, or send it to a different process on a busy port.
    bound_port = context.RawValue("i", 0)
    runtime = _LocalRuntime(config, endpoint, token, shutdown)
    learner_request = replace(_local_learner_request(runtime, args), bound_port=bound_port)
    actor_request = ActorProcessRequest(str(config), endpoint, "local-actor", token, actor_shutdown)
    learner = context.Process(
        target=_learner_process, args=(learner_request,), name="trackmaniarl-learner"
    )
    actor = context.Process(
        target=_local_actor, args=(actor_request, bound_port), name="trackmaniarl-local-actor"
    )
    return _LocalProcesses(learner, actor, shutdown, endpoint, stop_file, actor_shutdown)


def _local_actor(request: ActorProcessRequest, bound_port: Any) -> None:
    _configure_child_process(request.external_stop)
    while not bound_port.value:
        if request.external_stop is None or request.external_stop.wait(0.05):
            return
    _actor_process(replace(request, target=f"127.0.0.1:{bound_port.value}"))


def _local_learner_request(
    runtime: _LocalRuntime, args: argparse.Namespace
) -> LearnerProcessRequest:
    checkpoint = getattr(args, "checkpoint", None)
    demos = resolve_demonstration_paths(getattr(args, "demo", ()))
    return LearnerProcessRequest(
        str(runtime.config),
        runtime.endpoint,
        runtime.token,
        str(checkpoint) if checkpoint else None,
        (
            ReplayRestoreMode.LEARNER_ONLY
            if bool(getattr(args, "reset_replay", False))
            else ReplayRestoreMode.FULL
        ),
        runtime.shutdown,
        tuple(str(path) for path in demos),
    )


def _supervise_local_processes(processes: _LocalProcesses) -> bool:
    processes.learner.start()
    processes.actor.start()
    _print_process_launch(processes)
    try:
        return _wait_for_processes(processes)
    except KeyboardInterrupt:
        print("Ctrl+C received. Graceful training shutdown requested.", flush=True)
        print(
            "Do not press Ctrl+C again or close this terminal until "
            "'Safe shutdown complete' appears.",
            flush=True,
        )
        return True


def _print_process_launch(processes: _LocalProcesses) -> None:
    print("Local async training launched:", flush=True)
    print(
        f"  learner_pid={processes.learner.pid}  gradient updates, replay, checkpoints",
        flush=True,
    )
    print(f"  actor_pid={processes.actor.pid}      TrackMania rollouts -> learner", flush=True)
    print(f"  requested gRPC bind={processes.endpoint} (0 requests a free port)", flush=True)


def _wait_for_processes(processes: _LocalProcesses) -> bool:
    while processes.learner.is_alive() and processes.actor.is_alive():
        if _stop_file_requested(processes):
            return True
        sleep(0.25)
    if processes.actor.is_alive() or not processes.learner.is_alive():
        return False
    if processes.actor.exitcode == 0:
        _wait_for_learner_drain(processes)
        return processes.stop_file is not None and processes.stop_file.exists()
    print(
        f"Actor process (pid={processes.actor.pid}) exited first with "
        f"code={processes.actor.exitcode}; stopping learner "
        f"(pid={processes.learner.pid}) gracefully...",
        flush=True,
    )
    return False


def _wait_for_learner_drain(processes: _LocalProcesses) -> None:
    print(
        f"Actor process (pid={processes.actor.pid}) completed rollout collection; "
        f"waiting for learner (pid={processes.learner.pid}) to drain update credit...",
        flush=True,
    )
    # A successful actor exit confirms its sender threads have closed. Keep the
    # learner's server available until this point so accepted spools are not
    # stranded, then drain all journaled work before the final checkpoint.
    request_drain = getattr(processes.shutdown, "request_drain", None)
    if callable(request_drain):
        request_drain()
    while processes.learner.is_alive():
        if _stop_file_requested(processes):
            return
        sleep(0.25)


def _stop_file_requested(processes: _LocalProcesses) -> bool:
    if processes.stop_file is None or not processes.stop_file.exists():
        return False
    print("Stop file received. Stopping collection before draining learner updates...", flush=True)
    signal = processes.actor_shutdown or processes.shutdown
    signal.set()
    return True


def _stop_local_processes_with_notice(processes: _LocalProcesses) -> None:
    running = any(process.is_alive() for process in (processes.actor, processes.learner))
    if running:
        print(
            "Stopping the actor, then waiting up to 120s to drain updates and save...",
            flush=True,
        )
    forced = _shutdown_local_processes(processes, drain=True)
    if forced or processes.learner.exitcode not in (0, None):
        print(
            "The learner did not confirm a clean exit; the final checkpoint may be incomplete. "
            "Check the last checkpoint log before resuming.",
            flush=True,
        )
        raise RuntimeError("Training shutdown did not confirm a clean final checkpoint")
    _raise_process_failures(processes)
    print("Safe shutdown complete. The terminal may now be closed.", flush=True)


def _stop_local_processes(processes: _LocalProcesses) -> None:
    _shutdown_local_processes(processes)


def _shutdown_local_processes(processes: _LocalProcesses, *, drain: bool = False) -> bool:
    if processes.actor_shutdown is not None:
        processes.actor_shutdown.set()
    if not drain or processes.actor_shutdown is None:
        _signal_shutdown(processes.shutdown, processes.learner, processes.actor)
    _join_during_shutdown(processes.actor, timeout=_ACTOR_SHUTDOWN_GRACE_S)
    if drain and processes.actor_shutdown is not None:
        if processes.actor.is_alive() or processes.actor.exitcode not in (0, None):
            processes.shutdown.set()
        elif processes.learner.is_alive():
            processes.shutdown.request_drain()
    _join_during_shutdown(processes.learner, timeout=120)
    forced = any(process.is_alive() for process in (processes.actor, processes.learner))
    for process in (processes.actor, processes.learner):
        if process.is_alive():
            process.terminate()
        _join_during_shutdown(process, timeout=5)
    return forced


def _join_during_shutdown(process: Any, *, timeout: float) -> None:
    deadline = monotonic() + timeout
    while process.is_alive() and monotonic() < deadline:
        try:
            process.join(timeout=min(1.0, deadline - monotonic()))
        except KeyboardInterrupt:
            print(
                "Shutdown is already in progress; Ctrl+C was ignored to protect the checkpoint.",
                flush=True,
            )


def _signal_shutdown(shutdown: Any, *processes: Any) -> None:
    if any(process.is_alive() for process in processes):
        shutdown.set()


def _raise_process_failures(processes: _LocalProcesses) -> None:
    failures = [
        f"{name} process exited with code {process.exitcode}"
        for name, process in (("actor", processes.actor), ("learner", processes.learner))
        if process.exitcode not in (0, None)
    ]
    if failures:
        raise RuntimeError("; ".join(failures))


def _offline_pretrain(args: argparse.Namespace) -> None:
    config, spec, demonstrations = _offline_training_spec(args)
    try:
        result = _run_offline_pretraining(config, spec, demonstrations)
    except KeyboardInterrupt:
        print(
            "Offline pretraining stopped. Any checkpoint write already started was allowed "
            "to finish; verify the last checkpoint log before resuming.",
            flush=True,
        )
        return
    if not result.checkpoints:
        print(f"Offline pretraining complete: updates={result.updates}, final checkpoint disabled.")
        return
    checkpoint = result.checkpoints[-1]
    print(f"Offline pretraining complete: updates={result.updates}, checkpoint={checkpoint}")


def _offline_training_spec(args: argparse.Namespace) -> tuple[Path, RunSpec, tuple[Path, ...]]:
    config = args.config.resolve()
    spec = RunSpec.from_yaml(config)
    initialization = args.model_initialization_checkpoint
    if initialization is not None:
        spec = _with_model_initialization_checkpoint(spec, initialization.resolve())
    spec = _new_attempt_spec(config, spec, args)
    if spec.training.offline_pretrain_updates == 0:
        raise ValueError("offline-pretrain requires training.offline_pretrain_updates > 0")
    return config, spec, tuple(resolve_demonstration_paths(args.demo))


def _run_offline_pretraining(config: Path, spec: RunSpec, demonstrations: tuple[Path, ...]) -> Any:
    from trackmaniarl.distributed.coordinator import Coordinator
    from trackmaniarl.distributed.protocol import run_fingerprint

    run = resolve_run(spec, base_dir=config.parent)
    try:
        coordinator = Coordinator(
            run,
            CoordinatorConfig(
                bind=f"127.0.0.1:{spec.distributed.port}",
                token=secrets.token_urlsafe(32),
                fingerprint=run_fingerprint(spec, config.parent),
                demo_paths=demonstrations,
            ),
        )
        return coordinator.run_offline_pretraining()
    finally:
        run.logger.close()
