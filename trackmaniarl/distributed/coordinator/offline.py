"""Demonstration import and offline pretraining for the coordinator."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

from trackmaniarl.core.replay.readiness import replay_ready
from trackmaniarl.distributed.coordinator.support import _MetricAccumulator

if TYPE_CHECKING:
    from trackmaniarl.distributed.coordinator.service import Coordinator

logger = logging.getLogger("trackmaniarl.distributed.coordinator")


@dataclass(slots=True)
class _DemonstrationImport:
    transitions: int = 0
    finish_times: list[float] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _OfflineRun:
    coordinator: Coordinator
    updates: int
    started_at: float


@dataclass(frozen=True, slots=True)
class _OfflineProgress:
    run: _OfflineRun
    index: int
    summary: Mapping[str, float]


def import_demonstrations(coordinator: Coordinator) -> None:
    if not coordinator.demo_paths:
        return
    loader = _demonstration_loader(coordinator)
    validate_set = getattr(coordinator.run.environment_factory, "validate_demonstration_set", None)
    if callable(validate_set):
        validate_set(
            tuple(coordinator.demo_paths), coordinator.run.feature_pipeline, coordinator.run.spec
        )
    total = len(coordinator.demo_paths)
    print(f"Importing {total} demonstration file(s) into replay...", flush=True)
    imported = _DemonstrationImport()
    for index, path in enumerate(coordinator.demo_paths, start=1):
        count, finish_time = _import_demonstration(coordinator, loader, path)
        imported.transitions += count
        imported.finish_times.append(finish_time)
        print(
            f"Demonstration import: {index}/{total}, {count} transitions, {path.name}",
            flush=True,
        )
    _log_demonstration_import(coordinator, imported)


def _demonstration_loader(coordinator: Coordinator) -> Callable[..., Any]:
    loader = getattr(coordinator.run.environment_factory, "load_demonstration", None)
    if not callable(loader):
        raise ValueError("configured environment does not support replay demonstrations")
    return cast(Callable[..., Any], loader)


def _import_demonstration(
    coordinator: Coordinator, loader: Callable[..., Any], path: Path
) -> tuple[int, float]:
    transitions = loader(path, coordinator.run.feature_pipeline)
    for transition in transitions:
        coordinator.run.replay_store.append(transition)
    count = len(transitions)
    finish_time = float(transitions[0].info["sampling/projected_lap_time_s"])
    logger.info("Imported demonstration %s: %d transitions", path, count)
    return count, finish_time


def _log_demonstration_import(coordinator: Coordinator, imported: _DemonstrationImport) -> None:
    print(
        "Demonstration import complete: "
        f"{imported.transitions} transitions from {len(coordinator.demo_paths)} file(s)",
        flush=True,
    )
    payload = {
        "files": len(coordinator.demo_paths),
        "transitions": imported.transitions,
        "best_finish_time_s": min(imported.finish_times),
        "replay_size": len(coordinator.run.replay_store),
    }
    coordinator.run.logger.log("train/demonstrations", payload, step=coordinator.counters.updates)


def offline_pretrain(coordinator: Coordinator) -> None:
    updates = coordinator.run.spec.training.offline_pretrain_updates
    if updates == 0:
        return
    _validate_offline_run(coordinator)
    run = _OfflineRun(coordinator, updates, perf_counter())
    _log_offline_pretraining(run, _run_offline_updates(run))


def _validate_offline_run(coordinator: Coordinator) -> None:
    if not coordinator.demo_paths:
        raise ValueError("offline_pretrain_updates requires at least one demonstration")
    if not replay_ready(coordinator.run, 0, offline=True):
        raise RuntimeError(
            "offline demonstration replay cannot satisfy the configured sample request"
        )


def _run_offline_updates(run: _OfflineRun) -> Mapping[str, float]:
    coordinator = run.coordinator
    begin = getattr(coordinator.run.learner, "begin_offline_pretraining", None)
    end = getattr(coordinator.run.learner, "end_offline_pretraining", None)
    if callable(begin):
        coordinator._checkpoint_safe = False
        begin()
        coordinator._checkpoint_safe = True
    try:
        return _offline_update_loop(run)
    finally:
        if callable(end):
            safe = coordinator._checkpoint_safe
            coordinator._checkpoint_safe = False
            end()
            coordinator._checkpoint_safe = safe


def _offline_update_loop(run: _OfflineRun) -> Mapping[str, float]:
    totals = _MetricAccumulator()
    window = _MetricAccumulator()
    interval = min(25, run.updates)
    for index in range(1, run.updates + 1):
        metrics = _offline_update(run)
        totals.add(metrics)
        window.add(metrics)
        if index % interval == 0 or index == run.updates:
            _report_offline_progress(_OfflineProgress(run, index, window.flush()))
    return totals.flush()


def _offline_update(run: _OfflineRun) -> Mapping[str, float]:
    coordinator = run.coordinator
    spec = coordinator.run.spec.training
    request = spec.batch_request(beta=spec.replay_beta(0))
    coordinator._checkpoint_safe = False
    batch = coordinator.run.sampler.sample(coordinator.run.replay_store, request)
    result = coordinator.run.learner.update(batch)
    values, priorities = result if isinstance(result, tuple) else (result, None)
    if priorities is not None:
        coordinator.run.sampler.update_priorities(priorities)
    coordinator.counters.updates += 1
    coordinator._checkpoint_safe = True
    return values


def _report_offline_progress(progress: _OfflineProgress) -> None:
    coordinator = progress.run.coordinator
    payload = _offline_progress_payload(progress)
    coordinator.run.logger.log(
        "train/offline_pretrain_progress", payload, step=coordinator.counters.updates
    )
    print(_offline_progress_message(progress, payload), flush=True)


def _offline_progress_payload(progress: _OfflineProgress) -> dict[str, float]:
    elapsed = perf_counter() - progress.run.started_at
    rate = progress.index / max(elapsed, 1e-9)
    return {
        **progress.summary,
        "debug/offline_progress_fraction": progress.index / progress.run.updates,
        "timing/offline_updates_per_s": rate,
        "timing/offline_eta_s": (progress.run.updates - progress.index) / rate,
    }


def _offline_progress_message(progress: _OfflineProgress, payload: Mapping[str, float]) -> str:
    loss = float(progress.summary.get("loss/total", float("nan")))
    accuracy = float(progress.summary.get("debug/demo_accuracy", float("nan")))
    rate = payload["timing/offline_updates_per_s"]
    eta = payload["timing/offline_eta_s"]
    fraction = 100.0 * progress.index / progress.run.updates
    return (
        f"Offline pretraining: {progress.index}/{progress.run.updates} ({fraction:.1f}%), "
        f"loss={loss:.4f}, demo_accuracy={accuracy:.3f}, {rate:.1f} update/s, ETA={eta:.1f}s"
    )


def _log_offline_pretraining(run: _OfflineRun, summary: Mapping[str, float]) -> None:
    coordinator = run.coordinator
    duration = perf_counter() - run.started_at
    payload = {
        **summary,
        "updates": run.updates,
        "replay_size": len(coordinator.run.replay_store),
        "duration_s": duration,
    }
    coordinator.run.logger.log("train/offline_pretrain", payload, step=coordinator.counters.updates)
    print(
        "Offline pretraining complete: "
        f"updates={run.updates}, replay={len(coordinator.run.replay_store)}, "
        f"duration={duration:.1f}s",
        flush=True,
    )
