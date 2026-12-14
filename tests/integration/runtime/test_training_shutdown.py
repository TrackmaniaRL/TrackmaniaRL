import multiprocessing
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import pytest

from tests.integration.runtime.distributed_evaluation_support import _stopped_coordinator
from tests.integration.runtime.distributed_runtime_support import (
    _crash_submit_request,
    _transition,
    _TransitionSpec,
)
from trackmaniarl.commands import training
from trackmaniarl.distributed.coordinator.runtime import (
    _run_learning,
    _run_offline_pretraining,
    close_runtime,
)
from trackmaniarl.distributed.coordinator.service import Coordinator
from trackmaniarl.distributed.protocol import transition_to_wire
from trackmaniarl.distributed.stop_signal import ProcessStopSignal


def test_graceful_stop_drains_journal_and_credit_before_partial_budget_save(tmp_path: Path) -> None:
    events: list[str] = []
    coordinator = _stopped_coordinator(tmp_path, events)
    stop = ProcessStopSignal(multiprocessing.get_context("spawn"))
    stop.request_drain()
    coordinator.external_stop = stop
    coordinator._prepare_training()
    for index in range(3):
        payload = dict(coordinator.codec.decode(_crash_submit_request(coordinator).value))
        payload["sequence"] = index
        payload["transitions"] = [
            transition_to_wire(_transition(_TransitionSpec("actor", index, 1.0)))
        ]
        row, _ = coordinator.journal.append(
            "crashed-session", index, coordinator.codec.encode(payload)
        )
        coordinator._rollouts.put((row, 0.0))
    try:
        result = _run_learning(coordinator)
    finally:
        close_runtime(coordinator)
    assert coordinator.counters.transitions < coordinator.run.spec.training.total_transitions
    assert coordinator.counters.transitions == 3
    assert coordinator.counters.updates == 2
    assert coordinator.counters.update_credit == 0
    checkpoint = coordinator.run.checkpoint_codec.load(result.checkpoints[-1])
    assert checkpoint["distributed"]["updates"] == 2
    assert checkpoint["distributed"]["update_credit"] == 0
    assert checkpoint["distributed"]["journal_applied_frontier"] == 3


class _TimedLearner:
    """Advance the shutdown clock without starting or terminating a real process."""

    def __init__(self, work: int) -> None:
        self.work = work
        self.elapsed = 0.0
        self.terminated = False

    def now(self) -> float:
        return self.elapsed

    def join(self, *, timeout: float) -> None:
        self.elapsed += timeout

    def is_alive(self) -> bool:
        return self.elapsed < self.work and not self.terminated

    def terminate(self) -> None:
        self.terminated = True


def test_launcher_allows_long_credit_drain_only_after_clean_actor_exit(
    monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    for case, actor_exit, work, limit in (
        ("slow checkpoint", 0, 900, 900),
        ("stalled drain", 0, 1300, 1200),
        ("failed actor", 1, 900, 120),
        ("emergency", 0, 900, 120),
    ):
        with subtests.test(case=case):
            learner = _TimedLearner(work)
            monkeypatch.setattr(training, "monotonic", learner.now)
            actor = Mock(exitcode=actor_exit)
            actor.is_alive.return_value = False
            shutdown = Mock()
            processes = training._LocalProcesses(
                learner, actor, shutdown, "test", actor_shutdown=Mock()
            )
            forced = training._shutdown_local_processes(processes, drain=case != "emergency")
            assert learner.elapsed == limit
            assert forced == learner.terminated == (work > limit)
            if limit > 120:
                shutdown.request_drain.assert_called_once_with()
                shutdown.set.assert_not_called()
            else:
                shutdown.set.assert_called_once_with()
                shutdown.request_drain.assert_not_called()


def _offline_spec() -> SimpleNamespace:
    training = SimpleNamespace(offline_pretrain_updates=1, save_final_checkpoint=True)
    return SimpleNamespace(training=training)


class _OfflineInterruptHarness:
    def __init__(self, tmp_path: Path, captured: dict[str, int]) -> None:
        self.tmp_path = tmp_path
        self.captured = captured

    def interrupt(self) -> None:
        raise KeyboardInterrupt

    def save_checkpoint(self) -> Path:
        self.captured["checkpoints"] += 1
        return self.tmp_path / "interrupted.pt"

    def wait(self) -> None:
        self.captured["waits"] += 1


def _interrupted_coordinator(tmp_path: Path, captured: dict[str, int]) -> Coordinator:
    harness = _OfflineInterruptHarness(tmp_path, captured)
    coordinator = SimpleNamespace(
        run=SimpleNamespace(spec=_offline_spec()),
        demo_paths=(tmp_path / "demo.npz",),
        journal=SimpleNamespace(has_history=lambda: False),
        _prepare_training=lambda: None,
        _import_demonstrations=lambda: None,
        _offline_pretrain=harness.interrupt,
        _checkpoint=harness.save_checkpoint,
        _checkpoint_writer=SimpleNamespace(wait=harness.wait),
    )
    return cast(Coordinator, coordinator)


def test_interrupted_offline_pretraining_writes_a_final_checkpoint(tmp_path: Path) -> None:
    captured = {"checkpoints": 0, "waits": 0}
    coordinator = _interrupted_coordinator(tmp_path, captured)

    with pytest.raises(KeyboardInterrupt):
        _run_offline_pretraining(coordinator)

    assert captured == {"checkpoints": 1, "waits": 1}
