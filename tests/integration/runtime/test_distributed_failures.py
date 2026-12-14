from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import trackmaniarl.distributed.coordinator.runtime as coordinator_runtime
from tests.integration.runtime.distributed_runtime_support import (
    _DISTRIBUTED_TOKEN,
    _ephemeral_port,
    _resolved_run,
)
from trackmaniarl.distributed.coordinator.service import Coordinator
from trackmaniarl.distributed.coordinator.types import CoordinatorConfig


def _failing_coordinator(tmp_path: Path) -> Coordinator:
    run = _resolved_run(
        tmp_path,
        "run-failure",
        {"total_transitions": 10, "warmup_transitions": 10, "checkpoint_interval_updates": None},
    )
    config = CoordinatorConfig(f"127.0.0.1:{_ephemeral_port()}", _DISTRIBUTED_TOKEN, "fingerprint")
    return Coordinator(run, config)


def test_distributed_run_failure_is_emitted_and_resources_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    coordinator = _failing_coordinator(tmp_path)

    def fail(runtime: Coordinator) -> Any:
        del runtime
        raise RuntimeError("simulated learner-loop failure")

    monkeypatch.setattr(coordinator_runtime, "_run_forever", fail)

    with pytest.raises(RuntimeError, match="simulated learner-loop failure"):
        coordinator.run_forever()

    run = coordinator.run
    assert run.logger.events.count("run/failure") == 1
    failure = dict(run.logger.records)["run/failure"]
    assert failure["phase"] == "distributed_training"
    assert failure["exception_type"] == "RuntimeError"
