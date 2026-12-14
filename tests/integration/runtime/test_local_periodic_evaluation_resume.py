"""Local periodic-evaluation recovery across interruption and resume."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tests.integration.runtime.core_runtime_support import FakeEnvironment, runtime_spec
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import ResolvedRun, resolve_run
from trackmaniarl.core.training.trainer import Trainer


class _InterruptedError(RuntimeError):
    pass


class _CollectionReachedError(RuntimeError):
    pass


class _Evaluator:
    def __init__(
        self,
        events: list[str],
        *,
        fail: bool = False,
        stop: Path | None = None,
    ) -> None:
        self.events = events
        self.fail = fail
        self.stop = stop
        self.checkpoint: Path | None = None

    def set_checkpoint(self, checkpoint: str | Path) -> None:
        self.checkpoint = Path(checkpoint)

    def evaluate(self, policy: object) -> dict[str, float]:
        del policy
        self.events.append("evaluation")
        assert self.checkpoint is not None
        assert self.checkpoint.is_file()
        if self.fail:
            raise _InterruptedError("evaluation interrupted")
        if self.stop is not None:
            self.stop.touch()
        return {"eval/finish_rate": 1.0}


class _Factory:
    def __init__(self, events: list[str], *, fail_on_create: bool = False) -> None:
        self.events = events
        self.fail_on_create = fail_on_create

    def create(self, *, seed: int) -> FakeEnvironment:
        del seed
        self.events.append("collect")
        if self.fail_on_create:
            raise _CollectionReachedError
        return FakeEnvironment()


def _spec(tmp_path: Path) -> RunSpec:
    payload = runtime_spec(tmp_path).model_dump(mode="json")
    payload["components"]["environment"] = {
        "class_path": "tests.integration.runtime.core_runtime_support:FakeEnvironmentFactory"
    }
    payload["components"]["evaluator"] = {
        "class_path": "tests.integration.runtime.core_runtime_support:RecordingEvaluator"
    }
    payload["training"] = {
        "total_transitions": 10,
        "max_episode_steps": 2,
        "batch_size": 1,
        "warmup_transitions": 2,
        "updates_per_transition": 1.0,
        "checkpoint_interval_updates": 1,
        "evaluate_every_episodes": 2,
        "save_final_checkpoint": False,
    }
    return RunSpec.model_validate(payload)


def _run(spec: RunSpec, evaluator: _Evaluator, factory: _Factory) -> ResolvedRun:
    return replace(resolve_run(spec), evaluator=evaluator, environment_factory=factory)


def _train(run: ResolvedRun, *, checkpoint: Path | None = None, stop: Path | None = None) -> Any:
    try:
        return Trainer(run, resume_checkpoint=checkpoint, stop_file=stop).train()
    finally:
        run.logger.close()


def _pending_checkpoint(run: ResolvedRun) -> Path:
    candidates = sorted((run.run_dir / "checkpoints").glob("update-*.pt"))
    pending = [
        path
        for path in candidates
        if run.checkpoint_codec.load(path).get("pending_periodic_evaluation") is True
    ]
    assert pending
    return pending[-1]


def _interrupted_checkpoint(spec: RunSpec) -> Path:
    events: list[str] = []
    run = _run(spec, _Evaluator(events, fail=True), _Factory(events))
    with pytest.raises(_InterruptedError, match="evaluation interrupted"):
        _train(run)
    assert events[-1] == "evaluation"
    return _pending_checkpoint(run)


def _completed_checkpoint(spec: RunSpec, stop: Path) -> Path:
    events: list[str] = []
    evaluator = _Evaluator(events, stop=stop)
    run = _run(spec, evaluator, _Factory(events))
    result = _train(run, stop=stop)
    assert result.transitions == 4
    assert events[-1] == "evaluation"
    return _pending_checkpoint(run)


def test_resume_replays_only_unfinished_periodic_evaluations(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    with subtests.test(previous_evaluation="interrupted"):
        spec = _spec(tmp_path / "interrupted")
        checkpoint = _interrupted_checkpoint(spec)
        stop = tmp_path / "interrupted" / "stop"
        events: list[str] = []
        run = _run(spec, _Evaluator(events, stop=stop), _Factory(events))
        result = _train(run, checkpoint=checkpoint, stop=stop)
        assert events == ["evaluation"]
        assert result.transitions == 4
        assert result.updates == 2

    with subtests.test(previous_evaluation="completed"):
        spec = _spec(tmp_path / "completed")
        stop = tmp_path / "completed" / "stop"
        checkpoint = _completed_checkpoint(spec, stop)
        stop.unlink()
        events = []
        run = _run(spec, _Evaluator(events), _Factory(events, fail_on_create=True))
        with pytest.raises(_CollectionReachedError):
            _train(run, checkpoint=checkpoint, stop=stop)
        assert events == ["collect"]
