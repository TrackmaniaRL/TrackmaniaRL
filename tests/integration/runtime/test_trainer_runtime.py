"""Trainer lifecycle tests for the isolated runtime."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tests.integration.runtime.core_runtime_support import (
    FakeEnvironment,
    ppo_spec,
    runtime_spec,
)
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import ResolvedRun, resolve_run
from trackmaniarl.core.training.support import TrainingResult
from trackmaniarl.core.training.trainer import Trainer

_FAKE_ENVIRONMENT = "tests.integration.runtime.core_runtime_support:FakeEnvironmentFactory"


def _trainer_spec(tmp_path: Path) -> RunSpec:
    payload = runtime_spec(tmp_path).model_dump(mode="json")
    payload["components"]["environment"] = {"class_path": _FAKE_ENVIRONMENT}
    payload["training"] = {
        "total_transitions": 4,
        "max_episode_steps": 2,
        "batch_size": 1,
        "warmup_transitions": 1,
        "updates_per_transition": 1.0,
        "checkpoint_interval_updates": 1,
    }
    return RunSpec.model_validate(payload)


def _train_and_close(run: ResolvedRun, resume_checkpoint: Path | None = None) -> TrainingResult:
    try:
        return Trainer(run, resume_checkpoint=resume_checkpoint).train()
    finally:
        run.logger.close()


def test_local_trainer_updates_ppo_once_per_fresh_episode(tmp_path: Path) -> None:
    result = _train_and_close(resolve_run(ppo_spec(tmp_path)))
    assert result.episodes == 2
    assert result.updates == 2


class _InterruptAfterFirstStep(FakeEnvironment):
    def step(self, action: object) -> tuple[dict[str, float], float, bool, bool, dict[str, object]]:
        if self.step_index == 1:
            raise KeyboardInterrupt
        return super().step(action)


class _InterruptAfterFirstStepFactory:
    def __init__(self) -> None:
        self.created = 0

    def create(self, *, seed: int) -> FakeEnvironment:
        del seed
        self.created += 1
        return FakeEnvironment() if self.created == 1 else _InterruptAfterFirstStep()


def test_local_resume_after_interrupt_during_episode(tmp_path: Path) -> None:
    spec = _trainer_spec(tmp_path)
    resolved = resolve_run(spec)
    interrupted = replace(resolved, environment_factory=_InterruptAfterFirstStepFactory())
    checkpoint = interrupted.run_dir / "checkpoints" / "update-00000001.pt"
    try:
        with pytest.raises(KeyboardInterrupt):
            Trainer(interrupted).train()
    finally:
        interrupted.logger.close()
    resumed = resolve_run(spec)
    try:
        result = Trainer(resumed, resume_checkpoint=checkpoint).train()
    finally:
        resumed.logger.close()
    assert result.transitions == 4


def test_interrupt_during_final_evaluation_keeps_completed_checkpoint(tmp_path: Path) -> None:
    run = resolve_run(_trainer_spec(tmp_path))
    checkpoint = run.run_dir / "checkpoints" / "update-00000003.pt"

    class InterruptedEvaluation:
        def evaluate(self, policy: object) -> dict[str, float]:
            self.before = checkpoint.read_bytes()
            raise KeyboardInterrupt

    evaluator = InterruptedEvaluation()
    with pytest.raises(KeyboardInterrupt):
        _train_and_close(replace(run, evaluator=evaluator))
    assert run.checkpoint_codec.load(checkpoint)["training_completed"] is True
    assert checkpoint.read_bytes() == evaluator.before


def test_interrupt_during_update_preserves_previous_checkpoint(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for on_policy in (False, True):
        mode = "on-policy" if on_policy else "off-policy"
        with subtests.test(mode=mode), pytest.MonkeyPatch.context() as patch:
            _assert_interrupted_update(tmp_path / mode, patch, on_policy=on_policy)


def _assert_interrupted_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, on_policy: bool
) -> None:
    if on_policy:
        payload = ppo_spec(tmp_path).model_dump(mode="json")
        payload["training"]["checkpoint_interval_updates"] = 1
        spec = RunSpec.model_validate(payload)
    else:
        spec = _trainer_spec(tmp_path)
    run = resolve_run(spec)
    update = run.learner.update
    calls = 0

    def interrupted_update(batch: Any) -> Any:
        nonlocal calls
        result = update(batch)
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(run.learner, "update", interrupted_update)
    checkpoint = run.run_dir / "checkpoints" / "update-00000001.pt"
    try:
        with pytest.raises(KeyboardInterrupt):
            Trainer(run).train()
    finally:
        run.logger.close()
    state = run.checkpoint_codec.load(checkpoint)
    assert state["counters"]["updates"] == 1
    assert state["counters"]["transitions"] == 2
    assert _train_and_close(resolve_run(spec), checkpoint).transitions == 4


def test_local_milestone_cannot_replace_or_prune_newer_progress(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for warmup in (1, 4):
        with subtests.test(warmup=warmup):
            _assert_preserved_milestone(tmp_path / f"warmup-{warmup}", warmup)


def _assert_preserved_milestone(tmp_path: Path, warmup: int) -> None:
    from trackmaniarl.core.training.support import TrainingCounters

    spec = _trainer_spec(tmp_path)
    training = spec.training.model_copy(
        update={
            "checkpoint_keep_last": 1,
            "checkpoint_milestones": (2,),
            "warmup_transitions": warmup,
        }
    )
    spec = spec.model_copy(update={"training": training})
    run = resolve_run(spec)
    try:
        trainer = Trainer(run)
        run.learner.setup(run.learner_context())
        for transitions in (2, 4):
            path = trainer._write_checkpoint(
                TrainingCounters(transitions=transitions, updates=max(0, transitions - warmup))
            )
        milestone = next(path.parent.glob("milestone-*.pt"))
        before = path.read_bytes()
        with pytest.raises(ValueError, match="Cannot rewind"):
            _train_and_close(resolve_run(spec), milestone)
        assert path.read_bytes() == before
    finally:
        run.logger.close()


def test_relative_resume_loads_latest_replay_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import patch

    monkeypatch.chdir(tmp_path)
    spec = _trainer_spec(tmp_path)
    result = _train_and_close(resolve_run(spec))
    path = result.checkpoints[-1].resolve().relative_to(tmp_path.resolve())
    run = resolve_run(spec)
    with patch.object(run.checkpoint_codec, "load", wraps=run.checkpoint_codec.load) as load:
        _train_and_close(run, path)
        load.assert_called_once_with(path)
