from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from tests.integration.runtime._sensor_matrix import ALGORITHMS, assert_action, compact_model
from tests.integration.trackmania.test_scaffold_evaluation import _evaluation_suite, _patch_geometry
from trackmaniarl.core.config.spec import EvaluationSuiteSpec, RunSpec
from trackmaniarl.core.contracts import EvaluatorRuntimeRequest, PolicyMode
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.core.training.trainer import Trainer
from trackmaniarl.project.scaffold_run_templates import _trackmania_telemetry_config
from trackmaniarl.trackmania.evaluation import TrackmaniaEvaluator


class TelemetryEnvironment:
    def __init__(self) -> None:
        self.steps = 0

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        self.steps = 0
        return np.zeros(33, dtype=np.float32), {}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert_action(action)
        self.steps += 1
        return (
            np.full(33, self.steps / 10.0, dtype=np.float32),
            1.0,
            self.steps == 4,
            False,
            {"termination_reason": "finished" if self.steps == 4 else "", "race_time_ms": 40.0},
        )

    def close(self) -> None:
        pass


class TelemetryEnvironmentFactory:
    def create(self, *, seed: int, evaluation_map: Any = None) -> TelemetryEnvironment:
        return TelemetryEnvironment()


def _spec(algorithm: str, directory: Path) -> RunSpec:
    config = yaml.safe_load(_trackmania_telemetry_config(algorithm))
    config["artifacts_dir"] = str(directory)
    config.pop("evaluation")
    components = config["components"]
    components.pop("evaluator")
    compact_model(components, algorithm)
    components["environment"] = {"class_path": f"{__name__}:TelemetryEnvironmentFactory"}
    components["replay_store"]["kwargs"] = {"capacity": 32}
    if algorithm == "ppo":
        config["training"].update(
            total_transitions=16, sequence_length=4, checkpoint_interval_updates=1
        )
        return RunSpec.model_validate(config)
    config["training"].update(
        total_transitions=16,
        batch_size=2,
        n_step=1,
        warmup_transitions=2,
        updates_per_transition=0.5,
        checkpoint_interval_updates=1,
    )
    return RunSpec.model_validate(config)


def test_bundled_actor_critic_collects_updates_resumes_and_evaluates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    _patch_geometry(monkeypatch)
    suite = _evaluation_suite(tmp_path, trials_per_map=2)
    for algorithm in ALGORITHMS:
        with subtests.test(algorithm=algorithm):
            _assert_telemetry_learning(_spec(algorithm, tmp_path / algorithm), suite)


def _assert_telemetry_learning(spec: RunSpec, suite: EvaluationSuiteSpec) -> None:
    run = resolve_run(spec)
    try:
        result = Trainer(run).train()
        assert result.updates == (4 if getattr(run.learner, "on_policy", False) else 7)
        state = run.learner.state_dict()
        observation = run.feature_pipeline.transform_observation(np.zeros(33))
        policy_action = run.learner.policy().act(observation, PolicyMode.EVALUATION)
        run.learner.load_state_dict(state)
        np.testing.assert_array_equal(
            run.learner.policy().act(observation, PolicyMode.EVALUATION), policy_action
        )
    finally:
        run.logger.close()
    restored = resolve_run(spec.model_copy(update={"run_id": "continued"}))
    try:
        continued = Trainer(restored, resume_checkpoint=result.checkpoints[0]).train()
        assert continued.transitions == 16
        assert continued.updates == result.updates
        np.testing.assert_array_equal(
            restored.learner.policy().act(observation, PolicyMode.EVALUATION), policy_action
        )
        evaluator = TrackmaniaEvaluator(
            EvaluatorRuntimeRequest(
                suite=suite,
                environment_factory=restored.environment_factory,
                feature_pipeline=restored.feature_pipeline,
            )
        )
        metrics = evaluator.evaluate(restored.learner.policy())
        assert metrics["eval/finish_rate"] == 1.0
        assert metrics["eval/finish_time_s"] == pytest.approx(0.04)
    finally:
        restored.logger.close()
