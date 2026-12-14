"""Failures, timer sources and observed camera timing survive evaluation export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.integration.trackmania.test_scaffold_evaluation import (
    _evaluation_suite,
    _EvaluationPolicy,
    _IdentityPipeline,
    _patch_geometry,
)
from trackmaniarl.core.collection.environment_errors import EnvironmentPausedError
from trackmaniarl.core.config.spec import EvaluationSuiteSpec
from trackmaniarl.core.contracts import EvaluatorRuntimeRequest
from trackmaniarl.trackmania.evaluation import TrackmaniaEvaluator


class _ScenarioEnvironment:
    def __init__(self, scenario: str) -> None:
        self.scenario, self.steps = scenario, 0

    def reset(self, *, seed: int | None = None) -> tuple[float, dict[str, Any]]:
        self.steps = 0
        return 0.0, {}

    def step(self, action: Any) -> tuple[float, float, bool, bool, dict[str, Any]]:
        self.steps += 1
        if self.scenario == "telemetry_error" and self.steps == 2:
            raise TimeoutError("test packet deadline")
        if self.scenario == "capture_interruption" and self.steps == 2:
            raise EnvironmentPausedError("background")
        terminated = self.scenario == "finished"
        info = {
            "progress_pct": 23.0,
            "vision/capture_ms": 3.0,
            "vision/pairing_delay_ms": 4.0,
            "step_race_time_ms": 50.0,
        }
        if terminated:
            info["termination_reason"] = self.scenario
            info["race_time_ms"] = 12345.0
        return 1.0, 2.0, terminated, False, info

    def close(self) -> None:
        pass


class _ScenarioFactory:
    def __init__(self, scenario: str) -> None:
        self.scenario = scenario

    def create(self, *, seed: int, evaluation_map: object) -> _ScenarioEnvironment:
        return _ScenarioEnvironment(self.scenario)


def test_every_declared_trial_retains_its_termination_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    _patch_geometry(monkeypatch)
    suite = _evaluation_suite(tmp_path, trials_per_map=3)
    for scenario in ("finished", "telemetry_error", "capture_interruption"):
        with subtests.test(scenario):
            directory = tmp_path / scenario
            directory.mkdir()
            _check_trial_provenance(directory, scenario, suite)


def _check_trial_provenance(tmp_path: Path, scenario: str, suite: EvaluationSuiteSpec) -> None:
    evaluator = TrackmaniaEvaluator(
        EvaluatorRuntimeRequest(
            suite,
            _ScenarioFactory(scenario),
            _IdentityPipeline(),
            max_episode_steps=2,
            run_dir=tmp_path,
        )
    )
    metrics = evaluator.evaluate(_EvaluationPolicy())
    trials = json.loads((tmp_path / "evaluation.json").read_text())["trials"]
    assert [trial["trial_index"] for trial in trials] == [0, 1, 2]
    assert all(item["termination_reason"] == scenario for item in trials)
    assert metrics["eval/finish_rate"] == float(scenario == "finished")
    assert all(item["progress_pct"] == 23.0 for item in trials)
    assert metrics["eval/vision_capture_ms"] == 3.0
    assert metrics["eval/vision_pairing_delay_ms"] == 4.0
    assert metrics["eval/vision_pairing_delay_ms_p95_max"] == 4.0
    for item in trials:
        assert item["vision_capture_measurement_count"] == item["steps"]
        assert item["action_latency_ms_p95"] >= 0.0
        if scenario == "finished":
            assert item["finish_time_s"] == 12.345
            assert item["finish_time_source"] == "race_clock"
        else:
            assert item["finish_time_s"] is None
            assert item["finish_time_source"] is None
        if scenario == "telemetry_error":
            assert item["steps"] == 1
            assert "test packet deadline" in item["telemetry_error"]
