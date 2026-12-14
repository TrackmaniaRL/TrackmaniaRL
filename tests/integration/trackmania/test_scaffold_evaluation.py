"""Release contracts for TrackMania scaffold and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from trackmaniarl.core.config.spec import EvaluationMapSpec, EvaluationSuiteSpec, RunSpec
from trackmaniarl.core.contracts import EvaluatorRuntimeRequest, PolicyMode
from trackmaniarl.project.scaffold import create_project
from trackmaniarl.trackmania.evaluation import TrackmaniaEvaluator


class _IdentityPipeline:
    def transform_observation(self, observation: object) -> object:
        return observation


class _EvaluationPolicy:
    def act(self, observation: object, mode: PolicyMode = PolicyMode.ONLINE) -> float:
        del observation
        assert mode is PolicyMode.EVALUATION
        return 0.0


class _SuccessfulEnvironment:
    def reset(self, *, seed: int | None = None) -> tuple[float, dict[str, object]]:
        del seed
        return 0.0, {}

    def step(self, action: object) -> tuple[float, float, bool, bool, dict[str, str | float]]:
        del action
        info: dict[str, str | float] = {
            "termination_reason": "finished",
            "race_time_ms": 12_345.0,
            "controller_apply_ms": 1.5,
            "telemetry_wait_ms": 7.5,
            "control_brake_tap": 1.0,
            "step_race_time_ms": 55.0,
            "telemetry_skipped_frames": 2.0,
        }
        return 1.0, 2.0, True, False, info

    def close(self) -> None:
        pass


class _SuccessfulFactory:
    def create(self, *, seed: int, evaluation_map: object) -> _SuccessfulEnvironment:
        del seed, evaluation_map
        return _SuccessfulEnvironment()


class _CollisionEnvironment:
    def __init__(self) -> None:
        self.steps = 0

    def reset(self, *, seed: int | None = None) -> tuple[float, dict[str, object]]:
        del seed
        self.steps = 0
        return 0.0, {}

    def step(self, action: object) -> tuple[float, float, bool, bool, dict[str, object]]:
        del action
        self.steps += 1
        if self.steps == 1:
            return (
                0.0,
                0.0,
                False,
                False,
                {
                    "termination_reason": "",
                    "collision_detected": True,
                },
            )
        return 0.0, 0.0, True, False, {"termination_reason": "no_progress"}

    def close(self) -> None:
        pass


class _CollisionFactory:
    def create(self, *, seed: int, evaluation_map: object) -> _CollisionEnvironment:
        del seed, evaluation_map
        return _CollisionEnvironment()


class _Geometry:
    def __init__(self, path: Path, expected_map_uid: str) -> None:
        del path, expected_map_uid

    def validate_map(self, path: Path) -> None:
        del path


def _evaluation_suite(tmp_path: Path, trials_per_map: int = 1) -> EvaluationSuiteSpec:
    map_spec = EvaluationMapSpec(
        id="test-map",
        map_path=tmp_path / "test.Map.Gbx",
        geometry_path=tmp_path / "test.geometry.npz",
        expected_map_uid="test-map-uid",
    )
    return EvaluationSuiteSpec(
        name="test", version="1", maps=(map_spec,), trials_per_map=trials_per_map
    )


def _patch_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("trackmaniarl.trackmania.evaluation.evaluator.BoundaryGeometry", _Geometry)


def test_trackmania_template_loads_and_points_to_connect(tmp_path: Path) -> None:
    target = create_project(tmp_path / "agent", "agent", template="trackmania")
    run = RunSpec.from_yaml(target / "run.yaml")
    assert run.evaluation is not None
    with np.load(target / "assets/my-map.geometry.npz", allow_pickle=False) as geometry:
        assert "recorded_count" in geometry.files
    assert not (target / "openplanet").exists()
    readme = (target / "README.md").read_text(encoding="utf-8")
    assert "School Mode" in readme
    assert "TrackmaniaRL Connect" in readme


def _assert_success_metrics(metrics: dict[str, float]) -> None:
    assert metrics["eval/finish_rate"] == 1.0
    assert metrics["eval/reward"] == 2.0
    assert metrics["eval/finish_time_s"] == pytest.approx(12.345)
    assert metrics["eval/controller_apply_ms"] == pytest.approx(1.5)
    assert metrics["eval/telemetry_wait_ms"] == pytest.approx(7.5)
    assert metrics["eval/control_brake_tap_fraction"] == 1.0
    assert metrics["eval/step_race_time_ms_p99"] == 55.0
    assert metrics["eval/step_race_time_ms_max"] == 55.0
    assert metrics["eval/step_race_time_measurement_count"] == 4.0
    assert metrics["eval/step_race_time_expected_measurement_count"] == 4.0
    assert metrics["eval/step_race_time_measurements_valid"] == 1.0
    assert metrics["eval/telemetry_skipped_frames_total"] == 8.0
    assert metrics["eval/telemetry_skipped_frames_mean"] == 2.0
    assert metrics["eval/telemetry_skipped_frames_max"] == 2.0
    assert metrics["eval/telemetry_steps_with_skipped_frames_fraction"] == 1.0


def test_evaluator_reports_all_trials_and_collision_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    _patch_geometry(monkeypatch)
    with subtests.test(outcome="four finishes with timing telemetry"):
        suite = _evaluation_suite(tmp_path, trials_per_map=4)
        request = EvaluatorRuntimeRequest(
            suite, _SuccessfulFactory(), _IdentityPipeline(), run_dir=tmp_path
        )
        metrics = TrackmaniaEvaluator(request).evaluate(_EvaluationPolicy())
        _assert_success_metrics(metrics)
        artifact = json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8"))
        assert [trial["steps"] for trial in artifact["trials"]] == [1, 1, 1, 1]
        counts = [
            trial["telemetry_skipped_frames_measurement_count"] for trial in artifact["trials"]
        ]
        assert counts == [1] * 4
        assert all(
            trial["telemetry_skipped_frames_measurements_valid"] for trial in artifact["trials"]
        )
        events = [
            json.loads(line)
            for line in (tmp_path / "evaluation-timeline.jsonl").read_text().splitlines()
        ]
        assert [event["event"] for event in events] == ["start", "end"] * 4
        assert sum(event["result"] is not None for event in events) == 4
        assert [trial["step_race_time_ms_max"] for trial in artifact["trials"]] == [55.0] * 4
        assert [trial["step_race_time_measurement_count"] for trial in artifact["trials"]] == [
            1
        ] * 4
        assert [trial["step_race_time_measurements_valid"] for trial in artifact["trials"]] == [
            True
        ] * 4

    with subtests.test(outcome="collision followed by no progress"):
        request = EvaluatorRuntimeRequest(
            _evaluation_suite(tmp_path), _CollisionFactory(), _IdentityPipeline()
        )
        metrics = TrackmaniaEvaluator(request).evaluate(_EvaluationPolicy())
        assert metrics["eval/crash_rate"] == 1.0
        assert metrics["eval/collision_signal_episode_fraction"] == 1.0
        # Only the first of two steps has a signal.
        assert metrics["eval/collision_signal_observed_fraction"] == 1.0
        assert metrics["eval/collision_signal_coverage_complete"] == 0.0
