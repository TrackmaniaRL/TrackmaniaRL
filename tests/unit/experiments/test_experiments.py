"""Tests for deterministic evaluation and autonomous-strategy fallbacks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from trackmaniarl.evaluation import (
    EvaluationResult,
    aggregate_results,
)
from trackmaniarl.experiments.orchestration import (
    FallbackStrategy,
    GridStrategy,
    Proposal,
    StudySpec,
)


class FailingStrategy:
    def propose(self, study: StudySpec, history: list[Mapping[str, Any]]) -> Proposal:
        del study, history
        raise RuntimeError("provider unavailable")


def _finished_result() -> EvaluationResult:
    return EvaluationResult(
        True, 10.0, False, 5.0, 1.0, 60.0, finish_time_source="race_clock", **_finished_timing()
    )


def _finished_timing() -> dict[str, float | int | bool]:
    return {
        "steps": 2,
        "controller_apply_ms": 2.0,
        "telemetry_wait_ms": 8.0,
        "control_brake_tap_fraction": 0.5,
        "step_race_time_ms_p99": 50.0,
        "step_race_time_ms_max": 60.0,
        "step_race_time_measurement_count": 2,
        "step_race_time_measurements_valid": True,
        "telemetry_skipped_frames_total": 3,
        "telemetry_skipped_frames_max": 2,
        "telemetry_skipped_frames_measurement_count": 2,
        "telemetry_skipped_frames_measurements_valid": True,
        "telemetry_steps_with_skipped_frames_fraction": 0.5,
    }


def _failed_result() -> EvaluationResult:
    return EvaluationResult(
        False,
        None,
        True,
        1.0,
        3.0,
        30.0,
        steps=1,
        controller_apply_ms=5.0,
        telemetry_wait_ms=11.0,
        control_brake_tap_fraction=1.0,
        step_race_time_ms_p99=55.0,
        step_race_time_ms_max=55.0,
        step_race_time_measurement_count=1,
        step_race_time_measurements_valid=True,
        telemetry_skipped_frames_total=0,
        telemetry_skipped_frames_measurement_count=1,
        telemetry_skipped_frames_measurements_valid=True,
    )


def _evaluation_metrics() -> dict[str, float]:
    return aggregate_results([_finished_result(), _failed_result()])


def test_evaluation_suite_aggregates_timing_and_telemetry() -> None:
    metrics = _evaluation_metrics()
    assert metrics["eval/finish_rate"] == 0.5
    assert metrics["eval/finish_time_s"] == 10.0
    assert metrics["eval/action_latency_ms"] == 5 / 3
    assert metrics["eval/controller_apply_ms"] == 3.0
    assert metrics["eval/telemetry_wait_ms"] == 9.0
    assert metrics["eval/control_brake_tap_fraction"] == 2 / 3
    assert metrics["eval/step_race_time_ms_p99"] == 55.0
    assert metrics["eval/step_race_time_ms_max"] == 60.0
    assert metrics["eval/step_race_time_measurement_count"] == 3.0
    assert metrics["eval/step_race_time_expected_measurement_count"] == 3.0
    assert metrics["eval/step_race_time_measurements_valid"] == 1.0
    assert metrics["eval/telemetry_skipped_frames_total"] == 3.0
    assert metrics["eval/telemetry_skipped_frames_mean"] == 1.0
    assert metrics["eval/telemetry_skipped_frames_max"] == 2.0
    assert metrics["eval/telemetry_skipped_frames_measurement_count"] == 3.0
    assert metrics["eval/telemetry_skipped_frames_expected_measurement_count"] == 3.0
    assert metrics["eval/telemetry_skipped_frames_measurements_valid"] == 1.0
    assert metrics["eval/telemetry_steps_with_skipped_frames_fraction"] == 1 / 3


def test_provider_failure_falls_back_to_a_valid_grid_proposal() -> None:
    study = StudySpec(
        name="fallback",
        max_trials=2,
        evaluation_suite="smoke",
        search_space={"algorithm.lr": [0.001, 0.01]},
    )
    proposal = FallbackStrategy(FailingStrategy(), GridStrategy()).propose(study, [])
    assert isinstance(proposal, Proposal)
    assert proposal.source == "grid"
    assert proposal.patch == {"algorithm.lr": 0.001}
