from __future__ import annotations

import pytest

from trackmaniarl.evaluation import EvaluationResult, aggregate_results
from trackmaniarl.trackmania.evaluation.evaluator import TrackmaniaEvaluator, _EpisodeState
from trackmaniarl.trackmania.evaluation.observability import EvaluationObservability


def _result() -> EvaluationResult:
    return EvaluationResult(False, None, False, 0.0, 0.0, 0.0)


def test_camera_missing_measurements_are_not_counted_as_zero_and_tails_are_per_episode() -> None:
    observability = EvaluationObservability()
    for index in range(20):
        info = {"vision/capture_ms": 2.0, "vision/pairing_delay_ms": 3.0}
        if index == 19:
            info = {"vision/capture_ms": float("nan"), "vision/pairing_delay_ms": -1.0}
        observability.record(info, float(index + 1))
    camera = observability.annotated_result(_result(), step_count=20)
    assert camera.vision_capture_measurement_count == 19
    assert camera.vision_capture_ms == 2.0
    assert camera.vision_pairing_measurement_count == 19
    assert camera.vision_pairing_delay_ms == 3.0
    assert camera.action_latency_ms_p95 == 19.0
    metrics = aggregate_results([camera, _result()])
    assert metrics["eval/finish_rate"] == 0.0
    assert metrics["eval/race_clock_finishes"] == 0
    for field in ("best_finish_time_s", "median_finish_time_s", "finish_time_s"):
        assert f"eval/{field}" not in metrics
    assert metrics["eval/vision_capture_measurement_count"] == 19.0
    assert metrics["eval/vision_capture_ms"] == 2.0
    assert metrics["eval/vision_pairing_delay_ms"] == 3.0
    assert metrics["eval/action_latency_ms_p95_max"] == 19.0

    pedals = EvaluationObservability()
    for _ in range(3000):
        pedals.record({"control/issued_command": [0.8, 0.4905, 0.0]}, 1.0)
    episode = pedals.annotated_result(_result(), step_count=3000)
    assert episode.issued_pedal_overlap_gt_025_fraction == 1
    assert episode.issued_brake_mean is not None
    assert abs(episode.issued_brake_mean - 0.4905) < 1e-10
    other = EvaluationObservability()
    for brake in (0.25, -1.0, float("nan")):
        other.record({"control/issued_command": [0.8, brake, 0.0]}, 1.0)
    metrics = aggregate_results([episode, other.annotated_result(_result(), step_count=3)])
    assert metrics["eval/issued_pedal_overlap_gt_025_fraction"] == 3000 / 3002
    assert metrics["eval/issued_pedal_coverage"] == 3002 / 3003


def test_collision_signal_coverage_is_independent_of_termination(subtests: pytest.Subtests) -> None:
    with subtests.test(outcome="finish after collision"):
        state = _EpisodeState(steps=1)
        TrackmaniaEvaluator._record_outcome(
            state, {"collision": True, "race_time_ms": 500, "progress_pct": 12}
        )
        state.steps = 2
        TrackmaniaEvaluator._record_outcome(
            state, {"collision": False, "termination_reason": "finished", "race_time_ms": 1000}
        )
        assert state.finished
        assert state.crashed
        assert state.collision_signal_observed_steps == 2
        assert state.collision_signal_positive_steps == 1
        assert state.collision_signal_first_step == 1
        assert state.collision_signal_first_race_time_s == 0.5
        assert state.collision_signal_first_progress_pct == 12
        assert state.crash_terminal_reason is None

    with subtests.test(outcome="off track without a signal"):
        state = _EpisodeState(steps=1)
        TrackmaniaEvaluator._record_outcome(state, {"termination_reason": "off_track"})
        assert state.crashed
        assert state.crash_terminal_reason == "off_track"
        assert state.collision_signal_observed_steps == 0
        result = EvaluationResult(
            False, None, True, 0.0, 0.0, 0.0, steps=1, crash_terminal_reason="off_track"
        )
        metrics = aggregate_results([result])
        assert metrics["eval/crash_rate"] == 1
        assert metrics["eval/collision_signal_observed_fraction"] == 0
        assert metrics["eval/collision_signal_coverage_complete"] == 0
        assert metrics["eval/crash_terminal_rate"] == 1
