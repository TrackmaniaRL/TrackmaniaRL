from trackmaniarl.experiments.evaluation import EvaluationResult, aggregate_results
from trackmaniarl.trackmania.evaluation import TrackmaniaEvaluator, _EpisodeState


def test_collision_signal_and_finish_are_independent() -> None:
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


def test_missing_signal_is_not_reported_as_observed_and_terminal_is_separate() -> None:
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
