from __future__ import annotations

from pathlib import Path
from statistics import fmean
from typing import Any

import pytest

from trackmaniarl.commands.evaluation import _apply_benchmark_gate, _checked_artifact_trials
from trackmaniarl.core.config.spec import EvaluationMapSpec, EvaluationSuiteSpec


def _suite(
    target_mean_s: float | None, max_step_race_time_ms: float | None = None
) -> EvaluationSuiteSpec:
    evaluation_map = EvaluationMapSpec(
        id="test-map",
        map_path=Path("test.Map.Gbx"),
        geometry_path=Path("test-geometry.npz"),
        expected_map_uid="test-map-uid",
    )
    return EvaluationSuiteSpec(
        name="test-suite",
        version="1",
        maps=(evaluation_map,),
        trials_per_map=10,
        target_median_s=40.0,
        target_mean_s=target_mean_s,
        max_step_race_time_ms=max_step_race_time_ms,
        min_finish_rate=1.0,
    )


def _finished_trials(times: list[float]) -> list[dict[str, Any]]:
    return [
        {
            "finished": True,
            "finish_time_s": finish_time_s,
            "finish_time_source": "race_clock",
            "telemetry_error": None,
            "controller_error": None,
            "steps": 1,
            "step_race_time_ms_max": 50.0,
            "step_race_time_measurement_count": 1,
            "step_race_time_measurements_valid": True,
            "telemetry_skipped_frames_total": 0,
            "telemetry_skipped_frames_measurement_count": 1,
            "telemetry_skipped_frames_measurements_valid": True,
        }
        for finish_time_s in times
    ]


def _metrics(times: list[float]) -> dict[str, float]:
    ordered = sorted(times)
    midpoint = len(ordered) // 2
    median_s = (ordered[midpoint - 1] + ordered[midpoint]) / 2.0
    return {
        "eval/finish_time_s": fmean(times),
        "eval/median_finish_time_s": median_s,
    }


def test_optional_mean_gate_is_strict() -> None:
    times = [37.0] * 10
    with pytest.raises(RuntimeError, match=r"mean completed time <37\.0s"):
        _apply_benchmark_gate(_finished_trials(times), _metrics(times), _suite(37.0))


def test_runtime_and_telemetry_gates_require_complete_measurements(
    subtests: pytest.Subtests,
) -> None:
    times = [36.6] * 10
    metrics = _metrics(times)
    runtime = _suite(None, 100.0)
    telemetry = _suite(None).model_copy(update={"reject_telemetry_skips": True})
    _check_trial_coverage(runtime)
    for gate, suite in (("runtime", runtime), ("telemetry", telemetry)):
        with subtests.test(valid=gate):
            _apply_benchmark_gate(_finished_trials(times), metrics, suite)

    step_error = r"maximum race-clock step <=100\.0ms"
    for suite, field, invalid, error in (
        (runtime, "step_race_time_measurement_count", 0, step_error),
        (runtime, "step_race_time_measurements_valid", False, step_error),
        (telemetry, "telemetry_skipped_frames_total", 1, "zero skipped telemetry frames"),
        (telemetry, "telemetry_skipped_frames_measurement_count", None, "complete measurements"),
    ):
        with subtests.test(field=field):
            trials = _finished_trials(times)
            if invalid is None:
                trials[0].pop(field)
            else:
                trials[3][field] = invalid
            with pytest.raises(RuntimeError, match=error):
                _apply_benchmark_gate(trials, metrics, suite)


def test_elapsed_fallback_is_diagnostic_only() -> None:
    trials = _finished_trials([0.001] * 10)
    trials[-1]["finish_time_source"] = "elapsed_fallback"
    with pytest.raises(RuntimeError, match="race_clock"):
        _apply_benchmark_gate(trials, _metrics([0.001] * 10), _suite(1.0))
    gate = _suite(None).model_copy(update={"target_median_s": None})
    _apply_benchmark_gate(trials, _metrics([0.001] * 10), gate)

    exact = _suite(None).model_copy(update={"trials_per_map": 25, "min_finish_rate": 0.56})
    dnf = dict(trials[0], finished=False, finish_time_s=None, finish_time_source=None)
    _apply_benchmark_gate(_finished_trials([30.0] * 14) + [dnf] * 11, {}, exact)
    with pytest.raises(RuntimeError):
        _apply_benchmark_gate(_finished_trials([30.0] * 13) + [dnf] * 12, {}, exact)
    with pytest.raises(RuntimeError):
        _apply_benchmark_gate([dnf] * 25, {}, exact.model_copy(update={"min_finish_rate": 0.0}))


def _check_trial_coverage(suite: EvaluationSuiteSpec) -> None:
    trials = [
        dict(trial, map_id="test-map", map_uid="test-map-uid", trial_index=i)
        for i, trial in enumerate(_finished_trials([35.0] * 10))
    ]
    artifact = {"checkpoint": "best.pt", "trials": trials}
    assert _checked_artifact_trials(artifact, suite, Path("best.pt")) == trials
    for metadata in ({"status": "cancelled"}, {"expected_trials": 11}):
        with pytest.raises(RuntimeError, match="benchmark artifact"):
            _checked_artifact_trials({**artifact, **metadata}, suite, Path("best.pt"))
    for changes in (
        {"trial_index": 1},
        {"trial_index": False},
        {"finished": "false"},
        {"map_uid": "wrong"},
    ):
        rows = [dict(trials[0], **changes), *trials[1:]]
        with pytest.raises(RuntimeError, match="benchmark artifact"):
            _checked_artifact_trials({**artifact, "trials": rows}, suite, Path("best.pt"))
    with pytest.raises(RuntimeError, match="exactly 10"):
        _checked_artifact_trials({**artifact, "trials": trials[:1]}, suite, Path("best.pt"))
    with pytest.raises(RuntimeError, match="checkpoint"):
        _checked_artifact_trials(artifact, suite, Path("other.pt"))
