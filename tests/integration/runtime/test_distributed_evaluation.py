from __future__ import annotations

from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import pytest

from tests.integration.runtime.distributed_evaluation_support import (
    _evaluation_coordinator,
    _EvaluationIngestor,
    _failed_evaluation,
    _finished_evaluation,
)
from tests.integration.runtime.distributed_runtime_support import _Logger, _Pipeline, _Policy
from trackmaniarl.distributed.actor.evaluation import EvaluationPlan, _evaluation_trials
from trackmaniarl.distributed.actor.metrics import summarize_episode
from trackmaniarl.distributed.coordinator.checkpoint import EvaluationCheckpointKind
from trackmaniarl.distributed.coordinator.service import Coordinator
from trackmaniarl.distributed.coordinator.support import _Counters


def test_ingest_aggregates_evaluation_batches_and_checkpoints_best(tmp_path: Path) -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    checkpoints: list[EvaluationCheckpointKind] = []
    ingestor = _EvaluationIngestor(_evaluation_coordinator(tmp_path, events, checkpoints))
    ingestor.ingest([_finished_evaluation(52.0), _failed_evaluation()])
    ingestor.ingest([_failed_evaluation(), _failed_evaluation()])
    ingestor.ingest([_finished_evaluation(50.0), _finished_evaluation(46.0)])

    summaries = [payload for event, payload in events if event == "eval/summary"]
    _assert_evaluation_outcomes(summaries)
    _assert_evaluation_observability(summaries[0])
    _assert_best_evaluation(events, checkpoints)


def _assert_evaluation_outcomes(summaries: list[dict[str, Any]]) -> None:
    assert [item["finish_rate"] for item in summaries] == [0.5, 0.0, 1.0]
    assert summaries[0]["finish_time_mean_s"] == pytest.approx(52.0)
    assert summaries[0]["policy_version"] == 41.0
    assert summaries[0]["q_margin_start_mean"] == pytest.approx(0.5)
    assert summaries[1]["finish_time_mean_s"] is None
    assert summaries[1]["finish_time_median_s"] is None
    assert summaries[1]["finish_time_best_s"] is None
    assert summaries[2]["finish_time_median_s"] == pytest.approx(48.0)
    assert summaries[2]["finish_time_best_s"] == pytest.approx(46.0)
    assert summaries[2]["sub_40_rate"] == 0.0


def _assert_evaluation_observability(summary: dict[str, Any]) -> None:
    assert summary["control_gas_fraction_mean"] == pytest.approx(0.75)
    assert summary["control_brake_fraction_mean"] == pytest.approx(0.2)
    assert summary["control_brake_tap_fraction_mean"] == pytest.approx(0.1)
    assert summary["control_steer_abs_mean"] == pytest.approx(0.6)
    assert summary["action_latency_ms"] == pytest.approx(2.5)
    assert summary["controller_apply_ms"] == pytest.approx(3.5)
    assert summary["telemetry_wait_ms"] == pytest.approx(6.5)
    assert summary["step_race_time_ms_p99"] == 58.0
    assert summary["step_race_time_ms_max"] == 75.0
    assert summary["step_race_time_measurement_count"] == 40.0
    assert summary["step_race_time_expected_measurement_count"] == 40.0
    assert summary["step_race_time_measurements_valid"] == 1.0
    assert summary["telemetry_skipped_frames_total"] == 5.0
    assert summary["telemetry_skipped_frames_mean"] == pytest.approx(0.125)
    assert summary["telemetry_skipped_frames_max"] == 3.0
    assert summary["telemetry_steps_with_skipped_frames_fraction"] == pytest.approx(0.125)
    assert summary["progress_bin/90_100/action_count"] == 4.0
    assert summary["progress_bin/90_100/action_histogram_entropy_normalized"] == 0.5
    assert summary["progress_bin/90_100/q_margin_mean"] == 1.5


def _assert_best_evaluation(
    events: list[tuple[str, dict[str, Any]]], checkpoints: list[EvaluationCheckpointKind]
) -> None:
    progress = [payload for event, payload in events if event == "eval/progress_bin"]
    assert progress[0]["90_100/q_max_mean"] == 3.0
    assert checkpoints == [
        EvaluationCheckpointKind.FASTEST,
        EvaluationCheckpointKind.RELIABLE,
        EvaluationCheckpointKind.FASTEST,
    ]
    best = [payload for event, payload in events if event == "eval/best_checkpoint"]
    assert [item["finish_rate"] for item in best] == [1.0]
    assert best[0]["finish_time_median_s"] == pytest.approx(48.0)
    fastest = [payload for event, payload in events if event == "eval/fastest_checkpoint"]
    assert [item["finish_time_best_s"] for item in fastest] == [52.0, 46.0]
    assert [item["shared_with_reliable"] for item in fastest] == [0.0, 0.0]


def test_evaluation_stop_requires_consecutive_successful_batches() -> None:
    coordinator = _evaluation_stop_coordinator()

    def observe(rate: float, median: float) -> None:
        coordinator._record_evaluation_stop(
            {
                "finish_rate": rate,
                "finish_time_median_s": median,
                "race_clock_complete": 1.0,
            }
        )

    observe(0.2, 58.0)
    observe(0.9, 35.9)
    observe(0.8, 35.0)
    assert coordinator._evaluation_stop_reason is None
    observe(0.9, 36.0)
    coordinator._record_evaluation_stop({"finish_rate": 1.0, "finish_time_median_s": 0.001})
    assert coordinator._evaluation_stop_reason is None
    observe(0.9, 36.0)
    observe(1.0, 35.8)
    assert coordinator._evaluation_stop_reason is not None
    assert "evaluation target passed 2 consecutive times" in coordinator._evaluation_stop_reason


def test_missing_clock_preserves_finish_rate_without_promoting_policy(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    checkpoints: list[EvaluationCheckpointKind] = []
    ingestor = _EvaluationIngestor(_evaluation_coordinator(tmp_path, events, checkpoints))
    for source in ("elapsed_fallback", None):
        with subtests.test(clock_source=source):
            result = {**_finished_evaluation(0.001), "finish_time_source": source}
            before = len(events)
            ingestor.ingest([result, result])
            summary = next(payload for event, payload in events[before:] if event == "eval/summary")
            assert summary["finish_rate"] == 1
            assert summary["race_clock_finishes"] == 0
            assert summary["finish_time_mean_s"] is None
            assert summary["sub_40_rate"] == 0
            assert checkpoints == []
    ingestor.coordinator.run.spec.evaluation.trials_per_map = 30
    for failure_at in (0, 1, 17):
        with subtests.test(failure_at=failure_at):
            before = len(events)
            ingestor.ingest(_interrupted_trials(failure_at))
            summary = next(payload for event, payload in events[before:] if event == "eval/summary")
            assert summary["planned_trials"] == 30
            assert summary["started_trials"] == failure_at
            assert summary["not_started_trials"] == 30 - failure_at
            assert summary["interrupted_trials"] == int(failure_at > 0)
            valid = max(0, failure_at - 1)
            assert summary["environment_availability"] == valid / 30
            assert summary["finish_rate"] == valid / 30
            assert summary["finish_rate_valid"] == (1.0 if valid else None)
            assert summary["plan_complete"] == 0
            assert checkpoints == []
    ingestor.coordinator.run.spec.evaluation.trials_per_map = 2
    ingestor.ingest([_finished_evaluation(35.0), _finished_evaluation(36.0)])
    assert checkpoints == [EvaluationCheckpointKind.RELIABLE, EvaluationCheckpointKind.FASTEST]


def _interrupted_trials(failure_at: int) -> list[dict[str, Any]]:
    calls = 0

    def failure(_: object) -> dict[str, Any]:
        return summarize_episode(
            0.0, {"termination_reason": "telemetry_error", "policy_version": 41}, 0
        )

    def evaluate(request: object) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == failure_at:
            return failure(request)
        return {**_finished_evaluation(35.0), "termination": "finished"}

    runtime = SimpleNamespace(
        stop=Event(),
        _evaluation_index=0,
        _reset_environment=lambda _: 1 if failure_at else None,
        _evaluate_episode=evaluate,
        _evaluation_telemetry_failure=failure,
    )
    plan = EvaluationPlan(runtime, object(), _Pipeline(), _Policy(1), 41)
    rows = _evaluation_trials(plan, 30)
    assert calls == failure_at
    assert sum(
        row["termination"] == "telemetry_error" for row in rows if "termination" in row
    ) == int(failure_at > 0)
    return rows


def test_failure_progress_reports_only_measured_attempts(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    with subtests.test(measurements="peak and final"):
        _assert_peak_and_final_progress(tmp_path)
    with subtests.test(measurements="missing or technical"):
        _assert_failure_progress_exclusions()


def _assert_peak_and_final_progress(tmp_path: Path) -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    ingestor = _EvaluationIngestor(_evaluation_coordinator(tmp_path, events, []))
    first = {
        **_failed_evaluation(),
        "progress_pct": 0.1,
        "peak_progress_pct": 0.5,
        "start/reached_one_pct": 0,
    }
    second = {
        **_failed_evaluation(),
        "progress_pct": 2,
        "peak_progress_pct": 12.5,
        "start/reached_one_pct": 1,
        "start/first_progress_s": 0.1,
    }
    first["control/pedal_overlap_gt_025_fraction"] = 0.25
    first["control/pedal_coverage"] = 0.5
    second["control/pedal_coverage"] = 0.0
    second.pop("control/gas_fraction")
    ingestor.ingest([first, second])
    summary = next(payload for event, payload in events if event == "eval/summary")
    assert summary["control_pedal_overlap_gt_025_fraction_mean"] == 0.25
    assert summary["control_pedal_coverage_mean"] == 0.25
    assert summary["control_gas_fraction_mean"] == 0.75
    assert summary["failure_progress_median_pct"] == pytest.approx(1.05)
    assert summary["peak_progress_median_pct"] == pytest.approx(6.5)
    assert summary["peak_progress_p90_pct"] == pytest.approx(11.3)
    assert summary["start_reached_one_pct_rate"] == 0.5
    assert summary["first_progress_median_s"] == 0.1
    assert summary["first_progress_timed_trials"] == 1


def _evaluation_stop_coordinator() -> Coordinator:
    coordinator = object.__new__(Coordinator)
    training = SimpleNamespace(
        evaluation_stop_min_finish_rate=0.9,
        evaluation_stop_median_s=36.0,
        evaluation_stop_consecutive_batches=2,
    )
    coordinator.run = SimpleNamespace(spec=SimpleNamespace(training=training), logger=_Logger())
    coordinator.counters = _Counters(updates=10)
    coordinator._consecutive_evaluation_passes = 0
    coordinator._evaluation_stop_reason = None
    return coordinator


def _assert_failure_progress_exclusions() -> None:
    from trackmaniarl.distributed.coordinator.evaluation.assignments import _evaluation_batch_stats
    from trackmaniarl.observability.wandb_metrics import _evaluation_metrics

    dnf = {**_failed_evaluation(), "termination": "off_track", "progress_pct": 80.0}
    missing = dnf.copy()
    del missing["progress_pct"]
    rows = [
        {**dnf, "termination": "telemetry_error", "progress_pct": 20.0},
        *[{**dnf, "termination": "not_started", "progress_pct": 0.0}] * 28,
    ]
    summary = _evaluation_batch_stats([dnf, *rows], ())
    assert summary["failure_progress_trials"] == 1
    assert summary["failure_progress_mean_pct"] == 80
    assert _evaluation_metrics(summary)["evaluation/failure_progress_trials"] == 1
    for empty in (rows, [missing], [_finished_evaluation(35.0)]):
        summary = _evaluation_batch_stats(empty, ())
        assert summary["failure_progress_trials"] == 0
        assert summary["failure_progress_mean_pct"] is None
        assert summary["failure_progress_median_pct"] is None
        assert summary["failure_progress_best_pct"] is None
