from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from trackmaniarl.evaluation import EvaluationResult, aggregate_results
from trackmaniarl.observability.trackers import WandbTracker


class _FakeRun:
    def __init__(self) -> None:
        self.url = ""
        self.logged: list[dict[str, object]] = []
        self.finished: list[int] = []

    def define_metric(self, name: str, **kwargs: object) -> None:
        pass

    def log(self, values: dict[str, object]) -> None:
        self.logged.append(values)

    def finish(self, *, exit_code: int) -> None:
        self.finished.append(exit_code)


class _FailingRun(_FakeRun):
    def log(self, values: dict[str, object]) -> None:
        del values
        raise RuntimeError("remote unavailable")


class _FakeWandb:
    class Settings:
        def __init__(self, **kwargs: object) -> None:
            pass

    def __init__(self, run: _FakeRun) -> None:
        self.run = run

    def init(self, **kwargs: object) -> _FakeRun:
        return self.run


def _install_wandb(monkeypatch: pytest.MonkeyPatch, run: _FakeRun) -> None:
    monkeypatch.setitem(sys.modules, "wandb", _FakeWandb(run))


def _metric_event(run: _FakeRun, metric: str) -> dict[str, object]:
    return next(item for item in run.logged if metric in item)


def test_wandb_tracker_maps_training_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = _FakeRun()
    _install_wandb(monkeypatch, run)
    tracker = WandbTracker("project", run_dir=str(tmp_path))
    tracker.log(
        "distributed/ingest",
        {"actor_id": "actor-a", "transitions": 512, "policy_lag_updates": 4},
        step=7,
    )
    tracker.log("actor/heartbeat", {"actor_id": "actor-a", "spool_bytes": 128}, step=7)
    tracker.log(
        "train/update",
        {
            "loss/total": 1.25,
            "debug/action_batch_entropy": 0.8,
            "debug/initialized_exact_tensors": 99,
            "replay/expert_demo_target_fraction": 0.2,
            "health/wal_pending_rows": 3,
        },
        step=7,
    )
    tracker.log("train/progress_bin", {"00_05/action_count": 100}, step=7)
    tracker.log("train/episode", {"index": 1, "return": 3.0, "reward/time": -1.5}, step=7)
    tracker.log(
        "train/episode",
        {
            "index": 2,
            "return": 4.0,
            "accepted_transitions_at_ingest": 531,
            "finish_rate_last_100": 0.5,
            "finish_rate_window_episodes": 2,
            "control/pedal_coverage": 1.0,
            "control/pedal_overlap_gt_025_fraction": 0.125,
        },
        step=7,
    )
    tracker.log(
        "distributed/wal_recovery", {"recovered_transitions": 2, "total_transitions": 533}, step=7
    )
    tracker.close()

    assert run.finished == [0]
    update = _metric_event(run, "learner/loss_total")
    assert update["trainer/update"] == 7
    assert update["env/transitions"] == 512
    assert update["pipeline/policy_lag_updates"] == 4.0
    assert update["health/spool_bytes"] == 128
    assert update["health/wal_pending_rows"] == 3
    assert update["learner/action_batch_entropy"] == 0.8
    assert update["replay/expert_demo_target_fraction"] == 0.2
    assert "learner/initialized_exact_tensors" not in update
    assert not any("progress_bin" in key for item in run.logged for key in item)
    episodes = [item for item in run.logged if "episode/return" in item]
    assert [item["env/episode"] for item in episodes] == [1, 2]
    assert episodes[0]["episode/reward_time"] == -1.5
    assert episodes[1]["env/transitions"] == 531
    assert episodes[1]["episode/finish_rate_last_100"] == 0.5
    assert episodes[1]["episode/control_pedal_overlap_gt_025_fraction"] == 0.125
    recovery = _metric_event(run, "health/wal_recoveries")
    assert recovery["env/transitions"] == 533


def _finished_evaluation() -> EvaluationResult:
    return EvaluationResult(
        True,
        35.0,
        False,
        4.0,
        1.0,
        50.0,
        steps=2,
        finish_time_source="race_clock",
        controller_apply_ms=2.25,
        telemetry_wait_ms=49.0,
        control_brake_tap_fraction=0.5,
        step_race_time_ms_p99=52.0,
        step_race_time_ms_max=60.0,
        step_race_time_measurement_count=2,
        step_race_time_measurements_valid=True,
        telemetry_skipped_frames_total=3,
    )


def test_wandb_tracker_maps_evaluation_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = _FakeRun()
    _install_wandb(monkeypatch, run)
    tracker = WandbTracker("project", run_dir=str(tmp_path))
    summary = {
        "finish_rate": 0.75,
        "trials": 4,
        "control_gas_fraction_mean": 0.8,
        "control_pedal_coverage_mean": 1.0,
        "control_pedal_overlap_gt_025_fraction_mean": 0.25,
        "eval/issued_pedal_overlap_gt_025_fraction": 0.125,
        "eval/collision_signal_observed_fraction": 0.5,
        "eval/collision_signal_episode_fraction": 1.0,
        "eval/crash_terminal_rate": 0.0,
        "step_race_time_ms_max": 75.0,
        "step_race_time_measurement_count": 40.0,
        "step_race_time_expected_measurement_count": 40.0,
        "step_race_time_measurements_valid": 1.0,
        "telemetry_skipped_frames_total": 6.0,
    }
    unfinished = EvaluationResult(False, None, True, 2.0, 3.0, 25.0, steps=1)
    tracker.log("eval/summary", summary, step=7)
    tracker.log("eval/suite", aggregate_results([_finished_evaluation(), unfinished]), step=8)

    tracker.close()

    evaluation = _metric_event(run, "evaluation/finish_rate")
    assert evaluation["eval/batch"] == 1
    assert evaluation["evaluation/finish_rate"] == 0.75
    assert evaluation["evaluation/collision_signal_observed_fraction"] == 0.5
    assert evaluation["evaluation/collision_signal_episode_fraction"] == 1.0
    assert evaluation["evaluation/crash_terminal_rate"] == 0.0
    assert evaluation["evaluation/control_pedal_overlap_gt_025_fraction_mean"] == 0.25
    assert evaluation["evaluation/issued_pedal_overlap_gt_025_fraction"] == 0.125
    assert evaluation["evaluation/step_race_time_measurements_valid"] == 1.0
    suite = next(item for item in run.logged if item.get("eval/batch") == 2)
    assert suite["evaluation/finish_rate"] == 0.5
    assert suite["evaluation/finish_time_median_s"] == 35.0
    assert suite["evaluation/reward"] == 3.0
    assert suite["evaluation/crash_rate"] == 0.5
    assert suite["evaluation/telemetry_wait_ms"] == pytest.approx(98 / 3)
    assert suite["evaluation/step_race_time_measurement_count"] == 2.0
    assert suite["evaluation/step_race_time_expected_measurement_count"] == 3.0
    assert suite["evaluation/step_race_time_measurements_valid"] == 0.0
    assert suite["evaluation/telemetry_skipped_frames_total"] == 3.0


def test_wandb_tracker_ignores_parent_dotenv_with_and_without_an_explicit_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, subtests: pytest.Subtests
) -> None:
    cwd = tmp_path / "work" / "child"
    cwd.mkdir(parents=True)
    run_dir = tmp_path / "runs" / "child"
    run_dir.mkdir(parents=True)
    monkeypatch.chdir(cwd)
    for parent in (cwd.parent, run_dir.parent):
        (parent / ".env").write_text("WANDB_API_KEY=unexpected-value\n", encoding="utf-8")
    for explicit_key in (None, "explicit-value"):
        with subtests.test(explicit=explicit_key is not None), monkeypatch.context() as context:
            if explicit_key is None:
                context.delenv("WANDB_API_KEY", raising=False)
            else:
                context.setenv("WANDB_API_KEY", explicit_key)
            _install_wandb(context, _FakeRun())
            tracker = WandbTracker("project", run_dir=str(run_dir))
            tracker.close()
            assert os.environ.get("WANDB_API_KEY") == explicit_key


def test_wandb_tracker_marks_remote_worker_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = _FailingRun()
    _install_wandb(monkeypatch, run)
    tracker = WandbTracker("project", run_dir=str(tmp_path))

    tracker.log("train/update", {"loss/total": 1.0}, step=1)
    tracker.close()

    assert run.finished == [1]


def test_wandb_keeps_actual_step_counts_and_masked_accuracy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = _FakeRun()
    _install_wandb(monkeypatch, run)
    tracker = WandbTracker("project", run_dir=str(tmp_path))
    tracker.log("train/update", {"actor_updates": 0, "critic_updates": 3}, step=3)
    tracker.log(
        "train/update",
        {"actor_updates": 1, "critic_updates": 3, "loss/actor_per_update": -0.75},
        step=6,
    )
    tracker.log(
        "bc/validation", {"masked_accuracy": 0.75, "masked_accuracy_by_lap": {"private": 0.75}}
    )
    tracker.log("train/no_updates", {"transitions": 4}, step=0)
    tracker.close()
    first, second = [entry for entry in run.logged if "learner/critic_updates" in entry]
    assert first["learner/actor_updates"] == 0
    assert "learner/loss_actor_per_update" not in first
    assert second["learner/critic_updates"] == 3
    assert second["learner/actor_updates"] == 1
    assert second["learner/loss_actor_per_update"] == -0.75
    accuracy = "imitation_validation/masked_accuracy"
    assert _metric_event(run, accuracy)[accuracy] == 0.75
    assert "private" not in str(run.logged)
    assert _metric_event(run, "health/zero_update_runs")["env/transitions"] == 4
