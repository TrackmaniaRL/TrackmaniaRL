"""Release contracts for trajectory reward."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
import pytest

from trackmaniarl.trackmania.reward import TrajectoryReward
from trackmaniarl.trackmania.reward.config import RewardConfig
from trackmaniarl.trackmania.reward.types import TransitionInput

_ORIGIN = np.zeros(3, dtype=np.float32)


class _FinishState(Enum):
    RUNNING = auto()
    FINISHED = auto()


class _Outcome(Enum):
    FINISH = auto()
    FAILURE = auto()


@dataclass(frozen=True, slots=True)
class _RolloutSpec:
    progress: float
    duration_s: float
    outcome: _Outcome


def _trajectory(length: int) -> np.ndarray:
    return np.stack(
        (
            np.arange(length, dtype=np.float32),
            np.zeros(length, dtype=np.float32),
            np.zeros(length, dtype=np.float32),
        ),
        axis=1,
    )


def _stationary_transition(
    position: np.ndarray, race_time_ms: float, state: _FinishState = _FinishState.RUNNING
) -> TransitionInput:
    return TransitionInput(
        position, state is _FinishState.FINISHED, _ORIGIN, race_time_ms, False, None
    )


def test_off_track_transition_cannot_collect_progress() -> None:
    trajectory = _trajectory(101)
    config = RewardConfig(
        crash_distance=10.0,
        limit_progress_by_kinematics=False,
        terminal_failure_penalty=0.0,
        time_penalty_per_second=0.0,
        potential_progress_weight=0.0,
    )
    reward = TrajectoryReward(trajectory, config)
    reward.reset(_ORIGIN, velocity=_ORIGIN, race_time_ms=0.0)
    result = reward.step(_stationary_transition(np.array([50, 20, 0]), 50.0))
    assert result.reason == "off_track"
    assert result.progress_reward == 0.0
    assert result.potential_progress == 0.0
    assert reward.progress_m == 0.0
    _check_folded_track_and_teleport(trajectory)
    _check_reused_telemetry(trajectory)


def _check_folded_track_and_teleport(trajectory: np.ndarray) -> None:
    folded = np.vstack((trajectory, trajectory[::-1] + np.array([0.0, 0.0, 1.0])))
    reward = TrajectoryReward(folded)
    reward.reset(folded[0], race_time_ms=0)
    for step in range(1, 57):
        point = folded[-1] if step % 2 else folded[0]
        result = reward.step(_stationary_transition(point, 50.0 * step))
        assert result.accepted_progress_delta_m == result.progress_reward == 0
    result = reward.step(_stationary_transition(folded[100], 2850.0))
    assert result.progress_reward == reward.progress_m == 0
    reward.reset(folded[0], race_time_ms=0)
    for step, point in enumerate(folded[1:], 1):
        reward.step(_stationary_transition(point, 50.0 * step))
        assert reward.progress_m == pytest.approx(step)


def _check_reused_telemetry(trajectory: np.ndarray) -> None:
    reward = TrajectoryReward(trajectory)
    position = trajectory[0].copy()
    reward.reset(position, race_time_ms=0)
    with pytest.raises(ValueError, match="position"):
        reward.step(_stationary_transition(np.full(3, np.nan), 50.0))
    for step in range(1, 10):
        position[:] = trajectory[step]
        reward.step(_stationary_transition(position, 50.0 * step))
        assert reward.progress_m == pytest.approx(step)


def _task_aligned_reward(trajectory: np.ndarray) -> TrajectoryReward:
    config = RewardConfig(
        crash_distance=15.0,
        no_progress_steps=2_000,
        slow_progress_window_steps=2_000,
        minimum_finish_steps=1,
        terminal_failure_penalty=0.0,
        time_penalty_per_second=0.25,
        progress_reward_full_lap=40.0,
        finish_reward=60.0,
        potential_progress_weight=0.0,
        projected_velocity_scale=0.0,
        projected_speed_bonus_scale=0.0,
        time_attack_target_s=55.0,
        time_attack_linear_scale=2.0,
        reward_gamma=0.9994,
    )
    return TrajectoryReward(trajectory, config)


def _rollout_position(trajectory: np.ndarray, step: int, spec: _RolloutSpec) -> np.ndarray:
    steps = round(spec.duration_s * 20.0)
    index = round(step * spec.progress * (len(trajectory) - 1) / steps)
    if step == steps and spec.outcome is _Outcome.FAILURE:
        return trajectory[index] + np.asarray([0.0, 20.0, 0.0])
    return trajectory[index]


def _rollout(trajectory: np.ndarray, spec: _RolloutSpec) -> float:
    reward = _task_aligned_reward(trajectory)
    reward.reset(trajectory[0], race_time_ms=0.0)
    steps, total = round(spec.duration_s * 20.0), 0.0
    for step in range(1, steps + 1):
        position = _rollout_position(trajectory, step, spec)
        finished = spec.outcome is _Outcome.FINISH and step == steps
        state = _FinishState.FINISHED if finished else _FinishState.RUNNING
        result = reward.step(_stationary_transition(position, step * 50.0, state))
        total += result.reward
    return total


def test_slowest_finish_is_better_than_a_near_complete_failure() -> None:
    trajectory = _trajectory(1_001)
    finish = _RolloutSpec(1.0, 55.0, _Outcome.FINISH)
    failure = _RolloutSpec(0.999, 35.0, _Outcome.FAILURE)
    slowest_finish, near_complete_failure = (
        _rollout(trajectory, finish),
        _rollout(trajectory, failure),
    )
    assert slowest_finish == pytest.approx(86.25)
    assert near_complete_failure < 40.0
    assert slowest_finish > near_complete_failure


def test_missing_clock_breaks_integration_but_preserves_monotonicity() -> None:
    reward = TrajectoryReward(_trajectory(101), RewardConfig(time_penalty_per_second=1.0))
    reward.reset(_ORIGIN, race_time_ms=100.0)
    gap = TransitionInput(_ORIGIN, False, _ORIGIN, None, False, None)
    assert reward.step(gap).time_reward == 0
    with pytest.raises(ValueError, match="monotonic"):
        reward.step(_stationary_transition(_ORIGIN, 20.0))
    assert reward.step(_stationary_transition(_ORIGIN, 150.0)).time_reward == 0
    assert reward.step(_stationary_transition(_ORIGIN, 200.0)).time_reward == pytest.approx(-0.05)
    reward.reset(_ORIGIN, race_time_ms=0.0)
    assert reward.step(_stationary_transition(_ORIGIN, 20.0)).time_reward == pytest.approx(-0.02)
