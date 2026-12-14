"""Release contracts for time-attack reward."""

from __future__ import annotations

from dataclasses import replace
from enum import Enum, auto

import numpy as np
import pytest

from trackmaniarl.trackmania.reward import RewardResult, TrajectoryReward
from trackmaniarl.trackmania.reward.config import RewardConfig
from trackmaniarl.trackmania.reward.types import TransitionInput

_ORIGIN = np.zeros(3, dtype=np.float32)
_SHORT_TRAJECTORY = np.array([[0, 0, 0], [1, 0, 0]], dtype=np.float32)


class _FinishState(Enum):
    RUNNING = auto()
    FINISHED = auto()


def _transition(
    position: np.ndarray, race_time_ms: float, state: _FinishState = _FinishState.RUNNING
) -> TransitionInput:
    return TransitionInput(
        position, state is _FinishState.FINISHED, np.zeros(3), race_time_ms, False, None
    )


def _finish_at(reward: TrajectoryReward, race_time_ms: float) -> RewardResult:
    reward.reset(_ORIGIN, velocity=_ORIGIN, race_time_ms=0.0)
    return reward.step(_transition(_SHORT_TRAJECTORY[-1], race_time_ms, _FinishState.FINISHED))


def _time_attack_reward(config: RewardConfig) -> TrajectoryReward:
    return TrajectoryReward(_SHORT_TRAJECTORY, config)


def test_time_attack_reward_is_bounded_and_ranks_finish_times() -> None:
    config = RewardConfig(
        minimum_finish_steps=1,
        time_penalty_per_second=0.0,
        progress_reward_full_lap=0.0,
        finish_reward=1.0,
        potential_progress_weight=0.0,
        time_attack_target_s=65.0,
        time_attack_linear_scale=1.0,
    )
    reward = _time_attack_reward(config)
    slow, target, fast = (_finish_at(reward, time) for time in (59_400.0, 36_000.0, 35_000.0))
    assert fast.time_attack_terminal_reward > target.time_attack_terminal_reward
    assert target.time_attack_terminal_reward > slow.time_attack_terminal_reward
    assert (slow.reward, target.reward, fast.reward) == pytest.approx((6.6, 30.0, 31.0))
    assert slow.terminal_reward == target.terminal_reward == fast.terminal_reward == 1.0

    # Isolate the finish terms of the 245k REDQ profile from dense step rewards.
    profile = replace(
        config, finish_reward=70.0, time_attack_target_s=35.0, time_attack_linear_scale=2.0
    )
    reward = _time_attack_reward(profile)
    for seconds, expected in ((35, 70), (60, 20), (69.95, 0.1), (70, 0), (136.35, 0)):
        result = _finish_at(reward, seconds * 1_000)
        assert result.terminated
        assert result.reason == "finished"
        assert result.terminal_reward == 70.0
        assert result.time_attack_terminal_reward == pytest.approx(expected - 70)
        assert result.reward == pytest.approx(expected), seconds
    untimed = _time_attack_reward(replace(profile, time_attack_linear_scale=0.0))
    assert _finish_at(untimed, 136_350.0).reward == 70.0


def test_race_time_limit_is_a_penalized_terminal_transition() -> None:
    trajectory = np.array([[0, 0, 0], [100, 0, 0]], dtype=np.float32)
    config = RewardConfig(
        no_progress_steps=100,
        slow_progress_window_steps=100,
        terminal_failure_penalty=7.0,
        time_penalty_per_second=0.0,
        progress_reward_full_lap=0.0,
        finish_reward=0.0,
        potential_progress_weight=0.0,
        maximum_race_time_s=1.0,
    )
    reward = TrajectoryReward(trajectory, config)
    reward.reset(_ORIGIN, velocity=_ORIGIN, race_time_ms=0.0)
    result = reward.step(_transition(np.array([1, 0, 0]), 1_000.0))
    assert result.terminated
    assert result.reason == "time_limit"
    assert result.terminal_reward == -7.0


def _collision_results() -> tuple[RewardResult, RewardResult, RewardResult]:
    config = RewardConfig(
        collision_penalty=0.5,
        collision_cooldown_s=2.0,
        time_penalty_per_second=0.0,
        potential_progress_weight=0.0,
    )
    reward = TrajectoryReward(_SHORT_TRAJECTORY, config)
    reward.reset(_ORIGIN, velocity=_ORIGIN, race_time_ms=0.0)
    transitions = [
        TransitionInput(_ORIGIN, False, _ORIGIN, time, True, None)
        for time in (100.0, 1_100.0, 2_100.0)
    ]
    first, repeated, later = (reward.step(transition) for transition in transitions)
    return first, repeated, later


def test_trajectory_reward_debounces_collision_penalties_by_race_time() -> None:
    first, repeated, later = _collision_results()
    assert first.collision_detected
    assert first.collided
    assert first.collision_reward == pytest.approx(-0.5)
    assert repeated.collision_detected
    assert not repeated.collided
    assert repeated.collision_reward == 0.0
    assert later.collision_detected
    assert later.collided
    assert later.collision_reward == pytest.approx(-0.5)


def test_trajectory_reward_does_not_skip_ahead_at_a_track_crossover() -> None:
    # Point 4 passes close to point 1 after a distant part of the lap.
    trajectory = np.array(
        [[0, 0, 0], [10, 0, 0], [20, 0, 0], [20, 0, 10], [10, 0, 1], [0, 0, 1]],
        dtype=np.float32,
    )
    config = RewardConfig(nearest_forward_points=2, minimum_finish_steps=1)
    reward = TrajectoryReward(trajectory, config)
    reward.reset(_ORIGIN, velocity=_ORIGIN, race_time_ms=0.0)
    result = reward.step(_transition(np.array([10, 0, 0.9]), 100.0))
    assert result.pbrs_reward > 0.0
    assert reward._index == 1
