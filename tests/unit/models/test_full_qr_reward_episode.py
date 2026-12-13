"""Check collision and finish rewards on a synthetic race clock."""

from dataclasses import replace

import numpy as np
import pytest

from trackmaniarl.trackmania.native_headless.full_qr.native_features import NativeGraphFrame
from trackmaniarl.trackmania.native_headless.full_qr.reward_episode import (
    NativeRewardEpisode,
    RewardEventWindow,
)
from trackmaniarl.trackmania.native_headless.full_qr.reward_events import (
    EventStreamIdentity,
    RewardEventCollector,
)
from trackmaniarl.trackmania.reward import TrajectoryReward
from trackmaniarl.trackmania.reward_config import RewardConfig
from trackmaniarl.trackmania.reward_types import RewardResult, TransitionInput


def _config(**changes: object) -> RewardConfig:
    return replace(
        RewardConfig(
            crash_distance=15,
            no_progress_steps=100,
            slow_progress_window_steps=120,
            minimum_progress_per_window_m=3,
            terminal_failure_penalty=2,
            collision_penalty=0.15,
            collision_cooldown_s=0,
            nearest_forward_points=100,
            nearest_backward_points=40,
            limit_progress_by_kinematics=False,
            time_penalty_per_second=1,
            maximum_race_time_s=150,
            progress_reward_full_lap=200,
            finish_reward=70,
            potential_progress_weight=0,
            projected_velocity_scale=0.0576,
            time_attack_target_s=35,
            time_attack_linear_scale=2,
        ),
        **changes,
    )


def _trajectory(length: int = 10_000) -> np.ndarray:
    points = np.zeros((length + 1, 3), dtype=np.float32)
    points[:, 0] = np.arange(length + 1)
    return points


def _frame(time_ms: int, x: float = 0, y: float = 0) -> NativeGraphFrame:
    # Synthetic consumed channels; absent fields are never made into an API packet.
    speed = 50
    return NativeGraphFrame(
        (time_ms, x, y, 0, speed, 0, 0, 1, 0, 0, speed, 5000, 2, 0, 0, 0, 0, 0, 0, 1, -0.9, 1, 0)
    )


def _step(episode: NativeRewardEpisode, time_ms: int) -> RewardResult:
    return episode.step(
        _frame(time_ms, time_ms / 20),
        events=RewardEventWindow(time_ms - 50, time_ms, False, False),
        issued_steering=0,
    )


def test_reward_matches_historical_mapping_and_uses_issued_steering() -> None:
    config = _config(steering_delta_penalty=0.25)
    episode = NativeRewardEpisode(_trajectory(100), config)
    historical = TrajectoryReward(_trajectory(100), config)
    initial = _frame(0)
    episode.reset(initial)
    historical.reset(np.zeros(3, dtype=np.float32), velocity=np.array([50, 0, 0]), race_time_ms=0)
    outputs = []
    for index in range(1, 61):
        frame = _frame(index * 50, index * 100 / 60)
        values = np.asarray(frame.channels, dtype=np.float32)
        steering = 0.5 if index % 2 else -0.25
        events = RewardEventWindow((index - 1) * 50, index * 50, index in (11, 12), index == 60)
        actual = episode.step(frame, events=events, issued_steering=steering)
        expected = historical.step(
            TransitionInput(
                values[1:4], index == 60, values[4:7], index * 50, index in (11, 12), steering
            )
        )
        assert actual == expected
        assert episode.progress_m == historical.progress_m
        outputs.append(actual)
    assert outputs[-1].reason == "finished"
    assert outputs[-1].terminal_reward == 70
    assert outputs[-1].time_attack_terminal_reward == 64
    assert outputs[1].steering_delta_reward == -0.25 * 0.75
    assert outputs[10].collision_reward == outputs[11].collision_reward == -0.15
    assert outputs[12].collision_reward == 0
    with pytest.raises(RuntimeError, match="reset"):
        _step(episode, 3050)
    episode.reset(initial)
    assert episode.progress_m == 0
    assert _step(episode, 50).collision_reward == 0


def test_finish_requires_historical_progress_and_minimum_steps() -> None:
    episode = NativeRewardEpisode(_trajectory(100), _config())
    episode.reset(_frame(0))
    for index in range(1, 51):
        result = episode.step(
            _frame(index * 50, 100 if index > 1 else 20),
            events=RewardEventWindow((index - 1) * 50, index * 50, False, True),
            issued_steering=0,
        )
        assert result.terminated == (index == 50)
    assert result.reason == "finished"


def setup() -> tuple[EventStreamIdentity, RewardEventCollector]:
    identity = EventStreamIdentity("actor-0", "episode-1")
    return identity, RewardEventCollector(identity)


def test_boundary_pulse_is_consumed_once_and_empty_source_is_not_negative_evidence() -> None:
    identity, collector = setup()
    collector.record_motor(identity, sequence=1, race_time_ms=50, large_motor=101)
    collector.record_ui_boundary(identity, race_time_ms=50, finish_active=False)
    with pytest.raises(ValueError, match="complete motor coverage"):
        collector.consume(identity, 50)
    assert collector.consumed_through_ms == 0
    collector.seal_motor_through(identity, 50)
    assert collector.consume(identity, 50).collision_detected is True
    with pytest.raises(ValueError, match="once"):
        collector.consume(identity, 50)
    collector.record_ui_boundary(identity, race_time_ms=100, finish_active=False)
    collector.seal_motor_through(identity, 100)
    assert collector.consume(identity, 100).collision_detected is False
