"""Import recorded camera/control pairs without inventing a terminal camera frame."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from trackmaniarl.core.contracts import FeaturePipeline
from trackmaniarl.core.data import Transition
from trackmaniarl.trackmania.actions import select_brake_tap_actions
from trackmaniarl.trackmania.environment_config import TrackmaniaEnvironmentConfig
from trackmaniarl.trackmania.geometry import file_sha256
from trackmaniarl.trackmania.imitation_learning.camera.dataset import load_recording
from trackmaniarl.trackmania.imitation_learning.camera.recording import build_recording_contract
from trackmaniarl.trackmania.reward import TrajectoryReward
from trackmaniarl.trackmania.reward_types import TransitionInput


@dataclass(frozen=True)
class DrivingReplayContext:
    config: TrackmaniaEnvironmentConfig
    capture: dict[str, Any]
    pipeline: FeaturePipeline


def _check_step_coverage(gap: float, interval: float) -> None:
    if gap > interval + 1e-6:
        raise ValueError(f"camera replay gap {gap} ms exceeds labelled window {interval} ms")


def validate_recordings(
    paths: tuple[Path, ...], context: DrivingReplayContext, allowed: list[int]
) -> None:
    import torch

    from trackmaniarl.trackmania.driving_vision import DrivingVisionFeaturePipeline
    from trackmaniarl.trackmania.imitation_learning.camera.dataset import (
        iter_episodes,
        require_deployable_labels,
    )

    if not isinstance(context.pipeline, DrivingVisionFeaturePipeline):
        raise ValueError("camera replay requires driving vision features")
    contract, _ = build_recording_contract(context.config, context.capture)
    mask = torch.tensor(allowed, dtype=torch.long)
    for episode in iter_episodes(paths, context.pipeline, contract):
        require_deployable_labels(episode, mask)
        _check_step_coverage(episode.max_gap_ms, float(contract["interval_ms"]))


def load_demonstration_transitions(
    path: str | Path, context: DrivingReplayContext
) -> list[Transition]:
    config = context.config
    if config.compact_action_ids is not None and tuple(config.compact_action_ids) != tuple(
        range(78)
    ):
        raise ValueError("camera replay requires the canonical environment action space")
    pipeline_config = getattr(context.pipeline, "config", None)
    if getattr(pipeline_config, "control_history", "measured") == "issued":
        raise ValueError(
            "human demonstrations contain measured controls, not issued commands; "
            "use measured control history in a separate demonstration experiment"
        )
    expected, points = build_recording_contract(config, context.capture)
    data = load_recording(Path(path), expected)
    frames, telemetry, actions = data["frames"], data["telemetry"], data["actions"]
    _check_step_coverage(
        float(np.max(np.diff(data["timestamps_ms"].astype(np.float64)))),
        float(expected["interval_ms"]),
    )
    finish_time = float(data["finish_time_s"])
    pipeline = context.pipeline
    reset = getattr(pipeline, "reset_episode", None)
    reward = TrajectoryReward(points.reward_center, config.reward_config(None))
    reward.reset(
        telemetry[0, list(config.position_indices)],
        velocity=telemetry[0, list(config.velocity_indices)],
        race_time_ms=float(telemetry[0, 3]),
    )
    if callable(reset):
        reset()
    try:
        observations = [
            pipeline.transform_observation({"images": image, "telemetry": state})
            for image, state in zip(frames, telemetry, strict=True)
        ]
    finally:
        if callable(reset):
            reset()
    _, table = select_brake_tap_actions(None)
    steering = np.asarray(table)[actions, 2]
    switches = np.flatnonzero(np.r_[False, steering[1:] != steering[:-1]])
    episode = f"camera-demo-{file_sha256(path)[:16]}"
    transitions = []
    for index, state in enumerate(telemetry[1:]):
        action = int(actions[index])
        scored = reward.step(
            TransitionInput(
                state[list(config.position_indices)],
                bool(state[2]),
                state[list(config.velocity_indices)],
                float(state[3]),
                False,
                float(table[action][2]),
            )
        )
        if scored.terminated:
            raise ValueError(f"camera demonstration reward terminated early: {scored.reason}")
        # Recordings omit the finish image: retain only measured pairs and bootstrap
        # at their truncated end, without fabricating a finish bonus or observation.
        transitions.append(
            Transition(
                observations[index],
                action,
                scored.reward,
                observations[index + 1],
                terminated=False,
                truncated=index == len(telemetry) - 2,
                info={
                    "source": "demo",
                    "is_demo": True,
                    "sampling/projected_lap_time_s": finish_time,
                    "demonstration_progress_fraction": reward.progress_pct / 100,
                    "demonstration_steering_switch": bool(index in switches),
                    "demonstration_steering_switch_distance": (
                        int(np.abs(switches - index).min()) if len(switches) else 1_000_000
                    ),
                },
                episode_id=episode,
                step=index,
            )
        )
    return transitions
