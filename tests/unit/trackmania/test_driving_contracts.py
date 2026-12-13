"""Causal command inputs and episode padding retain their stated semantics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.unit._composite_value_fixtures import _recurrent_value_model
from trackmaniarl.models.composite import BatchLayout, CompositeModules
from trackmaniarl.models.driving_stack import DrivingStackValueModel
from trackmaniarl.models.encoders.driving_stack import DrivingStackEncoder
from trackmaniarl.models.heads import ScalarQHead, ScalarQMode
from trackmaniarl.models.strategies import ScalarValueStrategy
from trackmaniarl.models.temporal import IdentityTemporalCore
from trackmaniarl.trackmania.driving_vision import DrivingVisionFeaturePipeline
from trackmaniarl.trackmania.environment_config import TrackmaniaEnvironmentConfig
from trackmaniarl.trackmania.imitation_learning.camera.recording import _record_episode
from trackmaniarl.trackmania.imitation_learning.camera.replay import (
    DrivingReplayContext,
    load_demonstration_transitions,
)
from trackmaniarl.trackmania.telemetry import TelemetryFrame
from trackmaniarl.trackmania.vision_environment import VisionEnvironment


class _Frames:
    def capture(self) -> np.ndarray:
        return np.zeros((90, 160, 3), dtype=np.uint8)

    def close(self) -> None:
        pass


class _Environment:
    def __init__(self) -> None:
        self.telemetry = DrivingVisionFeaturePipeline().synthetic_observation()["telemetry"]

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        return self.telemetry, {}

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.telemetry[30:33] = [0.0, 0.0, 0.0]  # Stale measured controls.
        return self.telemetry, 0.0, False, False, {"control/issued_command": action}


class _RecordedLap:
    """Alternate full left and full right after each image, at a 50 ms cadence."""

    def __init__(self) -> None:
        self.tick = -1

    def read(self) -> TelemetryFrame:
        self.tick += 1
        values = np.zeros(33, dtype=np.float32)
        values[2] = self.tick == 129
        values[3] = 10 + self.tick * 25
        values[30:33] = [-1 if self.tick % 4 == 1 else 1, 1, 0]
        return TelemetryFrame(values)

    read_next = read


def test_recording_uses_only_previous_control_window_as_observation() -> None:
    data = _record_episode(_RecordedLap(), _Frames(), 50)
    assert data["frames"].shape == (64, 90, 160, 3)
    np.testing.assert_array_equal(data["actions"], [3, 75] * 32)
    np.testing.assert_array_equal(data["telemetry"][0, 30:33], [0, 0, 0])
    np.testing.assert_array_equal(data["telemetry"][1, 30:33], [-1, 1, 0])
    np.testing.assert_array_equal(data["telemetry"][2, 30:33], [1, 1, 0])
    assert data["finish_time_s"] > data["timestamps_ms"][-1] / 1000


def test_issued_command_is_causal_independent_of_lagged_telemetry_and_resets() -> None:
    environment = VisionEnvironment(
        _Environment(), _Frames(), include_telemetry=True, include_command_history=True
    )
    pipeline = DrivingVisionFeaturePipeline({"control_history": "issued"})
    initial, _ = environment.reset()
    np.testing.assert_array_equal(initial["previous_command"], [0, 0, 0])
    next_observation, _, _, _, info = environment.step([1.0, -1.0, 0.5])
    prepared = pipeline.transform_observation(next_observation)
    torch.testing.assert_close(prepared["vehicle"][19:22], torch.tensor([0.5, 1.0, -1.0]))
    np.testing.assert_array_equal(next_observation["telemetry"][30:33], [0, 0, 0])
    np.testing.assert_array_equal(initial["previous_command"], [0, 0, 0])
    assert info["vision/pairing_delay_ms"] >= info["vision/capture_ms"] >= 0
    reset, _ = environment.reset()
    np.testing.assert_array_equal(reset["previous_command"], [0, 0, 0])
    np.testing.assert_array_equal(next_observation["previous_command"], [1, -1, 0.5])


def test_measured_and_issued_modes_require_distinct_explicit_inputs() -> None:
    legacy = DrivingVisionFeaturePipeline()
    observation = legacy.synthetic_observation()
    observation["telemetry"][30:33] = [0.25, 1.0, 0.0]
    torch.testing.assert_close(
        legacy.transform_observation(observation)["vehicle"][19:22],
        torch.tensor([0.25, 1.0, 0.0]),
    )
    issued = DrivingVisionFeaturePipeline({"control_history": "issued"})
    with pytest.raises(ValueError, match="previous_command"):
        issued.transform_observation(observation)
    observation["previous_command"] = np.zeros(3)
    with pytest.raises(ValueError, match="measured mode"):
        legacy.transform_observation(observation)


@pytest.mark.parametrize("command", [[1, -0.5, 0], [2, 0, 0], [1, 0, float("nan")], [1, 0]])
def test_issued_mode_rejects_ambiguous_controls(command: list[float]) -> None:
    pipeline = DrivingVisionFeaturePipeline({"control_history": "issued"})
    observation = pipeline.synthetic_observation()
    observation["previous_command"] = np.asarray(command)
    with pytest.raises(ValueError, match="previous_command must"):
        pipeline.transform_observation(observation)


def test_human_demo_import_cannot_invent_issued_commands() -> None:
    context = DrivingReplayContext(
        TrackmaniaEnvironmentConfig(geometry_path="unused.npz"),
        {},
        DrivingVisionFeaturePipeline({"control_history": "issued"}),
    )
    with pytest.raises(ValueError, match="measured controls, not issued commands"):
        load_demonstration_transitions(Path("unused.npz"), context)


@pytest.mark.parametrize("burn_in", [-1, 8])
def test_padded_recurrent_histories_reject_invalid_burn_in(burn_in: int) -> None:
    model = _recurrent_value_model("gru")
    with pytest.raises(ValueError, match="burn_in"):
        model.encode_masked_sequence(
            torch.randn(1, 8, 4),
            BatchLayout.SEQUENCE,
            burn_in,
            masks=torch.tensor([[False, True, True, True, True, True, True, True]]),
        )


def test_all_valid_recurrent_masks_still_validate_shape() -> None:
    with pytest.raises(ValueError, match="batch and time"):
        _recurrent_value_model("gru").encode_masked_sequence(
            torch.randn(1, 4, 4), BatchLayout.SEQUENCE, 0, masks=torch.ones(1, 3, dtype=torch.bool)
        )


def _stack_model(channels: int) -> DrivingStackValueModel:
    return DrivingStackValueModel(
        CompositeModules(
            DrivingStackEncoder(channels, 4, shift_padding=0),
            IdentityTemporalCore(256),
            ScalarQHead(256, 78, ScalarQMode.DUELING),
            ScalarValueStrategy(),
        )
    ).eval()


@pytest.mark.parametrize("channels", [1, 3])
def test_masked_stack_uses_first_real_frame_and_matches_live_reset(channels: int) -> None:
    torch.set_num_threads(2)
    model = _stack_model(channels)
    images = torch.randint(256, (2, 6, channels, 90, 160), dtype=torch.uint8)
    vehicles = torch.zeros(2, 6, 23)
    starts = [2, 4]
    masks = torch.arange(6)[None] >= torch.tensor(starts)[:, None]
    with torch.no_grad():
        actual = model.encode_masked_sequence(
            {"images": images, "vehicle": vehicles}, BatchLayout.SEQUENCE, 3, masks=masks
        )
        for row, start in enumerate(starts):
            state = None
            for position in range(start, 6):
                expected, state = model.policy_step(
                    {
                        "images": images[row : row + 1, position],
                        "vehicle": vehicles[row : row + 1, position],
                    },
                    state,
                )
                if position >= 3:
                    torch.testing.assert_close(actual[row, position - 3], expected[0])


def test_stack_rejects_history_from_multiple_episode_fragments() -> None:
    with pytest.raises(ValueError, match="missing prefix"):
        _stack_model(1).encode_masked_sequence(
            {
                "images": torch.zeros(1, 4, 1, 90, 160, dtype=torch.uint8),
                "vehicle": torch.zeros(1, 4, 23),
            },
            BatchLayout.SEQUENCE,
            3,
            masks=torch.tensor([[True, False, True, True]]),
        )
