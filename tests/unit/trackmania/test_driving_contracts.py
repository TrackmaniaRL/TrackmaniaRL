"""Check which controls and frames the policy can see at each step."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch

from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.data import Transition
from trackmaniarl.core.replay import InMemoryReplayStore, PrioritizedSampler
from trackmaniarl.core.runtime.components import IdentityFeaturePipeline
from trackmaniarl.models.composite import BatchLayout, CompositeModules
from trackmaniarl.models.driving_stack import DrivingStackValueModel
from trackmaniarl.models.encoders.driving_stack import DrivingStackEncoder
from trackmaniarl.models.heads import ScalarQHead, ScalarQMode
from trackmaniarl.models.strategies import ScalarValueStrategy
from trackmaniarl.models.temporal import IdentityTemporalCore
from trackmaniarl.trackmania.environment.config import TrackmaniaEnvironmentConfig
from trackmaniarl.trackmania.imitation_learning.camera.dataset import validate_lap
from trackmaniarl.trackmania.imitation_learning.camera.labels import window_label
from trackmaniarl.trackmania.imitation_learning.camera.recording import _record_episode
from trackmaniarl.trackmania.imitation_learning.camera.replay import (
    DrivingReplayContext,
    load_demonstration_transitions,
)
from trackmaniarl.trackmania.openplanet_client.telemetry import OpenPlanetClient, TelemetryFrame
from trackmaniarl.trackmania.vision.driving import DrivingVisionFeaturePipeline
from trackmaniarl.trackmania.vision.environment import VisionEnvironment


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


def test_control_labels_weight_time_and_require_coverage() -> None:
    for ticks in ((0, 1, 10, 20, 30, 41), (0, 1, 41, 43, 46, 49)):
        packets = np.array([[t, 1, 0, -1 if t < 41 else 1] for t in ticks])
        assert window_label(packets, 50) == (15, 1.0)
    with pytest.raises(ValueError, match="coverage"):
        window_label(np.array([[0, 1, 0, -1], [1, 1, 0, 1]]), 50)


class _QueuedControls:
    """The +5 ms steering change and its reversal queue while capturing RGB."""

    def __init__(self) -> None:
        self.tick = 0

    def read(self) -> TelemetryFrame:
        if self.tick % 4 == 1:
            self.read_next()  # A latest-only read would drop the first change.
        return self.read_next()

    def read_next(self) -> TelemetryFrame:
        decision, packet = divmod(self.tick, 4)
        self.tick += 1
        state = np.zeros(33, dtype=np.float32)
        state[2] = decision == 64 and packet == 1
        state[3] = 10 + decision * 50 + (0, 5, 25, 35)[packet]
        state[30:33] = [1 if packet == 1 else -1, 1, 0]
        return TelemetryFrame(state)


def test_recording_integrates_control_packets_without_changing_decision_telemetry(
    subtests: pytest.Subtests,
) -> None:
    with subtests.test(packets="regular"):
        data = _record_episode(cast(OpenPlanetClient, _RecordedLap()), _Frames(), 50)
        assert data["frames"].shape == (64, 90, 160, 3)
        # Right for the first 25 ms and left for the next 25 ms average to neutral.
        np.testing.assert_array_equal(data["actions"], [39, 75] * 32)
        np.testing.assert_array_equal(data["coverage"], np.ones(64))
        np.testing.assert_array_equal(data["telemetry"][:, 30:33], [[1, 1, 0]] * 64)
        times = data["timestamps_ms"]
        with pytest.raises(ValueError, match="complete lap"):
            validate_lap(times + 10000, 13.25, 50)
        with pytest.raises(ValueError, match="finish"):
            validate_lap(times, 63, 50)

    with subtests.test(packets="queued during capture"):
        data = _record_episode(cast(OpenPlanetClient, _QueuedControls()), _Frames(), 50)
        np.testing.assert_array_equal(data["control_packets"][:4, 0], [10, 15, 35, 45])
        # 30 ms left and 20 ms right give -0.2 steer (closest action 33).
        np.testing.assert_array_equal(data["actions"], np.full(64, 33))
        np.testing.assert_array_equal(data["coverage"], np.ones(64))

    with subtests.test(packets="capture backlog"), pytest.MonkeyPatch.context() as patch:
        _check_backlog_rejected(patch)


def _check_backlog_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trackmaniarl.trackmania.imitation_learning.camera import recording

    clock = 0.0
    monkeypatch.setattr(recording, "monotonic", lambda: clock)

    class SlowFrames(_Frames):
        def capture(self) -> np.ndarray:
            nonlocal clock
            clock += 0.06
            return super().capture()

    with pytest.raises(ValueError, match="fell behind"):
        _record_episode(cast(OpenPlanetClient, _QueuedControls()), SlowFrames(), 50)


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


def test_human_demo_import_cannot_invent_issued_commands() -> None:
    context = DrivingReplayContext(
        TrackmaniaEnvironmentConfig(geometry_path=Path("unused.npz")),
        {},
        DrivingVisionFeaturePipeline({"control_history": "issued"}),
    )
    with pytest.raises(ValueError, match="measured controls, not issued commands"):
        load_demonstration_transitions(Path("unused.npz"), context)


def _stack_model(channels: int) -> DrivingStackValueModel:
    return DrivingStackValueModel(
        CompositeModules(
            DrivingStackEncoder(channels, 4, shift_padding=0),
            IdentityTemporalCore(256),
            ScalarQHead(256, 78, ScalarQMode.DUELING),
            ScalarValueStrategy(),
        )
    ).eval()


def test_masked_stack_uses_first_real_frame_and_matches_live_reset(
    subtests: pytest.Subtests,
) -> None:
    rgb = torch.randint(256, (2, 6, 3, 90, 160), dtype=torch.uint8)
    vehicles = torch.zeros(2, 6, 23)
    starts = [2, 4]
    masks = torch.arange(6)[None] >= torch.tensor(starts)[:, None]
    for channels in (1, 3):
        with subtests.test(channels=channels), torch.no_grad():
            images = rgb[:, :, :channels]
            model = _stack_model(channels)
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


def test_camera_examples_can_sample_online_after_warmup() -> None:
    for name, length in (("stack", 251), ("gru", 50)):
        spec = RunSpec.from_yaml(Path(f"examples/camera-{name}-iqn.yaml"))
        rows = spec.training.warmup_transitions + 100
        store = InMemoryReplayStore(rows)
        for i in range(rows):
            step = i % length
            store.append(
                Transition(
                    float(i),
                    3,
                    1.0,
                    float(i + 1),
                    step == length - 1,
                    False,
                    episode_id=str(i // length),
                    step=step,
                )
            )
        sampler = PrioritizedSampler(IdentityFeaturePipeline(), **spec.components.sampler.kwargs)
        request = spec.training.batch_request(transition_count=rows)
        assert sampler.can_sample(store, request)
        sampler.sample(store, request)
