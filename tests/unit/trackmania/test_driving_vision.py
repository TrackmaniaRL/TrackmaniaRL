from __future__ import annotations

import numpy as np
import pytest
import torch

from trackmaniarl.models.encoders.driving_vision import DrivingVisionEncoder
from trackmaniarl.trackmania.imitation_learning.camera.recording import _resize_rgb
from trackmaniarl.trackmania.vision.driving import DrivingVisionFeaturePipeline


def test_live_and_recorded_camera_inputs_match_and_both_sensor_branches_train(
    subtests: pytest.Subtests,
) -> None:
    frame = np.random.default_rng(7).integers(0, 256, (844, 1536, 3), np.uint8)
    recorded = _resize_rgb(frame)
    for channels in (1, 3):
        with subtests.test(channels=channels):
            pipeline = DrivingVisionFeaturePipeline({"grayscale": channels == 1})
            raw = pipeline.synthetic_observation()
            raw["images"] = frame
            raw["telemetry"][9] = 50
            observation = pipeline.transform_observation(raw)
            torch.testing.assert_close(
                observation["images"], pipeline._image(recorded), rtol=0, atol=0
            )
            assert observation["images"].shape == (channels, 90, 160)
            assert observation["images"].dtype == torch.uint8
            assert observation["vehicle"].shape == (23,)
            model = DrivingVisionEncoder(channels)
            output = model({key: value.unsqueeze(0) for key, value in observation.items()})
            output.square().mean().backward()
            assert output.shape == (1, 256)
            for branch in (model.convolution, model.vehicle):
                assert any(
                    p.grad is not None and p.grad.abs().sum() > 0 for p in branch.parameters()
                )


def test_vehicle_state_does_not_leak_position_progress_or_absolute_time() -> None:
    pipeline = DrivingVisionFeaturePipeline()
    raw = pipeline.synthetic_observation()
    first = pipeline.transform_observation(raw)["vehicle"]
    pipeline.reset_episode()
    raw["telemetry"][:7] = [8, 2, 1, 95000, 1000, 2000, 3000]
    second = pipeline.transform_observation(raw)["vehicle"]
    torch.testing.assert_close(first, second)
