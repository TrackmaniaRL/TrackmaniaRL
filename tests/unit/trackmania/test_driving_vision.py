from __future__ import annotations

import numpy as np
import pytest
import torch

from trackmaniarl.models.encoders.driving_vision import DrivingVisionEncoder
from trackmaniarl.trackmania.driving_vision import DrivingVisionFeaturePipeline
from trackmaniarl.trackmania.imitation_learning.camera.recording import _resize_rgb


@pytest.mark.parametrize("grayscale", [True, False])
def test_uint8_camera_and_vehicle_branches_receive_gradients(*, grayscale: bool) -> None:
    pipeline = DrivingVisionFeaturePipeline({"grayscale": grayscale})
    raw = pipeline.synthetic_observation()
    raw["images"][:] = np.random.default_rng(4).integers(0, 256, raw["images"].shape, np.uint8)
    raw["telemetry"][9] = 50
    observation = pipeline.transform_observation(raw)
    channels = 1 if grayscale else 3
    assert observation["images"].shape == (channels, 90, 160)
    assert observation["images"].dtype == torch.uint8
    assert observation["vehicle"].shape == (23,)
    model = DrivingVisionEncoder(channels)
    output = model({key: value.unsqueeze(0) for key, value in observation.items()})
    output.square().mean().backward()
    assert output.shape == (1, 256)
    for branch in (model.convolution, model.vehicle):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in branch.parameters())


def test_vehicle_state_does_not_leak_position_progress_or_absolute_time() -> None:
    pipeline = DrivingVisionFeaturePipeline()
    raw = pipeline.synthetic_observation()
    first = pipeline.transform_observation(raw)["vehicle"]
    pipeline.reset_episode()
    raw["telemetry"][:7] = [8, 2, 1, 95000, 1000, 2000, 3000]
    second = pipeline.transform_observation(raw)["vehicle"]
    torch.testing.assert_close(first, second)


@pytest.mark.parametrize("grayscale", [True, False])
def test_live_preprocessing_matches_recorded_rgb_exactly(*, grayscale: bool) -> None:
    torch.set_num_threads(2)
    frame = np.random.default_rng(7).integers(0, 256, (844, 1536, 3), np.uint8)
    pipeline = DrivingVisionFeaturePipeline({"grayscale": grayscale})
    torch.testing.assert_close(pipeline._image(frame), pipeline._image(_resize_rgb(frame)))
