from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.unit.trackmania._lidar_fixtures import _asset
from trackmaniarl.core.data import Transition
from trackmaniarl.trackmania.vision.multimodal import (
    LidarVisionFeaturePipeline,
    LidarVisionSensorEncoder,
)


def test_fusion_pipeline_resets_history_and_collates_without_advancing_it(tmp_path: Path) -> None:
    pipeline = LidarVisionFeaturePipeline(
        {"geometry_path": str(_asset(tmp_path))},
        {"width": 8, "height": 8, "frame_stack": 2},
    )
    raw = pipeline.synthetic_observation()
    pipeline.transform_observation(raw)
    raw["images"].fill(255)
    observation = pipeline.transform_observation(raw)
    torch.testing.assert_close(observation["images"][0], torch.zeros(8, 8))
    before = tuple(pipeline.vision._frames)
    transition = Transition(observation, 0, 1.0, observation, False, True)
    batch = pipeline.collate([transition, transition])
    assert batch["observations"]["images"].shape == (2, 2, 8, 8)
    assert tuple(pipeline.vision._frames) == before
    pipeline.reset_episode()
    torch.testing.assert_close(pipeline.transform_observation(raw)["images"], torch.ones(2, 8, 8))
    pipeline.set_evaluation_map(
        SimpleNamespace(geometry_path=_asset(tmp_path), expected_map_uid="trackmaniarl-test")
    )
    assert not pipeline.vision._frames


def test_fusion_encoder_preserves_sequence_axes_and_rejects_mismatched_sensors() -> None:
    encoder = LidarVisionSensorEncoder(
        {"telemetry_dim": 6, "hidden_dim": 8, "output_dim": 8}, channels=2, output_dim=8
    )
    observation = {
        "lidar": {
            "lidar": torch.rand(2, 3, 4, 12),
            "lidar_mask": torch.ones(2, 3, 12),
            "telemetry": torch.rand(2, 3, 6),
        },
        "images": torch.rand(2, 3, 2, 8, 8),
    }
    assert encoder(observation).shape == (2, 3, 8)
    observation["images"] = torch.rand(2, 4, 2, 8, 8)
    with pytest.raises(ValueError, match="batch and time"):
        encoder(observation)
