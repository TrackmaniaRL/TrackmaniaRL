from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from trackmaniarl.trackmania.vision import VisionFeaturePipeline
from trackmaniarl.trackmania.vision.environment import (
    VisionEnvironment,
)


def test_vision_resizes_normalizes_and_clears_episode_history() -> None:
    pipeline = VisionFeaturePipeline({"width": 8, "height": 12, "frame_stack": 2})
    dark = np.zeros((20, 30, 3), dtype=np.uint8)
    light = np.full_like(dark, 255)
    first = pipeline.transform_observation(dark)
    second = pipeline.transform_observation(light)
    assert first.shape == (2, 12, 8)
    assert first.dtype == torch.float32
    assert torch.count_nonzero(first) == 0
    torch.testing.assert_close(second[0], torch.zeros(12, 8))
    torch.testing.assert_close(second[1], torch.ones(12, 8))
    pipeline.reset_episode()
    torch.testing.assert_close(pipeline.transform_observation(light), torch.ones(2, 12, 8))


class _Frames:
    def __init__(self) -> None:
        self.count = 0
        self.closed = False

    def capture(self) -> np.ndarray[Any, Any]:
        self.count += 1
        return np.full((8, 8, 3), self.count, dtype=np.uint8)

    def close(self) -> None:
        self.closed = True


class _Environment:
    def reset(self, *, seed: int | None = None) -> tuple[None, dict[str, Any]]:
        return None, {"seed": seed}

    def step(self, action: Any) -> tuple[None, float, bool, bool, dict[str, Any]]:
        return None, 2.0, True, False, {"action": action, "termination_reason": "finished"}

    def close(self) -> None:
        raise RuntimeError("close failed")


def test_vision_environment_preserves_control_rewards_and_closes_camera_on_error() -> None:
    frames = _Frames()
    environment = VisionEnvironment(_Environment(), frames)
    first, info = environment.reset(seed=9)
    assert info["seed"] == 9
    assert np.all(first == 1)
    image, reward, terminated, truncated, info = environment.step(7)
    assert np.all(image == 2)
    assert (reward, terminated, truncated) == (2.0, True, False)
    assert info["action"] == 7
    assert info["vision/capture_ms"] >= 0
    with pytest.raises(RuntimeError, match="close failed"):
        environment.close()
    assert frames.closed
