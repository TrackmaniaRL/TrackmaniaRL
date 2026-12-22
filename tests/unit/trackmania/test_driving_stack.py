from __future__ import annotations

import pytest
import torch

from trackmaniarl.models.driving_stack import policy_stack, stack_sequence
from trackmaniarl.models.encoders.driving_stack import random_shift
from trackmaniarl.trackmania.imitation_learning.camera.models import (
    DrivingStackBehaviorCloningModel,
)


def test_stacks_are_causal_and_online_matches_offline_after_reset() -> None:
    images = torch.arange(7, dtype=torch.uint8).view(1, 7, 1, 1, 1)
    stacked = stack_sequence(images, 4)
    assert stacked.flatten(2).tolist() == [
        [
            [0, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 2],
            [0, 1, 2, 3],
            [1, 2, 3, 4],
            [2, 3, 4, 5],
            [3, 4, 5, 6],
        ]
    ]
    state = None
    for index in range(7):
        value, state = policy_stack(images[:, index], state, 4)
        torch.testing.assert_close(value, stacked[:, index])
    fresh, _ = policy_stack(images[:, -1], None, 4)
    assert fresh.flatten().tolist() == [6] * 4


def test_random_shift_supports_rectangles_and_preserves_temporal_alignment() -> None:
    image = torch.arange(9 * 16).reshape(1, 1, 9, 16).float()
    images = image.expand(8, 12, -1, -1).clone()
    result = random_shift(images, 4)
    assert result.shape == images.shape
    assert torch.equal(result[:, :1].expand_as(result), result)
    assert not torch.equal(result, images)
    torch.testing.assert_close(images[0, 0], image[0, 0])
    assert random_shift(images, 0) is images


def test_stack_bc_offline_logits_equal_live_logits(subtests: pytest.Subtests) -> None:
    vehicle = torch.randn(1, 6, 23)
    windows = (torch.arange(6)[:, None] + torch.arange(-3, 1)).clamp_min(0)
    for channels in (1, 3):
        with subtests.test(channels=channels), torch.no_grad():
            model = DrivingStackBehaviorCloningModel(channels).eval()
            images = torch.randint(256, (1, 6, channels, 90, 160), dtype=torch.uint8)
            offline = model({"images": images[0, windows], "vehicle": vehicle[0, windows]})
            state = None
            for index in range(6):
                logits, state = model.policy_logits(
                    {"images": images[:, index], "vehicle": vehicle[:, index]}, state
                )
                torch.testing.assert_close(logits, offline[index : index + 1])
