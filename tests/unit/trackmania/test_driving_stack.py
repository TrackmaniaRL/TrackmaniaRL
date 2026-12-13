from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest
import torch
import yaml

from trackmaniarl.commands.behavior_command import _bc_benchmark_spec
from trackmaniarl.core.runtime import resolve_run
from trackmaniarl.models.driving_stack import policy_stack, stack_sequence
from trackmaniarl.models.encoders.driving_stack import random_shift
from trackmaniarl.trackmania.imitation_learning.camera.config import behavior_cloning_config
from trackmaniarl.trackmania.imitation_learning.camera.models import (
    DrivingStackBehaviorCloningModel,
)


@pytest.mark.parametrize("kind", ["gru", "stack"])
def test_camera_training_uses_a_distinct_id_for_custom_runs(kind: str) -> None:
    fixture = Path(__file__).resolve().parents[3] / "examples" / f"camera-{kind}-iqn.yaml"
    config = yaml.safe_load(fixture.read_text(encoding="utf-8"))
    config["run_id"] = "custom-track"
    assert behavior_cloning_config(config)["run_id"] == "custom-track-bc"
    assert config["run_id"] == "custom-track"


@pytest.mark.parametrize("kind", ["gru", "stack"])
def test_bc_benchmark_can_override_inference_device(tmp_path: Path, kind: str) -> None:
    fixture = Path(__file__).resolve().parents[3] / "examples" / f"camera-{kind}-iqn.yaml"
    configuration = behavior_cloning_config(yaml.safe_load(fixture.read_text(encoding="utf-8")))
    config_path = tmp_path / "stack-bc.yaml"
    config_path.write_text(yaml.safe_dump(configuration), encoding="utf-8")
    spec, _ = _bc_benchmark_spec(
        Namespace(
            config=config_path,
            trials=1,
            device="cpu",
            minimum_action_hold_steps=3,
        )
    )
    assert spec.components.learner.kwargs["execution"]["device"] == "cpu"
    run = resolve_run(spec, base_dir=tmp_path)
    try:
        assert run.model_factory.build().minimum_action_hold_steps == 3
    finally:
        run.logger.close()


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


@pytest.mark.parametrize("channels", [1, 3])
def test_stack_bc_offline_logits_equal_live_logits(channels: int) -> None:
    torch.set_num_threads(2)
    model = DrivingStackBehaviorCloningModel(channels).eval()
    images = torch.randint(256, (1, 6, channels, 90, 160), dtype=torch.uint8)
    vehicle = torch.randn(1, 6, 23)
    state = None
    with torch.no_grad():
        for index in range(6):
            logits, state = model.policy_logits(
                {"images": images[:, index], "vehicle": vehicle[:, index]}, state
            )
            indices = torch.arange(index - 3, index + 1).clamp_min(0)
            offline = model({"images": images[:, indices], "vehicle": vehicle[:, indices]})
            torch.testing.assert_close(logits, offline)
