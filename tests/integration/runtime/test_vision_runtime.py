from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from trackmaniarl.commands.assets import _trackmania_factory
from trackmaniarl.core.runtime import resolve_run
from trackmaniarl.core.runtime_validation import validate_resolved_run
from trackmaniarl.core.spec import RunSpec
from trackmaniarl.core.training import Trainer
from trackmaniarl.project.scaffold_run_templates import (
    _trackmania_ppo_config,
    _trackmania_vision_config,
)


class ImageEnvironment:
    def __init__(self) -> None:
        self.step_count = 0

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray[Any, Any], dict[str, Any]]:
        self.step_count = 0
        return np.zeros((8, 8, 3), dtype=np.uint8), {}

    def step(self, action: Any) -> tuple[np.ndarray[Any, Any], float, bool, bool, dict[str, Any]]:
        if np.asarray(action).ndim == 0:
            assert 0 <= int(action) < 78
        else:
            assert np.asarray(action).shape == (3,)
            assert np.all(np.asarray(action) >= [0, 0, -1])
            assert np.all(np.asarray(action) <= [1, 1, 1])
        self.step_count += 1
        image = np.full((8, 8, 3), self.step_count * 20, dtype=np.uint8)
        return image, 1.0, False, self.step_count == 3, {}

    def close(self) -> None:
        pass


class ImageEnvironmentFactory:
    def create(self, *, seed: int, evaluation_map: Any = None) -> ImageEnvironment:
        return ImageEnvironment()


@pytest.mark.parametrize("algorithm", ["iqn", "sac", "sd-sac"])
def test_off_policy_vision_update_train_and_resume(tmp_path: Path, algorithm: str) -> None:
    config = yaml.safe_load(_trackmania_vision_config(algorithm))
    config["artifacts_dir"] = str(tmp_path)
    config.pop("evaluation")
    components = config["components"]
    components.pop("evaluator")
    components["environment"] = {"class_path": f"{__name__}:ImageEnvironmentFactory"}
    components["feature_pipeline"]["kwargs"] = {"config": {"width": 8, "height": 8}}
    components["replay_store"]["kwargs"] = {"capacity": 16}
    components["learner"]["kwargs"]["execution"] = {"device": "cpu", "precision": "float32"}
    if algorithm in {"sac", "sd-sac"}:
        components["model_factory"]["kwargs"]["config"] = {"hidden_dim": 8, "critic_count": 2}
    config["training"].update(
        total_transitions=8,
        batch_size=2,
        n_step=1,
        warmup_transitions=2,
        updates_per_transition=1.0,
        checkpoint_interval_updates=2,
    )
    spec = RunSpec.model_validate(config)
    run = resolve_run(spec)
    try:
        metrics = validate_resolved_run(run)
        assert all(np.isfinite(value) for value in metrics.values())
    finally:
        run.logger.close()
    run = resolve_run(spec)
    try:
        result = Trainer(run).train()
        assert result.transitions == 8
        assert result.updates > 0
        model = run.learner.model
        image_gradients = [
            parameter.grad
            for name, parameter in model.named_parameters()
            if "convolution" in name and parameter.grad is not None
        ]
        assert image_gradients
        assert all(torch.isfinite(gradient).all() for gradient in image_gradients)
        assert any(torch.count_nonzero(gradient) > 0 for gradient in image_gradients)
    finally:
        run.logger.close()
    resumed = resolve_run(spec)
    try:
        continuation = Trainer(resumed, resume_checkpoint=result.checkpoints[0]).train()
        assert continuation.transitions == result.transitions
        assert continuation.updates == result.updates
    finally:
        resumed.logger.close()


def _vision_spec(tmp_path: Path) -> RunSpec:
    config = yaml.safe_load(_trackmania_ppo_config(vision=True))
    config["artifacts_dir"] = str(tmp_path)
    config.pop("evaluation")
    components = config["components"]
    components.pop("evaluator")
    components["environment"] = {"class_path": f"{__name__}:ImageEnvironmentFactory"}
    components["model_factory"]["kwargs"] = {"hidden_dim": 8}
    components["feature_pipeline"]["kwargs"] = {"config": {"width": 8, "height": 8}}
    components["replay_store"]["kwargs"] = {"capacity": 8}
    components["learner"]["kwargs"].update(update_epochs=1, minibatch_size=4)
    config["training"].update(total_transitions=8, sequence_length=4, checkpoint_interval_updates=1)
    return RunSpec.model_validate(config)


def test_vision_ppo_trains_and_resumes_from_a_midrun_checkpoint(tmp_path: Path) -> None:
    spec = _vision_spec(tmp_path)
    run = resolve_run(spec)
    try:
        result = Trainer(run).train()
        final = run.checkpoint_codec.load(result.checkpoints[-1])
    finally:
        run.logger.close()
    assert result.updates == 2
    assert result.transitions == 8
    assert final["learner"]["processed_transitions"] == 8
    resumed = resolve_run(spec)
    try:
        continuation = Trainer(resumed, resume_checkpoint=result.checkpoints[0]).train()
        assert continuation.updates == 2
        assert continuation.transitions == 8
        assert resumed.learner.state_dict()["processed_transitions"] == 8
        observation = resumed.feature_pipeline.transform_observation(
            np.zeros((8, 8, 3), dtype=np.uint8)
        )
        assert np.isfinite(resumed.learner.policy().act(observation)).all()
    finally:
        resumed.logger.close()


@pytest.mark.parametrize(
    ("issued_history", "capture_mode"),
    [(False, "fixed"), (True, "window")],
)
def test_camera_config_preserves_reward_discount_validation_and_track_checks(
    tmp_path: Path,
    *,
    issued_history: bool,
    capture_mode: str,
) -> None:
    config = yaml.safe_load(_trackmania_ppo_config(vision=True))
    config["artifacts_dir"] = str(tmp_path / "artifacts")
    config["components"]["environment"]["kwargs"].update(
        include_telemetry=issued_history, include_command_history=issued_history
    )
    if capture_mode == "window":
        config["components"]["environment"]["kwargs"].pop("capture", None)
        config["components"]["environment"]["kwargs"]["window_capture"] = {}
    config["components"]["environment"]["kwargs"]["config"]["reward_gamma"] = 0.5
    with pytest.raises(ValueError, match="reward_gamma"):
        resolve_run(RunSpec.model_validate(config), base_dir=tmp_path)
    config_path = tmp_path / "run.yaml"
    config_path.write_text(yaml.safe_dump(config))
    factory = _trackmania_factory(config_path)
    assert factory.config.geometry_path == tmp_path / "assets" / "my-map.geometry.npz"
