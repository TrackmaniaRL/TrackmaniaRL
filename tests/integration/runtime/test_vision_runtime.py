from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from tests.integration.runtime._sensor_matrix import (
    OFF_POLICY,
    assert_action,
    assert_initialized_encoder,
    assert_transfer_record,
    compact_model,
    trained_vision_checkpoint,
)
from tests.integration.runtime.core_runtime_support import assert_sensor_training
from trackmaniarl.commands.assets import _trackmania_factory
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.core.training.trainer import Trainer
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
        assert_action(action)
        self.step_count += 1
        image = np.full((8, 8, 3), self.step_count * 20, dtype=np.uint8)
        return image, 1.0, False, self.step_count == 3, {}

    def close(self) -> None:
        pass


class ImageEnvironmentFactory:
    def create(self, *, seed: int, evaluation_map: Any = None) -> ImageEnvironment:
        return ImageEnvironment()


@pytest.fixture(scope="module")
def vision_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("vision-bc")
    path = root / "encoder.pt"
    return trained_vision_checkpoint(path, _off_policy_spec(root, "q", path))


def test_off_policy_vision_update_train_and_resume(
    tmp_path: Path, subtests: pytest.Subtests, vision_checkpoint: Path
) -> None:
    for algorithm in OFF_POLICY:
        with subtests.test(algorithm=algorithm):
            spec = _off_policy_spec(tmp_path / algorithm, algorithm, vision_checkpoint)
            assert_initialized_encoder(spec, vision_checkpoint, algorithm)
            run_dir = assert_sensor_training(spec, ("convolution",))
            assert_transfer_record(run_dir, vision_checkpoint)


def _off_policy_spec(tmp_path: Path, algorithm: str, checkpoint: Path) -> RunSpec:
    config = yaml.safe_load(_trackmania_vision_config(algorithm))
    config["artifacts_dir"] = str(tmp_path)
    config.pop("evaluation")
    components = config["components"]
    components.pop("evaluator")
    components["environment"] = {"class_path": f"{__name__}:ImageEnvironmentFactory"}
    components["feature_pipeline"]["kwargs"] = {"config": {"width": 8, "height": 8}}
    components["replay_store"]["kwargs"] = {"capacity": 16}
    compact_model(components, algorithm)
    components["learner"]["kwargs"]["model_initialization_checkpoint"] = str(checkpoint)
    config["training"].update(
        total_transitions=8,
        batch_size=2,
        n_step=1,
        warmup_transitions=2,
        updates_per_transition=1.0,
        checkpoint_interval_updates=2,
    )
    return RunSpec.model_validate(config)


def _vision_spec(tmp_path: Path, checkpoint: Path) -> RunSpec:
    config = yaml.safe_load(_trackmania_ppo_config(vision=True))
    config["artifacts_dir"] = str(tmp_path)
    config.pop("evaluation")
    components = config["components"]
    components.pop("evaluator")
    components["environment"] = {"class_path": f"{__name__}:ImageEnvironmentFactory"}
    compact_model(components, "ppo")
    components["feature_pipeline"]["kwargs"] = {"config": {"width": 8, "height": 8}}
    components["replay_store"]["kwargs"] = {"capacity": 8}
    components["learner"]["kwargs"]["model_initialization_checkpoint"] = str(checkpoint)
    config["training"].update(total_transitions=8, sequence_length=4, checkpoint_interval_updates=1)
    return RunSpec.model_validate(config)


def test_vision_ppo_trains_and_resumes_from_a_midrun_checkpoint(
    tmp_path: Path, vision_checkpoint: Path
) -> None:
    spec = _vision_spec(tmp_path, vision_checkpoint)
    assert_initialized_encoder(spec, vision_checkpoint, "ppo")
    run = resolve_run(spec)
    try:
        result = Trainer(run).train()
        final = run.checkpoint_codec.load(result.checkpoints[-1])
        assert_transfer_record(run.run_dir, vision_checkpoint)
        learner: Any = run.learner
        grad = learner.model.actor.encoder.convolution[0].weight.grad
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert torch.count_nonzero(grad)
    finally:
        run.logger.close()
    assert result.updates == 2
    assert result.transitions == 8
    assert final["learner"]["processed_transitions"] == 8
    resumed = resolve_run(spec.model_copy(update={"run_id": "continued"}))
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


def test_camera_config_preserves_reward_discount_validation_and_track_checks(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    template = yaml.safe_load(_trackmania_ppo_config(vision=True))
    template["artifacts_dir"] = str(tmp_path / "artifacts")
    template["components"]["environment"]["kwargs"]["config"]["reward_gamma"] = 0.5
    for mode in ("fixed", "window"):
        with subtests.test(capture=mode):
            config = deepcopy(template)
            options = config["components"]["environment"]["kwargs"]
            options.update(
                include_telemetry=mode == "window", include_command_history=mode == "window"
            )
            if mode == "window":
                options.pop("capture")
                options["window_capture"] = {}
            with pytest.raises(ValueError, match="reward_gamma"):
                resolve_run(RunSpec.model_validate(config), base_dir=tmp_path)
            config_path = tmp_path / f"{mode}.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            factory = _trackmania_factory(config_path)
            assert factory.config.geometry_path == tmp_path / "assets" / "my-map.geometry.npz"
