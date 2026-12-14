from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from tests.integration.runtime._sensor_matrix import ALGORITHMS, assert_action, compact_model
from tests.integration.runtime.core_runtime_support import assert_sensor_training
from tests.unit.trackmania._lidar_fixtures import _asset
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.project.scaffold_run_templates import _trackmania_sensor_config


class SensorEnvironment:
    def __init__(self, *, fusion: bool) -> None:
        self.fusion = fusion
        self.steps = 0

    def _observation(self) -> Any:
        telemetry = np.zeros(33, dtype=np.float32)
        telemetry[12] = 1
        telemetry[3] = self.steps * 50
        if not self.fusion:
            return telemetry
        return {
            "telemetry": telemetry,
            "images": np.full((8, 8, 3), 40 + self.steps * 10, dtype=np.uint8),
        }

    def reset(self, *, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        self.steps = 0
        return self._observation(), {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        self.steps += 1
        assert_action(action)
        return self._observation(), 1.0, False, self.steps == 3, {}

    def close(self) -> None:
        pass


class SensorEnvironmentFactory:
    def __init__(self, *, fusion: bool) -> None:
        self.fusion = fusion

    def create(self, *, seed: int) -> SensorEnvironment:
        return SensorEnvironment(fusion=self.fusion)


def test_sensor_update_train_and_resume(tmp_path: Path, subtests: pytest.Subtests) -> None:
    geometry = _asset(tmp_path)
    for algorithm, fusion in product(ALGORITHMS, (False, True)):
        with subtests.test(algorithm=algorithm, fusion=fusion):
            config = yaml.safe_load(_trackmania_sensor_config(algorithm, fusion=fusion))
            config["artifacts_dir"] = str(tmp_path / config["run_id"])
            spec = _sensor_spec(config, geometry, algorithm)
            branches = ("vision.convolution", "lidar.sensor") if fusion else ("sensor",)
            assert_sensor_training(spec, branches)


def _sensor_spec(config: dict[str, Any], geometry: Path, algorithm: str) -> RunSpec:
    fusion = "lidar" in config["components"]["feature_pipeline"]["kwargs"]
    config.pop("evaluation")
    components = config["components"]
    components.pop("evaluator")
    pipeline = components["feature_pipeline"]["kwargs"]
    lidar = pipeline["lidar" if fusion else "config"]
    lidar.update(geometry_path=str(geometry), expected_map_uid="trackmaniarl-test")
    if fusion:
        pipeline["vision"] = {"width": 8, "height": 8}
    components["environment"] = {
        "class_path": f"{__name__}:SensorEnvironmentFactory",
        "kwargs": {"fusion": fusion},
    }
    components["replay_store"]["kwargs"] = {"capacity": 16}
    compact_model(components, algorithm)
    config["training"].update(
        total_transitions=8,
        batch_size=1 if algorithm == "ppo" else 2,
        sequence_length=4 if algorithm == "ppo" else 1,
        n_step=1,
        warmup_transitions=2,
        updates_per_transition=0.5,
        checkpoint_interval_updates=1,
    )
    return RunSpec.model_validate(config)
