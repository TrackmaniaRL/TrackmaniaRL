from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.core.runtime.validation import validate_resolved_run
from trackmaniarl.core.training.trainer import Trainer
from trackmaniarl.trackmania.reward.points import save_reward_points
from trackmaniarl.trackmania.vision.driving import DrivingVisionFeaturePipeline


class DrivingEnvironment:
    def __init__(self) -> None:
        self.step_count = 0
        self.raw = DrivingVisionFeaturePipeline().synthetic_observation()

    def reset(self, *, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        self.step_count = 0
        self.raw["telemetry"][3] = 0
        return self.raw, {}

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        assert 0 <= int(action) < 78
        self.step_count += 1
        self.raw["images"][:] = self.step_count * 10
        self.raw["telemetry"][3] = self.step_count * 50
        self.raw["telemetry"][9] = self.step_count
        self.raw["telemetry"][30] = int(action) / 78
        return self.raw, float(self.step_count) / 10, self.step_count == 16, False, {}

    def close(self) -> None:
        pass


class DrivingFactory:
    def create(self, *, seed: int, evaluation_map: Any = None) -> DrivingEnvironment:
        return DrivingEnvironment()


def _config(tmp_path: Path) -> dict[str, Any]:
    fixture = Path(__file__).resolve().parents[3] / "examples" / "camera-gru-iqn.yaml"
    config = yaml.safe_load(fixture.read_text(encoding="utf-8"))
    map_path = tmp_path / "campaign1.Map.Gbx"
    map_path.write_bytes(b"test map")
    points_path = tmp_path / "campaign1.reward.npz"
    save_reward_points(
        points_path,
        np.array([[0, 0, 0], [0, 0, 100]], dtype=np.float32),
        map_uid="campaign1",
        map_path=map_path,
    )
    config["evaluation"]["maps"][0].update(
        map_path=str(map_path), reward_points_path=str(points_path), expected_map_uid="campaign1"
    )
    config["artifacts_dir"] = str(tmp_path / "artifacts")
    components = config["components"]
    components["environment"] = {"class_path": f"{__name__}:DrivingFactory"}
    components["learner"]["kwargs"].update(
        burn_in=2, execution={"device": "cpu", "precision": "float32"}
    )
    components["replay_store"]["kwargs"]["capacity"] = 64
    config["training"].update(
        total_transitions=32,
        max_episode_steps=16,
        batch_size=2,
        sequence_length=8,
        warmup_transitions=12,
        checkpoint_interval_updates=2,
        updates_per_transition=0.25,
    )
    return config


def test_camera_vehicle_gru_updates_trains_and_resumes(tmp_path: Path) -> None:
    torch.set_num_threads(2)
    spec = RunSpec.model_validate(_config(tmp_path))
    validation = resolve_run(spec)
    try:
        metrics = validate_resolved_run(validation)
        assert all(np.isfinite(value) for value in metrics.values())
    finally:
        validation.logger.close()
    run = resolve_run(spec)
    try:
        result = Trainer(run).train()
        assert result.transitions == 32
        assert result.updates > 0
        for branch in (
            run.learner.model.encoder.convolution,
            run.learner.model.encoder.vehicle,
            run.learner.model.temporal,
        ):
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in branch.parameters())
        stored = run.replay_store.get(run.replay_store.available_ids()[:1])[0]
        assert np.asarray(stored.observation["images"]).dtype == np.uint8
    finally:
        run.logger.close()
    resumed = resolve_run(spec)
    try:
        continuation = Trainer(resumed, resume_checkpoint=result.checkpoints[-1]).train()
        assert continuation.transitions == result.transitions
        assert continuation.updates == result.updates
    finally:
        resumed.logger.close()


def test_validation_provides_complete_expert_and_online_sequences(tmp_path: Path) -> None:
    torch.set_num_threads(2)
    config = _config(tmp_path)
    config["components"]["sampler"]["kwargs"] = {
        "expert_demo_time_s": 30,
        "expert_fraction": 0.5,
    }
    run = resolve_run(RunSpec.model_validate(config))
    try:
        metrics = validate_resolved_run(run)
        assert metrics["replay/expert_demo_sample_fraction"] == 0.5
        assert np.isfinite(metrics["loss/total"])
    finally:
        run.logger.close()
