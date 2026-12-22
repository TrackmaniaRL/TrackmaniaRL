from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from tests.integration.trackmania.workflow_fixtures import base_config, save_config
from trackmaniarl.cli import entrypoint
from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.project.scaffold_run_templates import _trackmania_bc_vision_config
from trackmaniarl.trackmania.geometry import BoundaryGeometry
from trackmaniarl.trackmania.imitation_learning import BehaviorCloningLearner, RecoveryContract
from trackmaniarl.trackmania.imitation_learning.vision.dataset import (
    VisionDemonstration,
    VisionLapLoadRequest,
    load_vision_behavior_cloning_laps,
    load_vision_demonstration,
    save_vision_demonstration,
)
from trackmaniarl.trackmania.imitation_learning.vision.model import (
    VisionBehaviorCloningModel,
    VisionBehaviorCloningPipeline,
)
from trackmaniarl.trackmania.vision.environment import VisionEnvironmentFactory


def _config(tmp_path: Path, *, previous_action: bool) -> dict[str, Any]:
    base = base_config(tmp_path)
    config: dict[str, Any] = yaml.safe_load(_trackmania_bc_vision_config())
    config["artifacts_dir"] = str(tmp_path / "artifacts")
    config["evaluation"] = base["evaluation"]
    components = config["components"]
    components["environment"]["kwargs"]["config"] = base["components"]["environment"]["kwargs"][
        "config"
    ]
    components["environment"]["kwargs"]["config"]["compact_action_ids"] = [0, 36, 72]
    components["model_factory"]["kwargs"].update(
        action_ids=[0, 36, 72],
        config={"hidden_dim": 8, "previous_action_conditioning": previous_action},
    )
    components["feature_pipeline"]["kwargs"] = {"config": {"width": 8, "height": 8}}
    components["learner"]["kwargs"].update(
        max_steps=2, validation_interval=1, execution={"device": "cpu"}
    )
    config["training"].update(batch_size=2, max_episode_steps=4)
    return config


def _episode(geometry: BoundaryGeometry, seed: int) -> VisionDemonstration:
    return VisionDemonstration(
        np.random.default_rng(seed).integers(0, 256, (4, 8, 8, 3), dtype=np.uint8),
        np.array([0, 36, 72, 36]),
        np.array([0.0, 10.0, 20.0, 30.0]),
        RecoveryContract(geometry.map_uid, geometry.sha256, 1, 10.0, "frame_start"),
        0.04,
    )


class _ImageRollout:
    def __init__(self, *, fusion: bool = False) -> None:
        self.steps = 0
        self.closed = False
        self.fusion = fusion

    def _observation(self, image: Any) -> Any:
        if not self.fusion:
            return image
        telemetry = np.zeros(33, dtype=np.float32)
        telemetry[12] = 1
        telemetry[3] = self.steps * 10
        return {"telemetry": telemetry, "images": image}

    def reset(self, *, seed: int | None = None) -> tuple[Any, dict[str, Any]]:
        self.steps = 0
        return self._observation(np.zeros((8, 8, 3), dtype=np.uint8)), {}

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        assert 0 <= action < 3
        self.steps += 1
        return (
            self._observation(np.full((8, 8, 3), self.steps, dtype=np.uint8)),
            1.0,
            self.steps == 4,
            False,
            {
                "termination_reason": "finished" if self.steps == 4 else "",
                "race_time_ms": self.steps * 10.0,
                "progress_pct": self.steps * 25.0,
            },
        )

    def close(self) -> None:
        self.closed = True


def test_camera_bc_cli_train_resume_and_benchmark(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for mode, previous_action in (("camera", False), ("fusion", True)):
        with subtests.test(mode=mode, previous_action=previous_action):
            root = tmp_path / mode
            root.mkdir()
            config = _config(root, previous_action=previous_action)
            with pytest.MonkeyPatch.context() as patch:
                _check_camera_bc_cli(root, patch, config, fusion=mode == "fusion")


def _check_camera_bc_cli(  # noqa: PLR0913 - isolated test resources and input mode
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: dict[str, Any], *, fusion: bool
) -> None:
    if fusion:
        components = config["components"]
        components["environment"]["kwargs"]["include_telemetry"] = True
        components["model_factory"]["kwargs"]["config"]["lidar"] = {
            "hidden_dim": 8,
            "output_dim": 8,
        }
        components["feature_pipeline"] = {
            "class_path": (
                "trackmaniarl.trackmania.imitation_learning.vision.model:"
                "LidarVisionBehaviorCloningPipeline"
            ),
            "kwargs": {
                "lidar": {
                    "geometry_path": config["evaluation"]["maps"][0]["geometry_path"],
                    "mask_current_control_inputs": True,
                },
                "vision": {"width": 8, "height": 8},
            },
        }
    path = save_config(tmp_path, config)
    geometry = BoundaryGeometry(config["evaluation"]["maps"][0]["geometry_path"])
    demos = tmp_path / "demos"
    demos.mkdir()
    for index in range(3):
        episode = _episode(geometry, index)
        if fusion:
            telemetry = np.zeros((4, 33), dtype=np.float32)
            telemetry[:, 12] = 1
            telemetry[:, 3] = episode.timestamps_ms
            episode = replace(episode, telemetry=telemetry)
        save_vision_demonstration(demos / f"{index}.npz", episode)
    entrypoint(["validate", str(path)])
    run = resolve_run(RunSpec.from_yaml(path), base_dir=tmp_path)
    try:
        run.learner.setup({"seed": 0, "model_factory": run.model_factory})
        assert isinstance(run.learner, BehaviorCloningLearner)
        assert isinstance(run.learner.model, VisionBehaviorCloningModel)
        initial = {
            name: p.detach().clone() for name, p in run.learner.model.encoder.named_parameters()
        }
    finally:
        run.logger.close()
    original_save = TorchCheckpointCodec.save

    def save_with_midrun_snapshot(self: Any, state: Any, target: Any) -> None:
        original_save(self, state, target)
        if (
            state.get("schema_version") == "trackmaniarl-bc-training-v2"
            and state["training"]["step"] == 1
        ):
            original_save(self, state, Path(target).with_name("midrun.pt"))

    monkeypatch.setattr(TorchCheckpointCodec, "save", save_with_midrun_snapshot)
    augmentation = [] if fusion else ["--horizontal-flip-augmentation"]
    entrypoint(["bc-train", str(path), "--demo", str(demos), *augmentation])
    checkpoint = next((tmp_path / "artifacts").rglob("bc-latest.pt"))
    state = TorchCheckpointCodec().load(checkpoint)
    assert state["training"]["step"] == 2
    for branch in ("vision.", "lidar.") if fusion else ("convolution.",):
        assert any(
            name.startswith(branch)
            and not torch.equal(value, state["learner"]["model"]["encoder." + name])
            for name, value in initial.items()
        )
    manifest = json.loads((checkpoint.parent.parent / "bc-dataset-manifest.json").read_text())
    training = {source.split("#")[0] for source in manifest["training_sources"]}
    assert training.isdisjoint(manifest["validation_sources"])
    entrypoint(
        [
            "bc-train",
            str(path),
            "--demo",
            str(demos),
            *augmentation,
            "--resume",
            str(checkpoint.with_name("midrun.pt")),
        ]
    )
    restored = TorchCheckpointCodec().load(checkpoint)
    for key, value in state["learner"]["model"].items():
        torch.testing.assert_close(value, restored["learner"]["model"][key], rtol=0, atol=0)
    environment = _ImageRollout(fusion=fusion)
    monkeypatch.setattr(VisionEnvironmentFactory, "create", lambda *a, **kw: environment)
    selected = checkpoint.with_name("bc-best-validation.pt")
    benchmark = ["bc-benchmark", str(path), str(selected), "--trials", "2", "--report-only"]
    saved = TorchCheckpointCodec().load(selected)
    for field, reason in (("sensor_contract", "sensor contract"), ("actions", "action IDs")):
        bad = TorchCheckpointCodec().load(selected)
        if field == "actions":
            bad["learner"]["policy_action_ids"] = list(
                reversed(saved["learner"]["policy_action_ids"])
            )
        else:
            bad[field] = {}
        invalid = tmp_path / f"bad-{field}.pt"
        TorchCheckpointCodec().save(bad, invalid)
        with pytest.raises(ValueError, match=reason):
            entrypoint([*benchmark[:2], str(invalid), *benchmark[3:]])
        assert environment.steps == 0
    entrypoint(benchmark)
    assert environment.closed


def test_vision_archives_validate_contracts_and_reset_stacks(tmp_path: Path) -> None:
    config = _config(tmp_path, previous_action=False)
    geometry = BoundaryGeometry(config["evaluation"]["maps"][0]["geometry_path"])
    paths = []
    for index in range(3):
        path = tmp_path / f"{index}.npz"
        save_vision_demonstration(path, _episode(geometry, index))
        paths.append(path)
    pipeline = VisionBehaviorCloningPipeline({"width": 8, "height": 8})
    request = VisionLapLoadRequest(paths, pipeline, (0, 36, 72), _episode(geometry, 0).contract)
    laps = load_vision_behavior_cloning_laps(request)
    for lap in laps:
        image = lap.observations[0]["images"]
        torch.testing.assert_close(image[0], image[-1])
        assert lap.labels.tolist() == [0, 1, 2, 1]
    with pytest.raises(FileExistsError):
        save_vision_demonstration(paths[0], _episode(geometry, 0))
    _assert_vision_archive_types(paths[0])
    duplicate = tmp_path / "duplicate.npz"
    save_vision_demonstration(duplicate, load_vision_demonstration(paths[0]))
    with pytest.raises(ValueError, match="duplicate"):
        load_vision_behavior_cloning_laps(
            VisionLapLoadRequest(
                [*paths, duplicate],
                pipeline,
                (0, 36, 72),
                request.contract,
            )
        )
    wrong = RecoveryContract("other-map", geometry.sha256, 1, 10.0, "frame_start")
    with pytest.raises(ValueError, match="contract"):
        load_vision_behavior_cloning_laps(VisionLapLoadRequest(paths, pipeline, (0, 36, 72), wrong))
    with pytest.raises(ValueError, match="compact"):
        load_vision_behavior_cloning_laps(
            VisionLapLoadRequest(paths, pipeline, (0,), request.contract)
        )


def _assert_vision_archive_types(path: Path) -> None:
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    malformed = path.with_name("malformed.npz")
    metadata = json.loads(str(data["metadata"].item()))
    for field, value, message in (
        ("actions", data["actions"].astype(np.float32) + 0.25, "integer"),
        ("timestamps_ms", np.array([0, 10, 9, 30], dtype=np.uint64), "increasing"),
        ("timestamps_ms", np.array([0, 1, 2, float("nan")]), "finite"),
        ("metadata", json.dumps({**metadata, "finish_time_s": True}), "finish time"),
        ("metadata", json.dumps({**metadata, "extra": True}), "metadata"),
    ):
        np.savez(malformed, **{**data, field: value})
        with pytest.raises(ValueError, match=message):
            load_vision_demonstration(malformed)


def test_bc_resume_restores_selected_policy_at_exhausted_budget(tmp_path: Path) -> None:
    config = _config(tmp_path, previous_action=False)
    path = save_config(tmp_path, config)
    geometry = BoundaryGeometry(config["evaluation"]["maps"][0]["geometry_path"])
    demos = tmp_path / "demos"
    demos.mkdir()
    for seed in range(3):
        save_vision_demonstration(demos / f"{seed}.npz", _episode(geometry, seed))
    args = ["bc-train", str(path), "--demo", str(demos)]
    entrypoint(args)
    latest = next((tmp_path / "artifacts").rglob("bc-latest.pt"))
    best = latest.with_name("bc-best-validation.pt")
    codec = TorchCheckpointCodec()
    original = codec.load(best)
    selected = codec.load(latest)["training"]["selection"]["checkpoint_state"]
    for damage in ("swapped", "truncated", "missing"):
        if damage == "swapped":
            changed = codec.load(best)
            changed["learner"]["model"]["head.bias"].add_(100.0)
            codec.save(changed, best)
        elif damage == "truncated":
            best.write_bytes(b"broken")
        else:
            best.unlink()
        entrypoint([*args, "--resume", str(latest)])
        repaired = codec.load(best)
        assert repaired["sensor_contract"] == original["sensor_contract"]
        torch.testing.assert_close(repaired["learner"]["model"], selected["model"], rtol=0, atol=0)
