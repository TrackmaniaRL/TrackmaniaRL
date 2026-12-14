from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import import_symbol, resolve_run
from trackmaniarl.models.contracts import RiskSpec, ValuePhase
from trackmaniarl.models.factory import CompositeValueModelFactory
from trackmaniarl.models.loading import (
    WarmStartOptions,
    warm_start_actor_critic,
    warm_start_composite_model,
)
from trackmaniarl.models.temporal import GruTemporalCore
from trackmaniarl.project.scaffold_run_templates import (
    _trackmania_bc_lidar_config,
    _trackmania_bc_vision_config,
    _trackmania_config,
    _trackmania_sensor_config,
    _trackmania_vision_config,
)
from trackmaniarl.trackmania.features.lidar_config import LidarFeatureConfig
from trackmaniarl.trackmania.features.transfer import sensor_metadata
from trackmaniarl.trackmania.imitation_learning import (
    BehaviorCloningLearner,
    LidarBehaviorCloningModelFactory,
)
from trackmaniarl.trackmania.imitation_learning.vision.model import (
    VisionBehaviorCloningModelFactory,
)
from trackmaniarl.trackmania.vision import VisionConfig


def test_bc_encoder_warm_start_is_supported_and_failure_is_atomic(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for sensor in ("lidar", "vision"):
        with subtests.test(sensor=sensor):
            _check_encoder_warm_start(tmp_path / f"{sensor}.pt", vision=sensor == "vision")


def _check_encoder_warm_start(checkpoint: Path, *, vision: bool) -> None:
    factory = (
        VisionBehaviorCloningModelFactory((0, 36, 72))
        if vision
        else LidarBehaviorCloningModelFactory(
            action_ids=(0, 36, 72), telemetry_dim=20, spatial_bins=0
        )
    )
    learner = BehaviorCloningLearner()
    learner.setup({"seed": 17, "model_factory": factory})
    metadata = {"sensor_contract": {"version": 1, "vision": vision}}
    TorchCheckpointCodec().save(
        {
            **metadata,
            "schema_version": "trackmaniarl-bc-policy-v2",
            "learner": learner.state_dict(),
        },
        checkpoint,
    )
    config = yaml.safe_load(_trackmania_vision_config() if vision else _trackmania_config())
    model = CompositeValueModelFactory(**config["components"]["model_factory"]["kwargs"]).build()
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    with pytest.raises(ValueError, match="required tensors"):
        warm_start_composite_model(
            model, checkpoint, WarmStartOptions(required_tensors=("absent",), metadata=metadata)
        )
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    report = warm_start_composite_model(model, checkpoint, WarmStartOptions(metadata=metadata))
    assert set(report.matched) == {k for k in before if k.startswith("encoder.")}
    assert report.matched
    assert all(name.startswith(("encoder.", "temporal.")) for name in report.matched)
    source = learner.state_dict()["model"]
    for name in report.matched:
        torch.testing.assert_close(model.state_dict()[name], source[name], rtol=0, atol=0)
    for name, value in model.state_dict().items():
        if name.startswith(("head.", "strategy.")):
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    valid = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    poisoned = deepcopy(learner.state_dict())
    name = next(name for name in report.matched if poisoned["model"][name].is_floating_point())
    poisoned["model"][name].fill_(float("nan"))
    TorchCheckpointCodec().save(
        {**metadata, "schema_version": "trackmaniarl-bc-policy-v2", "learner": poisoned},
        checkpoint,
    )
    with pytest.raises(ValueError, match="non-finite"):
        warm_start_composite_model(model, checkpoint, WarmStartOptions(metadata=metadata))
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, valid[name], rtol=0, atol=0)


def _factory(spec: RunSpec) -> Any:
    factory = spec.components.model_factory
    assert factory is not None
    return import_symbol(factory.class_path)(**factory.kwargs)


def _save_policy(spec: RunSpec, path: Path, contract: dict[str, Any]) -> dict[str, torch.Tensor]:
    learner = BehaviorCloningLearner(execution={"device": "cpu"})
    learner.setup({"seed": 17, "model_factory": _factory(spec)})
    state = learner.state_dict()
    TorchCheckpointCodec().save(
        {**contract, "schema_version": "trackmaniarl-bc-policy-v2", "learner": state}, path
    )
    return dict(state["model"])


def test_bc_action_priors_preserve_preferences_or_reject_incompatible_heads(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    checkpoint = tmp_path / "vision.pt"
    spec = RunSpec.model_validate(yaml.safe_load(_trackmania_bc_vision_config()))
    metadata = sensor_metadata(spec, images=VisionConfig().model_dump(mode="json"))
    state = _save_policy(spec, checkpoint, metadata)
    unchecked = dict(TorchCheckpointCodec().load(checkpoint))
    del unchecked["sensor_contract"]
    unverified = tmp_path / "no-contract.pt"
    TorchCheckpointCodec().save(unchecked, unverified)
    malformed = []
    for key, dtype in (("head.weight", torch.int64), ("head.bias", torch.bool)):
        payload = TorchCheckpointCodec().load(checkpoint)
        payload["learner"]["model"][key] = state[key].to(dtype)
        path = tmp_path / f"bad-{key}.pt"
        TorchCheckpointCodec().save(payload, path)
        malformed.append(path)
    features = torch.randn(4, 256)
    logits = torch.nn.functional.linear(features, state["head.weight"], state["head.bias"])
    for algorithm in ("q", "qr", "iqn", "fqf", "sd-sac", "sac"):
        with subtests.test(algorithm=algorithm):
            target = RunSpec.model_validate(yaml.safe_load(_trackmania_vision_config(algorithm)))
            model = _factory(target).build()
            actor = hasattr(model, "actor")
            options = WarmStartOptions(
                submodules=("actor",) if actor else ("encoder", "temporal"),
                metadata=metadata,
                action_prior=True,
            )
            load = warm_start_actor_critic if actor else warm_start_composite_model
            before = deepcopy(model.state_dict())
            with pytest.raises(ValueError, match="sensor_contract"):
                load(model, unverified, options)
            with pytest.raises(ValueError, match="action IDs"):
                load(
                    model,
                    checkpoint,
                    replace(
                        options, metadata={**metadata, "action_ids": list(reversed(range(78)))}
                    ),
                )
            with pytest.raises(ValueError, match="sensor_contract"):
                load(model, checkpoint, replace(options, metadata={"sensor_contract": {}}))
            if not actor:
                for path in malformed:
                    with pytest.raises(ValueError, match="classifier dtype"):
                        load(model, path, options)
            if algorithm == "sac":
                with pytest.raises(ValueError, match="continuous"):
                    load(model, checkpoint, options)
            torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)
            if algorithm == "sac":
                continue
            load(model, checkpoint, options)
            if actor:
                torch.testing.assert_close(model.actor.logits(features), logits)
            else:
                support = model.support(features, ValuePhase.EVALUATE)
                q = model.expected_all_actions(features, support, RiskSpec())
                torch.testing.assert_close(q.argmax(-1), logits.argmax(-1))


def test_bc_transfer_copies_each_sensor_branch_independently(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for fusion in (False, True):
        with subtests.test(fusion=fusion):
            _check_sensor_branches(tmp_path, subtests, fusion=fusion)


def _check_sensor_branches(tmp_path: Path, subtests: pytest.Subtests, *, fusion: bool) -> None:
    checkpoint = tmp_path / f"lidar-{fusion}.pt"
    source = _trackmania_bc_vision_config(fusion=True) if fusion else _trackmania_bc_lidar_config()
    spec = RunSpec.model_validate(yaml.safe_load(source))
    images = VisionConfig().model_dump(mode="json") if fusion else None
    lidar = LidarFeatureConfig("geometry.npz", mask_current_control_inputs=True)
    metadata = sensor_metadata(spec, images=images, lidar=lidar)
    state = _save_policy(spec, checkpoint, metadata)
    for algorithm in ("q", "qr", "iqn", "fqf", "sac", "tqc", "redq", "sd-sac", "ppo"):
        with subtests.test(fusion=fusion, algorithm=algorithm):
            target = RunSpec.model_validate(
                yaml.safe_load(_trackmania_sensor_config(algorithm, fusion=fusion))
            )
            kwargs = target.components.feature_pipeline.kwargs
            config = LidarFeatureConfig(**kwargs["lidar" if fusion else "config"])
            active = sensor_metadata(target, images=images, lidar=config)
            model = _factory(target).build()
            actor = hasattr(model, "actor")
            options = WarmStartOptions(
                submodules=("actor", "critics") if actor else ("encoder", "temporal"),
                metadata=active,
            )
            load = warm_start_actor_critic if actor else warm_start_composite_model
            report = load(model, checkpoint, options)
            tensors = model.state_dict()
            branches = 1 if not actor else 2 if algorithm == "ppo" else 3
            if hasattr(model, "critics"):
                branches = 1 + len(model.critics)
            expected = {
                k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")
            }
            assert len(report.matched) == branches * len(expected)
            for name, value in expected.items():
                keys = [k for k in report.matched if k.endswith("." + name)]
                assert len(keys) == branches
                if value.numel():
                    assert len({tensors[k].data_ptr() for k in keys}) == branches
                for key in keys:
                    torch.testing.assert_close(tensors[key], value, atol=0, rtol=0)


def test_sensor_contract_distinguishes_capture_and_decision_cadence() -> None:
    config = yaml.safe_load(_trackmania_vision_config("q"))
    kwargs = config["components"]["environment"]["kwargs"]
    kwargs["config"]["decision_interval_ms"] = None
    kwargs["config"]["action_repeat_frames"] = 1
    kwargs.pop("capture")
    images = VisionConfig().model_dump(mode="json")
    first = sensor_metadata(RunSpec.model_validate(config), images=images)
    kwargs["config"]["action_repeat_frames"] = 4
    second = sensor_metadata(RunSpec.model_validate(config), images=images)
    assert first != second
    kwargs["window_capture"] = {}
    assert sensor_metadata(RunSpec.model_validate(config), images=images) != second


def test_bc_transfer_requires_computed_metadata_and_matching_temporal_core(tmp_path: Path) -> None:
    checkpoint = tmp_path / "vision.pt"
    spec = RunSpec.model_validate(yaml.safe_load(_trackmania_bc_vision_config()))
    metadata = sensor_metadata(spec, images=VisionConfig().model_dump(mode="json"))
    _save_policy(spec, checkpoint, metadata)
    config = yaml.safe_load(_trackmania_vision_config("q"))
    config["components"]["learner"]["kwargs"].update(
        model_initialization_checkpoint=str(checkpoint), warm_start_metadata=metadata
    )
    config.pop("evaluation")
    for name in ("environment", "evaluator"):
        config["components"].pop(name)
    with pytest.raises(ValueError, match="computed from"):
        resolve_run(RunSpec.model_validate(config), base_dir=tmp_path)
    model = _factory(RunSpec.model_validate(config)).build()
    model.temporal = GruTemporalCore(256, 256)
    with pytest.raises(ValueError, match="matching temporal core"):
        warm_start_composite_model(
            model, checkpoint, WarmStartOptions(("encoder",), metadata=metadata, action_prior=True)
        )


def test_bc_transfer_preserves_configured_index_sets_atomically(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    checkpoint = tmp_path / "lidar.pt"
    config = yaml.safe_load(_trackmania_bc_lidar_config())
    config["components"]["model_factory"]["kwargs"]["masked_telemetry_indices"] = [5, 4]
    _save_policy(RunSpec.model_validate(config), checkpoint, {"sensor_contract": {"version": 1}})
    for algorithm in ("q", "sac"):
        with subtests.test(algorithm=algorithm):
            _check_telemetry_mask(checkpoint, algorithm)


def _check_telemetry_mask(checkpoint: Path, algorithm: str) -> None:
    config = yaml.safe_load(_trackmania_sensor_config(algorithm, fusion=False))
    encoder = config["components"]["model_factory"]["kwargs"]["encoder"]["kwargs"]["config"]
    encoder["masked_telemetry_indices"] = [4, 5]
    model = _factory(RunSpec.model_validate(config)).build()
    actor = algorithm == "sac"
    options = WarmStartOptions(
        ("actor", "critics") if actor else ("encoder", "temporal"),
        metadata={"sensor_contract": {"version": 1}},
    )
    load = warm_start_actor_critic if actor else warm_start_composite_model
    before = deepcopy(model.state_dict())
    for bad in ([4, 6], [4, 20], [4, -1], [4, 4]):
        payload = TorchCheckpointCodec().load(checkpoint)
        payload["learner"]["model"]["encoder.masked_telemetry_indices"] = torch.tensor(bad)
        invalid = checkpoint.with_name(f"invalid-{algorithm}.pt")
        TorchCheckpointCodec().save(payload, invalid)
        with pytest.raises(ValueError, match="masked_telemetry_indices"):
            load(model, invalid, options)
        torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)
    load(model, checkpoint, options)
    masks = [v for k, v in model.state_dict().items() if k.endswith("masked_telemetry_indices")]
    assert len(masks) == (3 if actor else 1)
    assert all(mask.tolist() == [4, 5] for mask in masks)


def test_bc_restore_rejects_mismatched_mask_before_updating_parameters() -> None:
    learner = BehaviorCloningLearner(execution={"device": "cpu"})
    factory = LidarBehaviorCloningModelFactory(
        action_ids=(0, 36, 72), masked_telemetry_indices=(4,)
    )
    learner.setup({"seed": 17, "model_factory": factory})
    original = deepcopy(learner.state_dict())
    corrupt = deepcopy(original)
    corrupt["model"]["head.bias"].add_(100.0)
    corrupt["model"]["encoder.masked_telemetry_indices"].fill_(5)
    with pytest.raises(ValueError, match="masked_telemetry_indices"):
        learner.load_state_dict(corrupt)
    torch.testing.assert_close(learner.state_dict()["model"], original["model"], rtol=0, atol=0)
