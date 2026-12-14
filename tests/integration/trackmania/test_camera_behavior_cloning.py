from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

from trackmaniarl.algorithms import DiscreteValueLearner
from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.data import BatchRequest
from trackmaniarl.core.replay import InMemoryReplayStore, PrioritizedSampler
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.models.composite import CompositeValueModel
from trackmaniarl.models.contracts import ValuePhase
from trackmaniarl.models.loading import WarmStartOptions, warm_start_composite_model
from trackmaniarl.trackmania.imitation_learning import class_weights
from trackmaniarl.trackmania.imitation_learning.camera.config import (
    behavior_cloning_config,
    camera_identity,
)
from trackmaniarl.trackmania.imitation_learning.camera.dataset import (
    load_episodes,
    load_recording,
    sequence_batch,
)
from trackmaniarl.trackmania.imitation_learning.camera.export import export_iqn_checkpoint
from trackmaniarl.trackmania.imitation_learning.camera.labels import LABEL_VERSION, window_label
from trackmaniarl.trackmania.imitation_learning.camera.models import DrivingBehaviorCloningModel
from trackmaniarl.trackmania.imitation_learning.camera.recording import recording_contract
from trackmaniarl.trackmania.imitation_learning.camera.training import train_camera_policy
from trackmaniarl.trackmania.reward.points import save_reward_points
from trackmaniarl.trackmania.vision.driving import DrivingVisionFeaturePipeline
from trackmaniarl.trackmania.vision.environment import VisionEnvironmentFactory

CONFIG_FIXTURE = Path(__file__).resolve().parents[3] / "examples" / "camera-gru-iqn.yaml"


def _prepare_config(tmp_path: Path) -> Path:
    config = yaml.safe_load(CONFIG_FIXTURE.read_text(encoding="utf-8"))
    map_path = tmp_path / "map.Map.Gbx"
    map_path.write_bytes(b"synthetic map")
    path = tmp_path / "points.npz"
    save_reward_points(
        path,
        np.array([[0, 0, 0], [0, 0, 100]], dtype=np.float32),
        map_uid="synthetic",
        map_path=map_path,
    )
    config["components"]["environment"]["kwargs"]["config"].update(
        expected_map_uid="synthetic", reward_points_path=str(path)
    )
    config["evaluation"]["maps"][0].update(
        expected_map_uid="synthetic", reward_points_path=str(path), map_path=str(map_path)
    )
    config["artifacts_dir"] = str(tmp_path / "artifacts")
    config = behavior_cloning_config(config)
    config["training"].update(batch_size=2, sequence_length=4)
    config["components"]["model_factory"]["kwargs"]["burn_in"] = 1
    config["components"]["learner"]["kwargs"]["execution"] = {
        "device": "cpu",
        "precision": "float32",
    }
    config_path = tmp_path / "bc.yaml"
    config_path.write_text(yaml.safe_dump(config))
    return config_path


def _prepare(tmp_path: Path) -> tuple[Path, Path]:
    config_path = _prepare_config(tmp_path)
    demos = tmp_path / "demos"
    demos.mkdir()
    contract = recording_contract(config_path)
    for index in range(3):
        frames = np.random.default_rng(index).integers(0, 255, (64, 90, 160, 3), dtype=np.uint8)
        telemetry = np.zeros((64, 33), dtype=np.float32)
        telemetry[:, 3] = 10 + np.arange(64) * 50
        telemetry[:, 12], telemetry[:, 14] = 1, 1
        np.savez_compressed(
            demos / f"lap-{index}.npz",
            frames=frames,
            telemetry=telemetry,
            source_lap_id=f"lap-{index}",
            **_control_windows(telemetry),
            timestamps_ms=telemetry[:, 3],
            finish_time_s=3.25,
            metadata=json.dumps(contract),
        )
    return config_path, demos


def test_recording_contract_requires_canonical_actions_and_measured_fixed_capture(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    path = _prepare_config(tmp_path)
    canonical = recording_contract(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    environment = config["components"]["environment"]
    settings = environment["kwargs"]["config"]
    with subtests.test(actions="explicit canonical order"):
        settings["compact_action_ids"] = list(range(78))
        explicit = tmp_path / "canonical.yaml"
        explicit.write_text(yaml.safe_dump(config), encoding="utf-8")
        assert recording_contract(explicit) == canonical
    for option, message in (
        ("reversed_actions", "canonical"),
        ("issued_commands", "issued commands"),
        ("window_capture", "fixed capture"),
    ):
        with subtests.test(option=option):
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            kwargs = config["components"]["environment"]["kwargs"]
            if option == "reversed_actions":
                kwargs["config"]["compact_action_ids"] = list(reversed(range(78)))
            elif option == "issued_commands":
                kwargs["include_command_history"] = True
            else:
                kwargs.pop("capture")
                kwargs["window_capture"] = {}
            invalid = tmp_path / f"{option}.yaml"
            invalid.write_text(yaml.safe_dump(config), encoding="utf-8")
            with pytest.raises(ValueError, match=message):
                recording_contract(invalid)


def _export_config(tmp_path: Path) -> Path:
    config = yaml.safe_load(CONFIG_FIXTURE.read_text(encoding="utf-8"))
    config.pop("evaluation")
    config["components"].pop("evaluator")
    config["artifacts_dir"] = str(tmp_path / "artifacts")
    config["components"]["learner"]["kwargs"]["execution"]["device"] = "cpu"
    path = tmp_path / "rl.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def _export_checkpoint(path: Path, model: DrivingBehaviorCloningModel) -> Path:
    checkpoint = path.with_name("bc.pt")
    TorchCheckpointCodec().save(
        {
            "schema_version": "trackmaniarl-bc-policy-v2",
            "label_estimator": LABEL_VERSION,
            "camera_identity": camera_identity(RunSpec.from_yaml(path)),
            "learner": {
                "schema_version": "trackmaniarl-bc-checkpoint-v2",
                "policy_action_ids": model.action_ids,
                "model": model.state_dict(),
            },
        },
        checkpoint,
    )
    return checkpoint


def test_camera_export_rejects_incompatible_inputs_before_publishing(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    with subtests.test(invalid="unsupported learner without tensors"):
        path = _export_config(tmp_path)
        checkpoint = tmp_path / "bc.pt"
        TorchCheckpointCodec().save(
            {
                "schema_version": "trackmaniarl-bc-policy-v2",
                "label_estimator": LABEL_VERSION,
                "learner": {"schema_version": "v1"},
            },
            checkpoint,
        )
        _assert_export_rejected(path, checkpoint, "learner checkpoint schema")

    with subtests.test(invalid="reordered factory actions"):
        root = tmp_path / "reordered"
        root.mkdir()
        path = _export_config(root)
        model = DrivingBehaviorCloningModel()
        checkpoint = _export_checkpoint(path, model)
        run = resolve_run(RunSpec.from_yaml(path), base_dir=root)
        factory = run.environment_factory
        assert isinstance(factory, VisionEnvironmentFactory)
        factory.config = factory.config.model_copy(
            update={"compact_action_ids": tuple(reversed(model.action_ids))}
        )
        with patch(
            "trackmaniarl.trackmania.imitation_learning.camera.export.resolve_run", return_value=run
        ):
            _assert_export_rejected(path, checkpoint, "canonical")

    with subtests.test(invalid="encoder dtype"):
        root = tmp_path / "dtype"
        root.mkdir()
        path = _export_config(root)
        model = DrivingBehaviorCloningModel()
        model.encoder.double()
        _assert_export_rejected(path, _export_checkpoint(path, model), "encoder")


def _assert_export_rejected(path: Path, checkpoint: Path, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        export_iqn_checkpoint(path, checkpoint)
    assert not path.with_name("rl-warm.yaml").exists()
    assert not checkpoint.with_name("iqn-bc-initialized.pt").exists()


def test_bc_trains_evaluates_and_transfers_encoder_and_gru(tmp_path: Path) -> None:
    config_path, demos = _prepare(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    options = config["components"]["learner"]["kwargs"]
    assert options["class_weight_power"] == 0.25
    options["class_weight_power"] = 0.0
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with patch(
        "trackmaniarl.trackmania.imitation_learning.camera.training.class_weights",
        wraps=class_weights,
    ) as weights:
        best = train_camera_policy(config_path, demos, steps=1)
    assert weights.call_args.kwargs["power"] == 0.0
    checkpoint = TorchCheckpointCodec().load(best)
    assert checkpoint["schema_version"] == "trackmaniarl-bc-policy-v2"
    manifest = json.loads((best.parent.parent / "bc-dataset.json").read_text(encoding="utf-8"))
    assert checkpoint["learner"]["dataset_fingerprint"] == manifest["fingerprint"]
    run = resolve_run(RunSpec.from_yaml(config_path), base_dir=tmp_path)
    try:
        run.learner.setup({"seed": 0, "model_factory": run.model_factory})
        run.learner.load_state_dict(checkpoint["learner"])
        assert isinstance(run.feature_pipeline, DrivingVisionFeaturePipeline)
        observation = run.feature_pipeline.transform_observation(
            run.feature_pipeline.synthetic_observation()
        )
        assert 0 <= run.learner.policy().act(observation) < 78
    finally:
        run.logger.close()
    config = yaml.safe_load(CONFIG_FIXTURE.read_text(encoding="utf-8"))
    config.pop("evaluation")
    config["components"].pop("evaluator")
    config["components"]["learner"]["kwargs"]["execution"] = {
        "device": "cpu",
        "precision": "float32",
    }
    config["components"]["environment"]["kwargs"]["config"]["compact_action_ids"] = list(range(78))
    config["distributed"]["epsilon_decay_updates"] = 500
    config["artifacts_dir"] = str(tmp_path / "rl")
    target = resolve_run(RunSpec.model_validate(config))
    try:
        assert target.model_factory is not None
        assert isinstance(target.feature_pipeline, DrivingVisionFeaturePipeline)
        model = target.model_factory.build()
        with pytest.raises(ValueError, match="requires metadata for camera_identity"):
            warm_start_composite_model(
                model, best, WarmStartOptions(submodules=("encoder", "temporal"))
            )
        report = warm_start_composite_model(
            model,
            best,
            WarmStartOptions(
                submodules=("encoder", "temporal"),
                metadata=target.feature_pipeline.warm_start_metadata(target.spec),
            ),
        )
        assert not report.missing
        assert not report.shape_mismatch
        source = checkpoint["learner"]["model"]
        for name, value in model.state_dict().items():
            if name.startswith(("encoder.", "temporal.")):
                torch.testing.assert_close(value, source[name])
        rl_path = tmp_path / "rl.yaml"
        rl_path.write_text(yaml.safe_dump(config))
        exported, warm_config = export_iqn_checkpoint(rl_path, best)
        schedule = RunSpec.from_yaml(warm_config).distributed
        assert schedule.epsilon_start == 0.15
        assert schedule.epsilon_decay_updates is None
        assert schedule.epsilon_decay_transitions == 200_000
        before = model.head.advantage.weight.detach().clone()
        with pytest.raises(ValueError, match="requires metadata for camera_identity"):
            warm_start_composite_model(model, exported, WarmStartOptions())
        torch.testing.assert_close(model.head.advantage.weight, before)
        report = warm_start_composite_model(
            model,
            exported,
            WarmStartOptions(
                submodules=("encoder", "temporal", "head"),
                metadata=target.feature_pipeline.warm_start_metadata(target.spec),
            ),
        )
        assert not report.missing
        features = torch.randn(16, 256)
        support = model.support(features, ValuePhase.EVALUATE)
        q = model.head.evaluate_all(features, support).mean(dim=-2)
        logits = torch.nn.functional.linear(features, source["head.weight"], source["head.bias"])
        torch.testing.assert_close(
            q, 0.1 * (logits - logits.mean(dim=-1, keepdim=True)), atol=1e-6, rtol=1e-5
        )
        assert torch.equal(q.argmax(dim=-1), logits.argmax(dim=-1))
    finally:
        target.logger.close()


def test_bc_sequences_do_not_cross_laps_and_duplicates_are_rejected(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    config, demos = _prepare(tmp_path)
    pipeline = DrivingVisionFeaturePipeline()
    contract = recording_contract(config)
    episodes = load_episodes(demos, pipeline, contract)
    observations, labels = sequence_batch(episodes, [(0, 0), (1, 3)], 4)
    assert observations["images"].dtype == torch.uint8
    torch.testing.assert_close(observations["images"][0, 0], observations["images"][0, -1])
    assert labels.tolist() == [36, 36]  # Neutral controls.
    with np.load(demos / "lap-0.npz") as archive:
        data = dict(archive)
    cropped = data["frames"].copy()
    cropped[:, -3:] = 255
    for field, altered in (("frames", cropped), ("source_lap_id", "different-lap")):
        with subtests.test(changed=field):
            np.savez(demos / "copy.npz", **{**data, field: altered})
            with pytest.raises(ValueError, match="duplicate"):
                load_episodes(demos, pipeline, contract)


def _control_windows(telemetry: np.ndarray) -> dict[str, Any]:
    packets = np.repeat(telemetry[:, [3, 31, 32, 30]], 2, axis=0)
    packets[1::2, 0] += 25
    action, coverage = window_label(packets[:2], 50.0)
    count = len(telemetry)
    return {
        "actions": np.full(count, action, dtype=np.int64),
        "label_estimator": LABEL_VERSION,
        "packet_offsets": np.arange(0, 2 * count + 1, 2, dtype=np.int64),
        "control_packets": packets,
        "coverage": np.full(count, coverage),
    }


def _assert_camera_import_boundaries(config: Path, demos: Path) -> None:
    spec = RunSpec.from_yaml(config)
    assert spec.components.environment is not None
    factory = VisionEnvironmentFactory(**spec.components.environment.kwargs)
    pipeline = DrivingVisionFeaturePipeline()
    contract = recording_contract(config)
    original = demos / "lap-0.npz"
    timed = config.with_name("timed.npz")
    factory.validate_demonstration_set((original,), pipeline, spec)
    with np.load(original, allow_pickle=False) as archive:
        data = dict(archive)
    untimed = {
        key: value
        for key, value in data.items()
        if key
        not in {"source_lap_id", "label_estimator", "packet_offsets", "control_packets", "coverage"}
    }
    np.savez(timed, **untimed)
    with pytest.raises(ValueError, match="driving demonstration archive"):
        factory.validate_demonstration_set((timed,), pipeline, spec)
    masked = spec.model_copy(update={"metadata": {**spec.metadata, "deployment_action_ids": [41]}})
    with pytest.raises(ValueError, match="actions excluded by deployment mask"):
        factory.validate_demonstration_set((original,), pipeline, masked)
    telemetry = data["telemetry"]
    telemetry[1:, 3] += 10.0
    data["timestamps_ms"] = telemetry[:, 3]
    data.update(_control_windows(telemetry))
    np.savez(timed, **data)
    data = load_recording(timed, contract)
    assert np.all(data["coverage"] == 1.0)
    with pytest.raises(ValueError, match="exceeds labelled window"):
        factory.validate_demonstration_set((timed,), pipeline, spec)
    with pytest.raises(ValueError, match="exceeds labelled window"):
        factory.load_demonstration(timed, pipeline)
    _assert_raw_controls_rejected(timed, contract)


def _assert_raw_controls_rejected(path: Path, contract: dict[str, Any]) -> None:
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    broken = path.with_name("malformed.npz")
    packets = data["control_packets"].copy()
    packets[1, 2] = -0.5
    for field, value, message in (
        ("label_estimator", "unknown", "unknown label estimator"),
        ("packet_offsets", data["packet_offsets"].astype(np.float32), "control windows"),
        ("control_packets", packets, "invalid measured camera controls"),
        ("actions", data["actions"].astype(np.float32) + 0.4, "integer array"),
        ("telemetry", data["telemetry"].astype(str), "finite fields"),
        ("finish_time_s", np.array([3.25]), "finish time"),
    ):
        np.savez(broken, **{**data, field: value})
        with pytest.raises(ValueError, match=message):
            load_recording(broken, contract)


def test_gru_bc_ignores_synthetic_prefix_and_matches_live_steps(tmp_path: Path) -> None:
    config, demos = _prepare(tmp_path)
    episodes = load_episodes(demos, DrivingVisionFeaturePipeline(), recording_contract(config))
    model = DrivingBehaviorCloningModel(burn_in=2).eval()
    endpoints = [(0, 3), (0, 0), (0, 2), (0, 1)]
    batch, _ = sequence_batch(episodes, endpoints, 4)
    batch["images"][~batch["history_mask"]] = 255
    expected = []
    with torch.no_grad():
        state = model.initial_policy_state(torch.device("cpu"))
        for i in range(4):
            step = {
                "images": episodes[0].images[i : i + 1],
                "vehicle": episodes[0].vehicle[i : i + 1],
            }
            logits, state = model.policy_logits(step, state)
            expected.append(logits[0])
        torch.testing.assert_close(model(batch), torch.stack([expected[i] for _, i in endpoints]))


def test_camera_demos_replay_real_pairs_with_bootstrap_and_imitation(tmp_path: Path) -> None:
    config_path, demos = _prepare(tmp_path)
    config = yaml.safe_load(config_path.read_text())
    factory = VisionEnvironmentFactory(**config["components"]["environment"]["kwargs"])
    pipeline = DrivingVisionFeaturePipeline()
    _assert_camera_import_boundaries(config_path, demos)
    transitions = factory.load_demonstration(demos / "lap-0.npz", pipeline)
    assert len(transitions) == 63  # The last image has no measured successor.
    assert transitions[-1].truncated
    assert not transitions[-1].terminated
    assert all(t.info["is_demo"] and not t.terminated for t in transitions)
    assert all(t.reward < 1 for t in transitions)  # No fabricated finish bonus.
    store = InMemoryReplayStore(capacity=64)
    for transition in transitions:
        store.append(transition)
    sampler = PrioritizedSampler(pipeline, expert_demo_time_s=30, expert_fraction=1)
    batch = sampler.sample(store, BatchRequest(2, sequence_length=4, n_step=1))
    assert batch.metadata["replay/expert_demo_sample_fraction"] == 1
    rl = yaml.safe_load(CONFIG_FIXTURE.read_text(encoding="utf-8"))
    rl.pop("evaluation")
    rl["components"].pop("evaluator")
    rl["artifacts_dir"] = str(tmp_path / "rl")
    rl["components"]["learner"]["kwargs"].update(
        burn_in=1,
        execution={"device": "cpu", "precision": "float32"},
        objectives=[
            {
                "class_path": (
                    "trackmaniarl.algorithms.value_based.objectives:DemonstrationMarginObjective"
                ),
                "kwargs": {"margin": 0.1, "weight": 1.0},
            }
        ],
    )
    run = resolve_run(RunSpec.model_validate(rl))
    try:
        run.learner.setup({"seed": 0, "model_factory": run.model_factory})
        assert isinstance(run.learner, DiscreteValueLearner)
        assert isinstance(run.learner.model, CompositeValueModel)
        before = [p.detach().clone() for p in run.learner.model.encoder.parameters()]
        metrics, _ = run.learner.update(batch)
        assert any(
            not torch.equal(p, q)
            for p, q in zip(before, run.learner.model.encoder.parameters(), strict=True)
        )
        assert np.isfinite(metrics["loss/total"])
        assert metrics["loss/objectives"] > 0
    finally:
        run.logger.close()
    factory.capture = factory.capture.model_copy(update={"left": 99})
    with pytest.raises(ValueError, match="contract differs"):
        factory.load_demonstration(demos / "lap-0.npz", pipeline)
