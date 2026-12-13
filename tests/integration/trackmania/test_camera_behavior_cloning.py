from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

from trackmaniarl.core.builtins import TorchCheckpointCodec
from trackmaniarl.core.data import BatchRequest
from trackmaniarl.core.replay import InMemoryReplayStore, PrioritizedSampler
from trackmaniarl.core.runtime import resolve_run
from trackmaniarl.core.spec import RunSpec
from trackmaniarl.models.contracts import ValuePhase
from trackmaniarl.models.loading import WarmStartOptions, warm_start_composite_model
from trackmaniarl.trackmania.driving_vision import DrivingVisionFeaturePipeline
from trackmaniarl.trackmania.imitation_learning import class_weights
from trackmaniarl.trackmania.imitation_learning.camera.config import behavior_cloning_config
from trackmaniarl.trackmania.imitation_learning.camera.dataset import (
    load_episodes,
    load_recording,
    sequence_batch,
)
from trackmaniarl.trackmania.imitation_learning.camera.export import export_iqn_checkpoint
from trackmaniarl.trackmania.imitation_learning.camera.models import DrivingBehaviorCloningModel
from trackmaniarl.trackmania.imitation_learning.camera.recording import recording_contract
from trackmaniarl.trackmania.imitation_learning.camera.training import train_camera_policy
from trackmaniarl.trackmania.reward_points import save_reward_points
from trackmaniarl.trackmania.vision_environment import VisionEnvironmentFactory

CONFIG_FIXTURE = Path(__file__).resolve().parents[3] / "examples" / "camera-gru-iqn.yaml"


def _prepare(tmp_path: Path) -> tuple[Path, Path]:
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
    demos = tmp_path / "demos"
    demos.mkdir()
    contract = recording_contract(config_path)
    for index in range(3):
        frames = np.random.default_rng(index).integers(0, 255, (6, 90, 160, 3), dtype=np.uint8)
        telemetry = np.zeros((6, 33), dtype=np.float32)
        telemetry[:, 3] = np.arange(6) * 50
        telemetry[:, 12], telemetry[:, 14] = 1, 1
        np.savez_compressed(
            demos / f"lap-{index}.npz",
            frames=frames,
            telemetry=telemetry,
            actions=np.full(6, 40, dtype=np.int64),
            timestamps_ms=telemetry[:, 3],
            finish_time_s=1.0,
            metadata=json.dumps(contract),
        )
    return config_path, demos


def test_bc_trains_evaluates_and_transfers_encoder_and_gru(tmp_path: Path) -> None:
    torch.set_num_threads(2)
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
        observation = run.feature_pipeline.transform_observation(
            run.feature_pipeline.synthetic_observation()
        )
        assert 0 <= run.learner.policy().act(observation) < 78
    finally:
        run.logger.close()
    config = yaml.safe_load(CONFIG_FIXTURE.read_text(encoding="utf-8"))
    config.pop("evaluation")
    config["components"].pop("evaluator")
    config["distributed"]["epsilon_decay_updates"] = 500
    config["artifacts_dir"] = str(tmp_path / "rl")
    target = resolve_run(RunSpec.model_validate(config))
    try:
        model = target.model_factory.build()
        report = warm_start_composite_model(
            model, best, WarmStartOptions(submodules=("encoder", "temporal"))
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
        report = warm_start_composite_model(
            model, exported, WarmStartOptions(submodules=("encoder", "temporal", "head"))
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


def test_camera_bc_rejects_unsupported_flip_augmentation(tmp_path: Path) -> None:
    config_path, demos = _prepare(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["components"]["learner"]["kwargs"]["horizontal_flip_augmentation"] = True
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="horizontal_flip_augmentation"):
        train_camera_policy(config_path, demos, steps=1)


@pytest.mark.parametrize("preserve", [True, False])
def test_export_exploration_with_optional_distributed_settings(
    tmp_path: Path, *, preserve: bool
) -> None:
    config = yaml.safe_load(CONFIG_FIXTURE.read_text(encoding="utf-8"))
    config.pop("evaluation")
    config["components"].pop("evaluator")
    config["artifacts_dir"] = str(tmp_path / "rl")
    config["components"]["learner"]["kwargs"]["execution"]["device"] = "cpu"
    if preserve:
        config["distributed"]["epsilon_decay_updates"] = 500
    else:
        config.pop("distributed")
    rl_path = tmp_path / "rl.yaml"
    rl_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    checkpoint = tmp_path / "bc.pt"
    model = DrivingBehaviorCloningModel()
    TorchCheckpointCodec().save(
        {
            "schema_version": "trackmaniarl-bc-policy-v2",
            "learner": {
                "schema_version": "trackmaniarl-bc-checkpoint-v2",
                "model": model.state_dict(),
                "policy_action_ids": model.action_ids,
            },
        },
        checkpoint,
    )
    _, warm = export_iqn_checkpoint(rl_path, checkpoint, preserve_exploration=preserve)
    spec = RunSpec.from_yaml(warm)
    if preserve:
        assert spec.distributed == RunSpec.from_yaml(rl_path).distributed
        assert spec.components.learner.kwargs["exploration_epsilon"] == 0.5
    else:
        assert (
            spec.distributed.epsilon_start == spec.components.learner.kwargs["exploration_epsilon"]
        )
        assert spec.distributed.epsilon_start == 0.15
        assert spec.distributed.epsilon_final == 0.03


def test_bc_sequences_do_not_cross_laps_and_duplicates_are_rejected(tmp_path: Path) -> None:
    config, demos = _prepare(tmp_path)
    pipeline = DrivingVisionFeaturePipeline()
    contract = recording_contract(config)
    episodes = load_episodes(demos, pipeline, contract)
    observations, labels = sequence_batch(episodes, [(0, 0), (1, 3)], 4)
    assert observations["images"].dtype == torch.uint8
    torch.testing.assert_close(observations["images"][0, 0], observations["images"][0, -1])
    assert labels.tolist() == [40, 40]
    (demos / "copy.npz").write_bytes((demos / "lap-0.npz").read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        load_episodes(demos, pipeline, contract)


@pytest.mark.parametrize(
    ("times", "reason"),
    [
        ([0, 50, 100, 25, 200, 250], "strictly increasing"),
        ([0, 50, 100, 150, 200, 350], "decision cadence"),
    ],
)
def test_recording_checks_unsigned_clock_regressions_and_gaps(
    tmp_path: Path, times: list[int], reason: str
) -> None:
    config, demos = _prepare(tmp_path)
    path = demos / "lap-0.npz"
    with np.load(path, allow_pickle=False) as data:
        fields = dict(data)
    fields["timestamps_ms"] = np.asarray(times, dtype=np.uint32)
    fields["telemetry"][:, 3] = times
    np.savez_compressed(path, **fields)
    with pytest.raises(ValueError, match=reason):
        load_recording(path, recording_contract(config))


def test_recording_configuration_rejects_issued_or_window_capture(tmp_path: Path) -> None:
    path, _ = _prepare(tmp_path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    kwargs = config["components"]["environment"]["kwargs"]
    kwargs["include_command_history"] = True
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="issued commands"):
        recording_contract(path)
    kwargs.pop("include_command_history")
    kwargs.pop("capture")
    kwargs["window_capture"] = {}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="fixed capture"):
        recording_contract(path)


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
    torch.set_num_threads(2)
    config_path, demos = _prepare(tmp_path)
    config = yaml.safe_load(config_path.read_text())
    factory = VisionEnvironmentFactory(**config["components"]["environment"]["kwargs"])
    pipeline = DrivingVisionFeaturePipeline()
    transitions = factory.load_demonstration(demos / "lap-0.npz", pipeline)
    assert len(transitions) == 5  # Six measured images provide only five next-state pairs.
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
        metrics, _ = run.learner.update(batch)
        assert np.isfinite(metrics["loss/total"])
        assert metrics["loss/objectives"] > 0
    finally:
        run.logger.close()
    factory.capture = factory.capture.model_copy(update={"left": 99})
    with pytest.raises(ValueError, match="contract differs"):
        factory.load_demonstration(demos / "lap-0.npz", pipeline)
