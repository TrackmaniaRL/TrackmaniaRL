from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.data import BatchRequest, Transition
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.models.composite import BatchLayout
from trackmaniarl.models.contracts import ValuePhase
from trackmaniarl.trackmania.imitation_learning.camera.config import (
    behavior_cloning_config,
    camera_identity,
)
from trackmaniarl.trackmania.imitation_learning.camera.export import export_iqn_checkpoint
from trackmaniarl.trackmania.imitation_learning.camera.labels import LABEL_VERSION
from trackmaniarl.trackmania.imitation_learning.camera.models import (
    DrivingStackBehaviorCloningModel,
)

CONFIG_FIXTURE = Path(__file__).resolve().parents[3] / "examples" / "camera-stack-iqn.yaml"


def test_stack_iqn_replay_target_history_update_and_restore(tmp_path: Path) -> None:
    torch.set_num_threads(2)
    config = yaml.safe_load(CONFIG_FIXTURE.read_text(encoding="utf-8"))
    config.pop("evaluation")
    config["components"].pop("evaluator")
    config["artifacts_dir"] = str(tmp_path)
    config["components"]["replay_store"]["kwargs"]["capacity"] = 64
    config["components"]["sampler"]["kwargs"].update(expert_fraction=1, expert_demo_time_s=30)
    config["components"]["learner"]["kwargs"]["execution"] = {
        "device": "cpu",
        "precision": "float32",
    }
    run = resolve_run(RunSpec.model_validate(config))
    try:
        run.learner.setup({"seed": 0, "model_factory": run.model_factory})
        model = run.learner.model.eval()
        observations = [
            {
                "images": torch.full((3, 90, 160), i, dtype=torch.uint8),
                "vehicle": torch.full((23,), i / 100),
            }
            for i in range(15)
        ]
        state, outputs = None, []
        for observation in observations:
            batched = {k: v.unsqueeze(0) for k, v in observation.items()}
            with torch.no_grad():
                output, state = model.policy_step(batched, state)
            outputs.append(output)
        for i in range(14):
            run.replay_store.append(
                Transition(
                    observations[i],
                    39,
                    0.1,
                    observations[i + 1],
                    False,
                    i == 13,
                    info={"is_demo": True, "sampling/projected_lap_time_s": 20.0},
                    episode_id="demo",
                    step=i,
                )
            )
        batch = run.sampler.sample(run.replay_store, BatchRequest(2, sequence_length=8, n_step=3))
        assert batch.observations["images"].shape == (2, 8, 3, 90, 160)
        with torch.no_grad():
            current = model.encode_sequence(batch.observations, BatchLayout.SEQUENCE, 3)
            target = model.encode_sequence(batch.next_observations, BatchLayout.SEQUENCE, 3)
        for row in range(2):
            index = int(batch.observations["images"][row, -1, 0, 0, 0])
            endpoint = min(index + 3, 14)
            torch.testing.assert_close(current[row, -1], outputs[index][0])
            torch.testing.assert_close(target[row, -1], outputs[endpoint][0])
        model.train()
        previous = [p.detach().clone() for p in model.encoder.parameters()]
        metrics, _ = run.learner.update(batch)
        assert any(
            not torch.equal(p, q) for p, q in zip(previous, model.encoder.parameters(), strict=True)
        )
        assert np.isfinite(metrics["loss/total"])
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters()
        )
        path = tmp_path / "stack.pt"
        run.checkpoint_codec.save({"learner": run.learner.state_dict()}, path)
        run.learner.load_state_dict(run.checkpoint_codec.load(path)["learner"])
        assert 0 <= run.learner.policy().act(observations[0]) < 78
    finally:
        run.logger.close()


def test_stack_bc_export_preserves_policy_preferences(tmp_path: Path) -> None:
    torch.set_num_threads(2)
    config = yaml.safe_load(CONFIG_FIXTURE.read_text(encoding="utf-8"))
    config.pop("evaluation")
    config["components"].pop("evaluator")
    config["artifacts_dir"] = str(tmp_path)
    config["components"]["learner"]["kwargs"]["execution"]["device"] = "cpu"
    source = DrivingStackBehaviorCloningModel().eval()
    with torch.no_grad():
        # Preserve feature-dependent logits while forcing a masked brake tap
        # to rank above the best deployable action.
        source.head.weight.mul_(1e-3)
        source.head.bias[2] = 2.0
        source.head.bias[3] = 1.0
    codec = TorchCheckpointCodec()
    checkpoint = tmp_path / "bc.pt"
    codec.save(
        {
            "schema_version": "trackmaniarl-bc-policy-v2",
            "label_estimator": LABEL_VERSION,
            "camera_identity": camera_identity(RunSpec.model_validate(config)),
            "learner": {
                "schema_version": "trackmaniarl-bc-checkpoint-v2",
                "policy_action_ids": source.action_ids,
                "model": source.state_dict(),
            },
        },
        checkpoint,
    )
    path = tmp_path / "stack.yaml"
    config["components"]["feature_pipeline"]["kwargs"]["config"]["mask_bottom_fraction"] = 0.2
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="preprocessing"):
        export_iqn_checkpoint(path, checkpoint)
    del config["components"]["feature_pipeline"]["kwargs"]["config"]["mask_bottom_fraction"]
    path.write_text(yaml.safe_dump(config))
    _, warm = export_iqn_checkpoint(path, checkpoint, preserve_exploration=True)
    assert RunSpec.from_yaml(warm).distributed.epsilon_start == 0.02
    _check_changed_warm_configuration(warm)
    run = resolve_run(RunSpec.from_yaml(warm), base_dir=tmp_path)
    try:
        run.learner.setup({"seed": 0, "model_factory": run.model_factory})
        observation = {
            "images": torch.randint(256, (1, 3, 90, 160), dtype=torch.uint8),
            "vehicle": torch.zeros(1, 23),
        }
        model = run.learner.model.eval()
        with torch.no_grad():
            logits, _ = source.policy_logits(observation, None)
            features, _ = model.policy_step(observation, None)
            support = model.support(features, ValuePhase.EVALUATE)
            values = model.head.evaluate_all(features, support).mean(-2)
        torch.testing.assert_close(values, 0.1 * (logits - logits.mean(-1, keepdim=True)))
        assert logits.argmax().item() == values.argmax().item() == 2
        frame = {key: value[0] for key, value in observation.items()}
        assert run.learner.policy().act(frame, PolicyMode.EVALUATION) == 3
        bc = behavior_cloning_config(config)
        assert bc["components"]["learner"]["kwargs"]["execution"]["device"] == "cpu"
        assert bc["training"]["sequence_length"] == 4
        assert bc["components"]["model_factory"]["class_path"].endswith(
            ":DrivingStackBehaviorCloningModelFactory"
        )
    finally:
        run.logger.close()


def _check_changed_warm_configuration(warm: Path) -> None:
    for changed in ("features", "actions"):
        config = yaml.safe_load(warm.read_text(encoding="utf-8"))
        components = config["components"]
        if changed == "features":
            components["feature_pipeline"]["kwargs"]["config"]["mask_bottom_fraction"] = 0.2
        else:
            components["learner"]["kwargs"]["policy_action_ids"] = [3, 39]
        path = warm.with_stem(f"changed-{changed}")
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        run = resolve_run(RunSpec.from_yaml(path), base_dir=path.parent)
        try:
            with pytest.raises(ValueError, match="warm-start camera_identity differs"):
                run.learner.setup(run.learner_context())
        finally:
            run.logger.close()


def test_export_preserves_existing_warm_configuration(tmp_path: Path) -> None:
    target = tmp_path / "stack-warm.yaml"
    target.write_text("custom", encoding="utf-8")
    with pytest.raises(FileExistsError):
        export_iqn_checkpoint(tmp_path / "stack.yaml", tmp_path / "bc.pt")
    assert target.read_text(encoding="utf-8") == "custom"
    assert not (tmp_path / "iqn-bc-initialized.pt").exists()
