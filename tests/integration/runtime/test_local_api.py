from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import trackmaniarl as tm
from trackmaniarl.core.builtins import TorchCheckpointCodec
from trackmaniarl.recipes.cpu import CueEnvironment


class NarrowEncoder(nn.Module):
    output_dim = 7

    def __init__(self) -> None:
        super().__init__()
        self.project = nn.Linear(3, self.output_dim)

    def forward(self, cues: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.project(cues))


def test_cpu_learning_resume_and_export(tmp_path: Path) -> None:
    spec = tm.cpu_dqn()
    baseline = tm.evaluate(tm.initial_policy(spec), CueEnvironment())
    config = tmp_path / "run.yaml"
    config.write_text(spec.to_yaml(), encoding="utf-8")
    trained = tm.fit(config)
    assert trained.updates == 180
    assert trained.last_checkpoint
    assert trained.policy_path
    assert trained.evaluation == {"score": 24.0, "trials": 4.0}
    assert baseline["score"] < 24
    assert tm.checkpoint_paths(trained.last_checkpoint.parent) == {
        "local": trained.last_checkpoint,
        "distributed": None,
        "best-eval": None,
        "fastest-eval": None,
    }
    original = tm.load_policy(trained.policy_path)
    path = tm.export_policy(config, trained.last_checkpoint, tmp_path / "driver.pt")
    exported = tm.load_policy(path)
    for action, cue in enumerate(np.eye(3)):
        assert original.predict(cue) == exported.predict(cue) == action
    with pytest.raises(ValueError, match="inference policy"):
        tm.load_policy(trained.last_checkpoint)
    with pytest.raises(ValueError, match="original training"):
        tm.export_policy(tm.cpu_dqn(bonus=3), trained.last_checkpoint, tmp_path / "other.pt")
    resumed = tm.fit(spec, directory=tmp_path, resume=trained.checkpoints[0])
    assert resumed.training_run_id == trained.training_run_id
    assert resumed.evaluation == trained.evaluation
    assert resumed.policy_path
    codec = TorchCheckpointCodec()
    before = codec.load(path)
    assert "replay_store" not in before
    assert before["policy_version"] == 180
    after = codec.load(resumed.policy_path)
    torch.testing.assert_close(before["policy"], after["policy"], rtol=0, atol=0)


def test_encoder_override_and_inference_contract(tmp_path: Path) -> None:
    spec = tm.cpu_dqn(encoder=NarrowEncoder, bonus=3)
    result = tm.fit(spec, directory=tmp_path)
    assert result.policy_path
    assert result.evaluation == {"score": 36.0, "trials": 4.0}
    codec = TorchCheckpointCodec()
    state = dict(codec.load(result.policy_path))
    state["config"]["learner"]["kwargs"]["policy_action_ids"] = [0]
    codec.save(state, tmp_path / "changed.pt")
    with pytest.raises(ValueError, match="differ"):
        tm.load_policy(tmp_path / "changed.pt")
