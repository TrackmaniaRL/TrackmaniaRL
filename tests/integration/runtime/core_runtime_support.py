"""Shared deterministic runtime doubles and specifications."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.contracts import EvaluatorRuntimeRequest
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.core.runtime.validation import validate_resolved_run
from trackmaniarl.core.training.trainer import Trainer


class FakeEnvironment:
    def __init__(self) -> None:
        self.step_index = 0
        self.closed = False

    def reset(self, *, seed: int | None = None) -> tuple[dict[str, float], dict[str, object]]:
        del seed
        self.step_index = 0
        return {"speed": 0.0}, {}

    def step(self, action: object) -> tuple[dict[str, float], float, bool, bool, dict[str, object]]:
        del action
        self.step_index += 1
        return {"speed": float(self.step_index)}, 1.0, self.step_index == 2, False, {}

    def close(self) -> None:
        self.closed = True


class FakeEnvironmentFactory:
    def create(self, *, seed: int) -> FakeEnvironment:
        del seed
        return FakeEnvironment()


class PpoFakeEnvironment:
    def __init__(self) -> None:
        self.step_index = 0

    def reset(self, *, seed: int | None = None) -> tuple[torch.Tensor, dict[str, object]]:
        del seed
        self.step_index = 0
        return torch.zeros(33), {}

    def step(self, action: object) -> tuple[torch.Tensor, float, bool, bool, dict[str, object]]:
        del action
        self.step_index += 1
        return torch.full((33,), float(self.step_index)), 1.0, self.step_index == 2, False, {}

    def close(self) -> None:
        return


class PpoFakeEnvironmentFactory:
    def create(self, *, seed: int) -> PpoFakeEnvironment:
        del seed
        return PpoFakeEnvironment()


class RecordingEvaluator:
    def __init__(self, request: EvaluatorRuntimeRequest) -> None:
        del request
        self.checkpoints: list[Path] = []

    def set_checkpoint(self, checkpoint: str | Path) -> None:
        self.checkpoints.append(Path(checkpoint))

    def evaluate(self, policy: object) -> dict[str, float]:
        del policy
        return {"eval/finish_rate": 1.0}


def runtime_spec(tmp_path: Path) -> RunSpec:
    return RunSpec.model_validate(
        {
            "api_version": "2.0",
            "run_id": "smoke",
            "artifacts_dir": str(tmp_path / "artifacts"),
            "components": {
                "learner": {"class_path": "trackmaniarl.core.runtime.components:SmokeLearner"},
                "replay_store": {"class_path": "trackmaniarl.core.replay:InMemoryReplayStore"},
                "sampler": {"class_path": "trackmaniarl.core.replay:UniformSampler"},
                "feature_pipeline": {
                    "class_path": "trackmaniarl.core.runtime.components:IdentityFeaturePipeline"
                },
            },
        }
    )


_PPO_COMPONENTS = {
    "learner": {
        "class_path": ("trackmaniarl.algorithms.ppo.learner:ProximalPolicyOptimization"),
        "kwargs": {
            "update_epochs": 1,
            "minibatch_size": 2,
            "execution": {"device": "cpu"},
        },
    },
    "environment": {
        "class_path": ("tests.integration.runtime.core_runtime_support:PpoFakeEnvironmentFactory")
    },
    "model_factory": {
        "class_path": "trackmaniarl.trackmania.models.baseline:TelemetryPpoModelFactory",
        "kwargs": {"input_dim": 33, "hidden_dim": 8},
    },
    "replay_store": {"class_path": "trackmaniarl.core.replay:InMemoryReplayStore"},
    "sampler": {"class_path": "trackmaniarl.core.replay:OnPolicySequenceSampler"},
    "feature_pipeline": {"class_path": "trackmaniarl.trackmania.features:TelemetryFeaturePipeline"},
}
_PPO_TRAINING = {
    "total_transitions": 4,
    "max_episode_steps": 2,
    "batch_size": 2,
    "sequence_length": 2,
    "checkpoint_interval_updates": None,
}


def ppo_spec(tmp_path: Path) -> RunSpec:
    return RunSpec.model_validate(
        {
            "api_version": "2.0",
            "run_id": "ppo-train",
            "artifacts_dir": str(tmp_path / "artifacts"),
            "components": _PPO_COMPONENTS,
            "training": _PPO_TRAINING,
        }
    )


def assert_sensor_training(spec: RunSpec, branches: tuple[str, ...]) -> Path:
    """Check that validation leaves this learner fresh and resume spends pending credit."""
    run = resolve_run(spec)
    with closing(run.logger):
        metrics = validate_resolved_run(run)
        assert all(np.isfinite(v) for v in metrics.values())
        assert len(run.replay_store) == 0
        trainer = Trainer(run)
        result = trainer.train()
        assert result.transitions == 8
        assert result.updates >= 2
        model = getattr(run.learner, "model", None)
        assert isinstance(model, torch.nn.Module)
        gradients = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
        assert gradients
        assert all(torch.isfinite(g).all() for g in gradients.values())
        for branch in branches:
            assert any(branch in n and torch.count_nonzero(g) for n, g in gradients.items()), branch
        first = result.checkpoints[0]
        assert first != result.checkpoints[-1]
    resumed = resolve_run(spec.model_copy(update={"run_id": "continued"}))
    with closing(resumed.logger):
        restored = Trainer(resumed, resume_checkpoint=first)
        continued = restored.train()
        assert restored.training_run_id == trainer.training_run_id
        assert continued.transitions == result.transitions
        assert continued.updates == result.updates
        if not trainer.on_policy:
            restored_model = getattr(resumed.learner, "model", None)
            assert isinstance(restored_model, torch.nn.Module)
            torch.testing.assert_close(
                restored_model.state_dict(), model.state_dict(), rtol=0, atol=0
            )
    return run.run_dir
