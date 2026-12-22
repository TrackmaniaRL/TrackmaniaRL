"""A small contextual bandit with an independently checkable reward."""

from typing import Any

import numpy as np
import torch
from gymnasium import spaces
from torch import nn

from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.contracts import EvaluatorRuntimeRequest, Policy
from trackmaniarl.core.runtime.components import TensorFeaturePipeline
from trackmaniarl.core.runtime.resolution import import_symbol


class CueEnvironment:
    """Choose the lit position. Each block contains all three cues in random order."""

    observation_space = spaces.Box(0, 1, shape=(3,), dtype=np.float32)
    action_space: spaces.Discrete[np.int64] = spaces.Discrete(3)

    def __init__(self, bonus: float = 2.0, *, seed: int = 0) -> None:
        self.bonus = bonus
        self.seed = seed

    def create(self, *, seed: int) -> "CueEnvironment":
        return type(self)(bonus=self.bonus, seed=seed)

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        rng = np.random.default_rng(self.seed if seed is None else seed)
        self.order = np.concatenate([rng.permutation(3) for _ in range(4)])
        self.index = 0
        return self._cue(), {}

    def _cue(self) -> np.ndarray:
        return np.asarray(np.eye(3, dtype=np.float32)[self.order[self.index % len(self.order)]])

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError("expected an integer action in [0, 3)")
        reward = self.bonus if action == self.order[self.index] else -1.0
        self.index += 1
        return self._cue(), reward, self.index == len(self.order), False, {}


class CuePipeline(TensorFeaturePipeline):
    def synthetic_observation(self) -> np.ndarray:
        return np.array([1, 0, 0], dtype=np.float32)

    def transform_observation(self, observation: Any) -> torch.Tensor:
        if not CueEnvironment.observation_space.contains(np.asarray(observation, dtype=np.float32)):
            raise ValueError("expected three cue values between zero and one")
        return torch.as_tensor(observation, dtype=torch.float32)


class CueEvaluator:
    def __init__(self, request: EvaluatorRuntimeRequest) -> None:
        self.request = request

    def evaluate(self, policy: Policy) -> dict[str, float]:
        from trackmaniarl.api import InferencePolicy, evaluate

        assert self.request.environment_factory is not None
        actor = InferencePolicy(policy, self.request.feature_pipeline)
        return evaluate(actor, self.request.environment_factory, trials=4)


class CueEncoder(nn.Module):
    output_dim = 16

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(3, self.output_dim)

    def forward(self, cues: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.layer(cues))


def cpu_dqn(
    *, encoder: type[nn.Module] = CueEncoder, bonus: float = 2.0, seed: int = 31
) -> RunSpec:
    """Build the synchronous one-step DQN recipe with an importable encoder class."""
    width = getattr(encoder, "output_dim", None)
    if (
        not isinstance(encoder, type)
        or not issubclass(encoder, nn.Module)
        or type(width) is not int
        or width < 1
    ):
        raise ValueError("use a top-level encoder class with a positive integer output_dim")
    path = f"{encoder.__module__}:{encoder.__name__}"
    if (
        encoder.__module__ in {"__main__", "__mp_main__"}
        or encoder.__qualname__ != encoder.__name__
        or import_symbol(path) is not encoder
    ):
        raise ValueError("use an importable top-level encoder class, e.g. my_agent.encoder:Encoder")
    prefix = "trackmaniarl.recipes.cpu:"
    return RunSpec.model_validate(
        {
            "api_version": "2.0",
            "runtime": "local",
            "run_id": "cpu-dqn-v1",
            "seed": seed,
            "metadata": {"profile": "cpu-dqn-v1"},
            "components": {
                "environment": {
                    "class_path": prefix + "CueEnvironment",
                    "kwargs": {"bonus": bonus},
                },
                "evaluator": {"class_path": prefix + "CueEvaluator"},
                "feature_pipeline": {"class_path": prefix + "CuePipeline"},
                "replay_store": {
                    "class_path": "trackmaniarl.core.replay:InMemoryReplayStore",
                    "kwargs": {"capacity": 256},
                },
                "sampler": {"class_path": "trackmaniarl.core.replay:UniformSampler"},
                "learner": {
                    "class_path": "trackmaniarl.algorithms:DiscreteValueLearner",
                    "kwargs": {
                        "learning_rate": 0.01,
                        "exploration_epsilon": 0.6,
                        "target_update_interval": 20,
                        "execution": {"device": "cpu", "precision": "float32", "torch_threads": 1},
                    },
                },
                "model_factory": {
                    "class_path": "trackmaniarl.models.factory:CompositeValueModelFactory",
                    "kwargs": {
                        "encoder": {"class_path": path},
                        "temporal": {
                            "class_path": "trackmaniarl.models.temporal:IdentityTemporalCore",
                            "kwargs": {"input_dim": width},
                        },
                        "head": {
                            "class_path": "trackmaniarl.models.heads:ScalarQHead",
                            "kwargs": {"feature_dim": width, "action_count": 3},
                        },
                        "strategy": {
                            "class_path": "trackmaniarl.models.strategies:ScalarValueStrategy"
                        },
                    },
                },
            },
            "training": {
                "total_transitions": 192,
                "max_episode_steps": 12,
                "batch_size": 12,
                "warmup_transitions": 12,
                "gamma": 0.0,
                "checkpoint_interval_updates": 60,
            },
        }
    )
