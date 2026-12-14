from __future__ import annotations

from typing import Any

import pytest
import torch

from tests.unit.learning._algorithm_fixtures import (
    ContinuousModel,
    ContinuousPpoModel,
    DiscreteSacModel,
    RedqModel,
)
from trackmaniarl.algorithms import (
    ProximalPolicyOptimization,
    RandomizedEnsembleSAC,
    SoftActorCritic,
    StableDiscreteSoftActorCritic,
    TruncatedQuantileCritic,
)
from trackmaniarl.algorithms.common.execution import (
    TorchExecutionConfig,
    TorchExecutionError,
    resolve_torch_execution,
)


def _new_checkpoint_learner(name: str) -> Any:
    match name:
        case "ppo":
            return ProximalPolicyOptimization(ContinuousPpoModel())
        case "redq":
            return RandomizedEnsembleSAC(RedqModel())
        case "sac":
            return SoftActorCritic(ContinuousModel())
        case "sd_sac":
            return StableDiscreteSoftActorCritic(DiscreteSacModel())
        case "tqc":
            return TruncatedQuantileCritic(ContinuousModel(quantiles=5))
        case _:
            raise ValueError(f"unknown checkpoint learner: {name}")


def _checkpoint_learner(name: str) -> Any:
    learner = _new_checkpoint_learner(name)
    learner.execution = TorchExecutionConfig(device="cpu", precision="float32")
    learner.setup({"seed": 0})
    return learner


def test_explicit_unavailable_accelerator_fails_without_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(TorchExecutionError, match="unavailable"):
        resolve_torch_execution(TorchExecutionConfig(device="cuda"))


def _assert_checkpoint_requires_rng_field(field: str) -> None:
    learner = _checkpoint_learner("sac")
    incomplete = dict(learner.state_dict())
    rng = dict(incomplete["rng"])
    rng.pop(field)
    incomplete["rng"] = rng

    with pytest.raises(ValueError, match=field):
        learner.load_state_dict(incomplete)


def test_torch_checkpoint_requires_complete_rng_state() -> None:
    for field in ("python", "numpy", "torch"):
        _assert_checkpoint_requires_rng_field(field)
