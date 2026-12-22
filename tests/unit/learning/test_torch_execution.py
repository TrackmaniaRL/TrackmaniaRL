from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
import torch

from tests.unit._composite_value_fixtures import _assert_nested_state_equal, _value_model
from tests.unit.learning._algorithm_fixtures import (
    BatchKind,
    ContinuousModel,
    ContinuousPpoModel,
    DiscreteSacModel,
    RedqModel,
    _batch,
)
from trackmaniarl.algorithms import (
    DiscreteValueLearner,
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
        case "fqf":
            return DiscreteValueLearner(_value_model("fqf"))
        case "ppo":
            return ProximalPolicyOptimization(ContinuousPpoModel())
        case "redq":
            return RandomizedEnsembleSAC(RedqModel(), policy_update_interval=1)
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


def test_failed_learner_restore_blocks_training_and_export(subtests: pytest.Subtests) -> None:
    for name in ("sac", "redq", "tqc", "sd_sac", "fqf"):
        with subtests.test(learner=name):
            learner = _checkpoint_learner(name)
            kind = BatchKind.DISCRETE if name in {"sd_sac", "fqf"} else BatchKind.CONTINUOUS
            batch = _batch(kind)
            checkpoint = deepcopy(learner.state_dict())
            learner.update(batch)
            policy = learner.policy()
            published = deepcopy(policy.export_state())
            model = learner.model if name == "fqf" else learner.model.actor
            # Loading the target fails after the live policy weights have changed.
            invalid = deepcopy(checkpoint)
            target = invalid["target"]["head"] if name == "fqf" else invalid["target_model"]
            target.popitem()
            with pytest.raises(RuntimeError, match="Missing key"):
                learner.load_state_dict(invalid)
            assert any(not torch.equal(p, published[k]) for k, p in model.named_parameters())
            _assert_nested_state_equal(policy.export_state(), published)
            with pytest.raises(RuntimeError, match="restore"):
                learner.state_dict()
            with pytest.raises(RuntimeError, match="restore"):
                learner.policy()
            with pytest.raises(RuntimeError, match="restore"):
                learner.update(batch)

            learner.load_state_dict(checkpoint)
            _assert_nested_state_equal(learner.state_dict(), checkpoint)
            learner.update(batch)


def test_partial_value_policy_load_requires_full_restore() -> None:
    learner = _checkpoint_learner("fqf")
    checkpoint = deepcopy(learner.state_dict())
    invalid = deepcopy(checkpoint)
    next(iter(invalid["online"]["encoder"].values())).add_(1)
    invalid["online"]["head"].popitem()
    with pytest.raises(RuntimeError, match="Missing key"):
        learner.load_policy_state_dict(invalid)
    with pytest.raises(RuntimeError, match="restore"):
        learner.policy()
    with pytest.raises(RuntimeError, match="restore"):
        learner.load_policy_state_dict(checkpoint)
    learner.load_state_dict(checkpoint)
    _assert_nested_state_equal(learner.state_dict(), checkpoint)
