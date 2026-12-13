"""Small Bellman and priority oracles, independent of stochastic action quality."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from torch import nn

from tests.unit.learning._algorithm_fixtures import (
    BatchKind,
    ContinuousModel,
    DiscreteSacModel,
    RedqModel,
    _batch,
)
from trackmaniarl.algorithms import (
    RandomizedEnsembleSAC,
    SoftActorCritic,
    StableDiscreteSoftActorCritic,
    TruncatedQuantileCritic,
)
from trackmaniarl.algorithms.sac_config import SDSACConfig
from trackmaniarl.algorithms.sac_support import continuous_batch, frozen_modules
from trackmaniarl.algorithms.sd_sac_objectives import soft_q_log_probabilities
from trackmaniarl.core.builtins import TensorFeaturePipeline
from trackmaniarl.core.data import BatchRequest, Transition
from trackmaniarl.core.replay import InMemoryReplayStore, UniformSampler
from trackmaniarl.core.runtime import resolve_run
from trackmaniarl.core.spec import RunSpec
from trackmaniarl.project.scaffold_run_templates import (
    _trackmania_actor_critic_config,
    _trackmania_sensor_config,
    _trackmania_vision_config,
)

_CPU = {"device": "cpu", "precision": "float32", "torch_threads": 1}


def _learner(name: str) -> Any:
    if name == "redq":
        model = RedqModel()
        model.critics.append(deepcopy(model.critics[0]))
        return RandomizedEnsembleSAC(model, policy_update_interval=1, execution=_CPU)
    if name == "tqc":
        return TruncatedQuantileCritic(ContinuousModel(quantiles=5), execution=_CPU)
    if name == "sd-sac":
        return StableDiscreteSoftActorCritic(DiscreteSacModel(), execution=_CPU)
    return SoftActorCritic(ContinuousModel(), execution=_CPU)


class _UnitLogDensity(nn.Module):
    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        count = len(observations)
        return torch.zeros(count, 2), torch.full((count,), -1.0)


@pytest.mark.parametrize("name", ["sac", "redq", "tqc", "sd-sac"])
def test_soft_templates_and_resolver_require_one_step(name: str, tmp_path: Path) -> None:
    for source in (
        _trackmania_actor_critic_config(name),
        _trackmania_vision_config(name),
        _trackmania_sensor_config(name),
        _trackmania_sensor_config(name, fusion=True),
    ):
        spec = RunSpec.model_validate(yaml.safe_load(source))
        assert spec.training.n_step == 1
    config = yaml.safe_load(_trackmania_actor_critic_config(name))
    config["training"]["n_step"] = 3
    with pytest.raises(ValueError, match=r"training\.n_step=1"):
        resolve_run(RunSpec.model_validate(config), base_dir=tmp_path)


@pytest.mark.parametrize("name", ["sac", "redq", "tqc"])
def test_soft_target_includes_entropy_and_rejects_long_returns(name: str) -> None:
    learner = _learner(name)
    learner.setup({"seed": 17})
    pipeline = TensorFeaturePipeline()
    store = InMemoryReplayStore(3)
    observation = torch.zeros(4)
    action = learner.policy().act(observation)
    store.append(Transition(observation, action, 0.0, observation, False, False, {}, "ep", 0))
    store.append(Transition(observation, action, 0.0, observation, True, False, {}, "ep", 1))
    sampler = UniformSampler(pipeline)
    batch = sampler.sample(store, BatchRequest(batch_size=2, gamma=0.9))
    assert batch.data == {}
    assert isinstance(batch.actions, torch.Tensor)
    learner.update(batch)
    invalid = sampler.sample(store, BatchRequest(batch_size=2, gamma=0.9, n_step=2))
    with pytest.raises(ValueError, match="n_step=1"):
        learner.update(invalid)
    learner.model.actor = _UnitLogDensity()
    with torch.no_grad():
        for parameter in learner.target_model.parameters():
            parameter.zero_()
    prepared = continuous_batch(batch)
    if name == "tqc":
        targets = learner._target_quantiles(prepared, torch.tensor(0.2)).mean(1)
    elif name == "redq":
        targets = learner._critic_targets(prepared)
    else:
        targets = learner._critic_targets(prepared, torch.tensor(0.2))
    torch.testing.assert_close(targets.sort().values, torch.tensor([0.0, 0.18]))


@pytest.mark.parametrize("name", ["sac", "redq", "tqc", "sd-sac"])
def test_opposing_critic_residuals_keep_replay_mass(name: str) -> None:
    learner = _learner(name)
    learner.setup({"seed": 17})
    kind = BatchKind.DISCRETE if name == "sd-sac" else BatchKind.CONTINUOUS
    batch = replace(
        _batch(kind, 1),
        rewards=torch.zeros(1),
        terminated=torch.ones(1, dtype=torch.bool),
        bootstrap_discounts=torch.zeros(1),
    )
    model = learner.model
    critics = model.critics if hasattr(model, "critics") else (model.q1, model.q2)
    with torch.no_grad():
        for index, critic in enumerate(critics):
            for parameter in critic.parameters():
                parameter.zero_()
            list(critic.parameters())[-1].fill_(2.0 if index % 2 == 0 else -2.0)
    metrics, priorities = learner.update(batch)
    assert metrics["loss/critic"] > 0
    assert all(p.grad is None for p in learner.target_model.parameters())
    # Huber(2) = 1.5, with midpoint quantiles averaging a factor of one half.
    expected = 0.75 if name == "tqc" else 2.0
    assert priorities.priorities == pytest.approx([expected])
    assert learner.execution_manifest()["priority_rule"] == (
        "mean-quantile-huber-v1" if name == "tqc" else "mean-absolute-td-v1"
    )


def test_actor_failure_restores_critic_trainability() -> None:
    model = ContinuousModel()
    next(model.q1.parameters()).requires_grad_(False)
    before = [parameter.requires_grad for parameter in model.parameters()]
    with frozen_modules((model.q1, model.q2)):
        assert all(not parameter.requires_grad for parameter in model.q1.parameters())
    with pytest.raises(RuntimeError, match="injected"), frozen_modules((model.q1, model.q2)):
        raise RuntimeError("injected")
    assert [parameter.requires_grad for parameter in model.parameters()] == before


def test_sd_sac_temperature_survives_float32_and_supports_finite_gradient() -> None:
    for value in (1e-50, 1e50, torch.finfo(torch.float32).max):
        with pytest.raises(ValueError, match="float32"):
            SDSACConfig(entropy_coefficient=value).validate()
    alpha = torch.nextafter(torch.tensor(0.0), torch.tensor(1.0))
    target = soft_q_log_probabilities(torch.tensor([[0.0, 1.0]]), alpha)
    logits = torch.tensor([[10.0, -10.0]], requires_grad=True)
    loss = -(target.exp() * logits.log_softmax(1)).sum()
    gradient = torch.autograd.grad(loss, logits)[0]
    torch.testing.assert_close(gradient, torch.tensor([[1.0, -1.0]]))


@pytest.mark.parametrize("name", ["sac", "redq", "tqc"])
def test_actor_update_leaves_frozen_critics_unchanged(name: str) -> None:
    learner = _learner(name)
    learner.setup({"seed": 17})
    model = learner.model
    critics = model.critics if hasattr(model, "critics") else (model.q1, model.q2)
    parameters = [p for critic in critics for p in critic.parameters()]
    parameters[0].requires_grad_(False)
    prepared = continuous_batch(_batch(BatchKind.CONTINUOUS))
    if name == "redq":
        learner._actor_step(prepared)
    else:
        learner._actor_step(prepared, torch.tensor(0.2))
    assert all(p.grad is None for p in parameters)
    assert not parameters[0].requires_grad
    assert all(p.requires_grad for p in parameters[1:])
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.actor.parameters())
