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
from trackmaniarl.algorithms.sac.support import SACBatch, continuous_batch, frozen_modules
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.data import BatchRequest, Transition
from trackmaniarl.core.replay import InMemoryReplayStore, UniformSampler
from trackmaniarl.core.runtime.components import TensorFeaturePipeline
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.project.scaffold_run_templates import (
    _trackmania_actor_critic_config,
    _trackmania_sd_sac_comparison,
    _trackmania_sensor_config,
    _trackmania_vision_config,
)

_CPU = {"device": "cpu", "precision": "float32", "torch_threads": 1}
_CONTINUOUS = ("sac", "redq", "tqc")
_SOFT_LEARNERS = (*_CONTINUOUS, "sd-sac")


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


def test_soft_templates_and_resolver_require_one_step(
    subtests: pytest.Subtests, tmp_path: Path
) -> None:
    _check_sd_sac_comparison(tmp_path)
    for name in _SOFT_LEARNERS:
        profiles = {
            "telemetry": _trackmania_actor_critic_config(name),
            "vision": _trackmania_vision_config(name),
            "sensor": _trackmania_sensor_config(name),
            "fusion": _trackmania_sensor_config(name, fusion=True),
        }
        for profile, source in profiles.items():
            with subtests.test(learner=name, profile=profile):
                config = yaml.safe_load(source)
                assert RunSpec.model_validate(config).training.n_step == 1
                if profile == "telemetry":
                    config["training"]["n_step"] = 3
                    with pytest.raises(ValueError, match=r"training\.n_step=1"):
                        resolve_run(RunSpec.model_validate(config), base_dir=tmp_path)


def _check_sd_sac_comparison(tmp_path: Path) -> None:
    config = yaml.safe_load(_trackmania_actor_critic_config("sd-sac"))
    components = config["components"]
    assert components["sampler"]["class_path"].endswith(":PrioritizedSampler")
    assert _learner("sd-sac")._desired_entropy(78) == pytest.approx(4.269575)
    config = yaml.safe_load(_trackmania_sd_sac_comparison())
    components = config["components"]
    assert not {"beta", "per_beta_final", "per_beta_anneal_transitions"}.intersection(
        config["training"]
    )
    components["learner"]["kwargs"]["execution"] = _CPU
    components.pop("environment")
    components.pop("evaluator")
    config.pop("evaluation")
    run = resolve_run(RunSpec.model_validate(config), base_dir=tmp_path)
    try:
        assert isinstance(run.sampler, UniformSampler)
        assert isinstance(run.learner, StableDiscreteSoftActorCritic)
        assert run.learner._desired_entropy(78) == 0.8
        assert run.learner.backup_entropy_coefficient == 0.01
    finally:
        run.logger.close()


def test_soft_targets_use_one_step_entropy_and_mask_inactive_bootstraps(
    subtests: pytest.Subtests,
) -> None:
    for name in _CONTINUOUS:
        with subtests.test(learner=name, target="one-step entropy"):
            _check_soft_target(name)
        with subtests.test(learner=name, target="invalid continuation"):
            _check_bootstrap_mask(name)


def _check_soft_target(name: str) -> None:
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


def _check_bootstrap_mask(name: str) -> None:
    def poison_first_row(_module: nn.Module, _inputs: Any, values: torch.Tensor) -> torch.Tensor:
        values[0] = torch.nan
        return values

    batch = replace(
        _batch(BatchKind.CONTINUOUS, 2),
        terminated=torch.tensor([True, False]),
        truncated=torch.tensor([False, True]),
        bootstrap_discounts=torch.tensor([0.0, 0.9]),
    )
    learner = _learner(name)
    learner.setup({"seed": 17})
    target = learner.target_model
    critics = target.critics if hasattr(target, "critics") else (target.q1, target.q2)
    for critic in critics:
        critic.register_forward_hook(poison_first_row)
    invalid = replace(
        batch,
        terminated=batch.truncated,
        truncated=batch.terminated,
        bootstrap_discounts=batch.bootstrap_discounts.flip(0),
    )
    before = deepcopy(learner.model.state_dict())
    with pytest.raises(FloatingPointError, match="bootstrap target"):
        learner.update(invalid)
    torch.testing.assert_close(learner.model.state_dict(), before, rtol=0, atol=0)
    assert not learner.critic_optimizer.state
    metrics, _ = learner.update(batch)
    assert torch.isfinite(torch.tensor(metrics["loss/critic"]))


def test_opposing_critic_residuals_keep_replay_mass(subtests: pytest.Subtests) -> None:
    for name in _SOFT_LEARNERS:
        with subtests.test(learner=name):
            _check_critic_priorities(name)


def _check_critic_priorities(name: str) -> None:
    learner = _learner(name)
    learner.setup({"seed": 17})
    kind = BatchKind.DISCRETE if name == "sd-sac" else BatchKind.CONTINUOUS
    size = 8 if name == "sd-sac" else 1
    batch = replace(
        _batch(kind, size),
        rewards=torch.zeros(size),
        terminated=torch.ones(size, dtype=torch.bool),
        bootstrap_discounts=torch.zeros(size),
        transition_ids=list(reversed(range(size))),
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
    assert priorities.transition_ids == batch.transition_ids
    assert priorities.priorities == pytest.approx([expected] * size)
    assert learner.execution_manifest()["priority_rule"] == (
        "mean-quantile-huber-v1" if name == "tqc" else "mean-absolute-td-v1"
    )


def _check_critic_trainability_after_failure() -> None:
    model = ContinuousModel()
    next(model.q1.parameters()).requires_grad_(False)
    before = [parameter.requires_grad for parameter in model.parameters()]
    with frozen_modules((model.q1, model.q2)):
        assert all(not parameter.requires_grad for parameter in model.q1.parameters())
    with pytest.raises(RuntimeError, match="injected"), frozen_modules((model.q1, model.q2)):
        raise RuntimeError("injected")
    assert [parameter.requires_grad for parameter in model.parameters()] == before


def test_actor_update_preserves_critic_trainability(subtests: pytest.Subtests) -> None:
    with subtests.test(outcome="actor failure"):
        _check_critic_trainability_after_failure()
    for name in _CONTINUOUS:
        with subtests.test(learner=name, outcome="completed update"):
            _check_actor_gradients(name, continuous_batch(_batch(BatchKind.CONTINUOUS)))


def _check_actor_gradients(name: str, prepared: SACBatch) -> None:
    learner = _learner(name)
    learner.setup({"seed": 17})
    model = learner.model
    critics = model.critics if hasattr(model, "critics") else (model.q1, model.q2)
    parameters = [p for critic in critics for p in critic.parameters()]
    parameters[0].requires_grad_(False)
    if name == "redq":
        learner._actor_step(prepared)
    else:
        learner._actor_step(prepared, torch.tensor(0.2))
    assert all(p.grad is None for p in parameters)
    assert not parameters[0].requires_grad
    assert all(p.requires_grad for p in parameters[1:])
    assert any(p.grad is not None and p.grad.norm() > 0 for p in model.actor.parameters())


def test_late_amp_failure_requires_complete_restore(subtests: pytest.Subtests) -> None:
    for name in _SOFT_LEARNERS:
        phases = ("actor",) if name == "redq" else ("actor", "alpha")
        for phase in phases:
            with subtests.test(learner=name, phase=phase):
                _check_failed_phase(name, phase)


def _check_failed_phase(name: str, phase: str) -> None:
    learner = _learner(name)
    learner.setup({"seed": 17})
    learner.scaler = torch.amp.GradScaler("cpu", enabled=True)
    kind = BatchKind.DISCRETE if name == "sd-sac" else BatchKind.CONTINUOUS
    batch = _batch(kind)
    before = deepcopy(learner.state_dict())
    optimizer = getattr(learner, f"{phase}_optimizer")
    parameter = optimizer.param_groups[0]["params"][0]
    with (
        parameter.register_hook(lambda grad: torch.full_like(grad, torch.inf)),
        pytest.raises(FloatingPointError, match="AMP gradient overflow"),
    ):
        learner.update(batch)

    assert learner.critic_optimizer.state
    assert not optimizer.state
    torch.testing.assert_close(learner.target_model.state_dict(), before["target_model"])
    for operation in (learner.state_dict, learner.policy, lambda: learner.update(batch)):
        with pytest.raises(RuntimeError, match="restore"):
            operation()

    learner.load_state_dict(before)
    assert not learner.critic_optimizer.state
    learner.update(batch)
    assert optimizer.state[parameter]["step"].item() == 1
    assert learner.state_dict()["critic_optimizer"]["state"]
