"""Shared models and batches for learner contract tests."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from enum import StrEnum
from typing import Any

import pytest
import torch
from torch import nn

from trackmaniarl.algorithms.common.execution import TorchExecutionConfig
from trackmaniarl.algorithms.common.torch import TorchPolicy
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.data import TrainingBatch
from trackmaniarl.models.actors import CategoricalActor, GaussianActor, GaussianActorConfig
from trackmaniarl.models.critics import (
    ContinuousQCritic,
    ContinuousValueCritic,
    QuantileCritic,
    QuantileCriticConfig,
)
from trackmaniarl.models.encoders import ConvolutionalSensorEncoder


def _tensor(value: object) -> torch.Tensor:
    assert isinstance(value, torch.Tensor)
    return value


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(4, 16), nn.SiLU())

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return _tensor(self.layers(observation.float()))


class ContinuousModel(nn.Module):
    q1: ContinuousQCritic | QuantileCritic
    q2: ContinuousQCritic | QuantileCritic

    def __init__(self, *, quantiles: int | None = None, critic_count: int = 2) -> None:
        super().__init__()
        self.actor = GaussianActor(Encoder(), GaussianActorConfig(16, 2))
        if quantiles is None:
            self.q1 = ContinuousQCritic(Encoder(), 16, 2)
            self.q2 = ContinuousQCritic(Encoder(), 16, 2)
        elif critic_count == 2:
            config = QuantileCriticConfig(16, 2, quantiles)
            self.q1 = QuantileCritic(Encoder(), config)
            self.q2 = QuantileCritic(Encoder(), config)
        else:
            self.critics = nn.ModuleList(
                [
                    QuantileCritic(Encoder(), QuantileCriticConfig(16, 2, quantiles))
                    for _ in range(critic_count)
                ]
            )


class ContinuousPpoModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.actor = GaussianActor(Encoder(), GaussianActorConfig(16, 2))
        self.value = ContinuousValueCritic(Encoder(), 16)


class RedqModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.actor = GaussianActor(Encoder(), GaussianActorConfig(16, 2))
        self.critics = nn.ModuleList([ContinuousQCritic(Encoder(), 16, 2) for _ in range(3)])


class _ColumnLogProbabilityActor(nn.Module):
    def __init__(self, actor: nn.Module) -> None:
        super().__init__()
        self.actor = actor

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        actions, log_probabilities = self.actor(observations)
        return actions, log_probabilities.unsqueeze(-1)


class _ColumnScalarCritic(nn.Module):
    def __init__(self, critic: nn.Module) -> None:
        super().__init__()
        self.critic = critic

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return _tensor(self.critic(observations, actions)).unsqueeze(-1)


class _MappingEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(4, 16), nn.SiLU())

    def forward(
        self,
        observation: dict[str, torch.Tensor] | None = None,
        **parts: torch.Tensor,
    ) -> torch.Tensor:
        values = observation if observation is not None else parts
        return _tensor(self.layers(torch.cat((values["track"], values["telemetry"]), dim=-1)))


class DiscreteValue(nn.Module):
    def __init__(self, action_count: int) -> None:
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Linear(16, action_count)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return _tensor(self.head(self.encoder(observation)))


class DiscreteSacModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.actor = CategoricalActor(Encoder(), 16, 3)
        self.q1 = DiscreteValue(3)
        self.q2 = DiscreteValue(3)


class BatchKind(StrEnum):
    CONTINUOUS = "continuous"
    DISCRETE = "discrete"


def _batch(kind: BatchKind, batch_size: int = 8) -> TrainingBatch:
    observations = torch.randn(batch_size, 4)
    actions = (
        torch.randint(0, 3, (batch_size,))
        if kind is BatchKind.DISCRETE
        else torch.tanh(torch.randn(batch_size, 2))
    )
    return TrainingBatch(
        data=observations,
        observations=observations,
        actions=actions,
        rewards=torch.randn(batch_size),
        next_observations=torch.randn(batch_size, 4),
        terminated=torch.zeros(batch_size, dtype=torch.bool),
        truncated=torch.zeros(batch_size, dtype=torch.bool),
        bootstrap_discounts=torch.full((batch_size,), 0.99),
        transition_ids=list(range(batch_size)),
    )


def _with_column_log_probabilities(model: Any) -> Any:
    model.actor = _ColumnLogProbabilityActor(model.actor)
    return model


def _with_column_scalar_outputs(model: Any) -> Any:
    _with_column_log_probabilities(model)
    if hasattr(model, "critics"):
        model.critics = nn.ModuleList([_ColumnScalarCritic(critic) for critic in model.critics])
    else:
        model.q1 = _ColumnScalarCritic(model.q1)
        model.q2 = _ColumnScalarCritic(model.q2)
    return model


def _mapping_continuous_case(
    quantiles: int | None = None,
) -> tuple[ContinuousModel, TrainingBatch]:
    model = ContinuousModel(quantiles=quantiles)
    for component in (model.actor, model.q1, model.q2):
        component.encoder = _MappingEncoder()
    batch = _batch(BatchKind.CONTINUOUS)
    return model, replace(
        batch,
        data=_split_observation(batch.observations),
        observations=_split_observation(batch.observations),
        next_observations=_split_observation(batch.next_observations),
    )


def _split_observation(observation: torch.Tensor) -> dict[str, torch.Tensor]:
    return {"track": observation[:, :2], "telemetry": observation[:, 2:]}


def _assert_policy_batches_single_chw_image() -> None:
    actor = GaussianActor(
        ConvolutionalSensorEncoder(channels=3, output_dim=8, hidden_dim=8),
        GaussianActorConfig(feature_dim=8, action_dim=2),
    )
    policy = TorchPolicy(actor, torch.device("cpu"))

    action = policy.act(torch.randn(3, 16, 16), mode=PolicyMode.EVALUATION)

    assert action.shape == (2,)


def _assert_update(learner: Any, batch: TrainingBatch) -> None:
    learner.execution = TorchExecutionConfig(device="cpu", precision="float32")
    learner.setup({"seed": 0})
    metrics, priorities = learner.update(batch)
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert priorities.transition_ids == batch.transition_ids
    assert len(priorities.priorities) == len(batch.transition_ids)
    assert "scaler" in learner.state_dict()


def _assert_batch_guards(learner: Any, batch: TrainingBatch) -> None:
    """Check all replay learners against the same malformed two-row batch."""
    learner.setup({"seed": 17})
    before = deepcopy(learner.model.state_dict())
    target = deepcopy(learner.target_model.state_dict())
    invalid = (
        replace(batch, transition_ids=[0]),
        replace(batch, importance_weights=torch.tensor([1.0])),
        replace(batch, importance_weights=torch.tensor([torch.nan, 1.0])),
        replace(batch, importance_weights=torch.tensor([torch.inf, 1.0])),
        replace(batch, importance_weights=torch.tensor([-0.5, 1.0])),
        replace(batch, importance_weights=torch.zeros(2)),
        replace(batch, rewards=torch.tensor([1.0, torch.nan])),
        replace(batch, bootstrap_discounts=torch.tensor([1.0, torch.inf])),
        replace(batch, observations=batch.observations * torch.nan),
        replace(batch, next_observations=batch.next_observations * torch.nan),
        replace(batch, actions=batch.actions * torch.nan),
    )
    for sample in invalid:
        with pytest.raises((ValueError, FloatingPointError, TypeError)):
            learner.update(sample)
        torch.testing.assert_close(learner.model.state_dict(), before, rtol=0, atol=0)
        torch.testing.assert_close(learner.target_model.state_dict(), target, rtol=0, atol=0)
        assert getattr(learner, "update_count", 0) == 0
        for name in (
            "optimizer",
            "critic_optimizer",
            "actor_optimizer",
            "alpha_optimizer",
            "fraction_optimizer",
        ):
            optimizer = getattr(learner, name, None)
            assert optimizer is None or not optimizer.state

    # A finite loss can still produce non-finite gradients in a custom module.
    primary = getattr(learner, "critic_optimizer", None) or learner.optimizer
    parameter = primary.param_groups[0]["params"][0]
    hook = parameter.register_hook(lambda grad: torch.full_like(grad, torch.inf))
    try:
        with pytest.raises(RuntimeError, match="non-finite"):
            learner.update(batch)
    finally:
        hook.remove()
    assert not primary.state
    assert getattr(learner, "update_count", 0) == 0
    torch.testing.assert_close(learner.model.state_dict(), before, rtol=0, atol=0)
    torch.testing.assert_close(learner.target_model.state_dict(), target, rtol=0, atol=0)

    # Gamma zero also disables a bootstrap at truncation. Invalid values must
    # never reach GaussianActor or contaminate train-mode normalization layers.
    successors = batch.next_observations.clone()
    successors[0] = torch.nan
    valid = replace(
        batch,
        truncated=torch.tensor([True, False]),
        bootstrap_discounts=torch.tensor([0.0, 0.9]),
        next_observations=successors,
    )
    metrics, _ = learner.update(valid)
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert torch.isnan(successors[0]).all()
