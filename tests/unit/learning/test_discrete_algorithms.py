"""Discrete learner, model, and optimizer contract tests."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch import nn

from tests.unit.learning._algorithm_fixtures import (
    BatchKind,
    DiscreteSacModel,
    Encoder,
    _assert_update,
    _batch,
)
from trackmaniarl.algorithms import (
    AdaptiveGradientClipper,
    StableDiscreteSoftActorCritic,
)
from trackmaniarl.algorithms.common.torch import polyak_update, weighted_mean
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.models.actors import GaussianActor, GaussianActorConfig


def test_discrete_sac_updates_without_shape_or_target_errors() -> None:
    _assert_update(StableDiscreteSoftActorCritic(DiscreteSacModel()), _batch(BatchKind.DISCRETE))
    learner = StableDiscreteSoftActorCritic(
        DiscreteSacModel(), learning_rate=0.03, execution={"device": "cpu"}
    )
    learner.setup({"seed": 17})
    batch = _batch(BatchKind.DISCRETE)
    critic = learner.model.q1
    outputs = []

    def record(module: nn.Module, inputs: Any, output: torch.Tensor) -> None:
        outputs.append(output.detach().clone())

    hook = critic.register_forward_hook(record)
    with patch.object(learner, "autocast", lambda: torch.autocast("cpu", dtype=torch.bfloat16)):
        learner.update(batch)
    hook.remove()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        updated = critic(batch.observations)
    assert len(outputs) == 2
    assert not torch.equal(outputs[0], updated)
    torch.testing.assert_close(outputs[1], updated, rtol=0, atol=0)


def test_importance_weights_are_normalized_after_per_sample_reduction() -> None:
    losses = torch.tensor([1.0, 3.0])
    weights = torch.tensor([1.0, 0.5])

    loss = weighted_mean(losses, weights)

    assert loss == torch.tensor(5.0 / 3.0)


def _assert_gaussian_actor_evaluation_uses_distribution_mean() -> None:
    actor = GaussianActor(nn.Identity(), GaussianActorConfig(2, 1))
    with torch.no_grad():
        actor.mean.weight.zero_()
        actor.mean.bias.fill_(0.5)

    _, _, latent = actor.sample_with_latent(torch.zeros(4, 2), mode=PolicyMode.EVALUATION)

    assert torch.equal(latent, torch.full((4, 1), 0.5))


def _assert_gaussian_actor_scores_actions_in_asymmetric_environment_bounds() -> None:
    actor = GaussianActor(
        Encoder(),
        GaussianActorConfig(
            16,
            3,
            action_low=(0.0, 0.0, -1.0),
            action_high=(1.0, 1.0, 1.0),
        ),
    )
    observations = torch.randn(8, 4)

    actions, sampled_log_probabilities, latent_actions = actor.sample_with_latent(observations)
    evaluated_log_probabilities, _ = actor.evaluate_latent_actions(observations, latent_actions)

    assert torch.all((actions[:, :2] >= 0.0) & (actions[:, :2] <= 1.0))
    assert torch.all((actions[:, 2] >= -1.0) & (actions[:, 2] <= 1.0))
    assert torch.allclose(evaluated_log_probabilities, sampled_log_probabilities, atol=1e-5)


def _assert_gaussian_actor_rescores_exact_latent_when_action_saturates() -> None:
    actor = GaussianActor(nn.Identity(), GaussianActorConfig(1, 1))
    actor.mean.weight.data.zero_()
    actor.mean.bias.data.fill_(12.0)
    assert isinstance(actor.log_std, nn.Linear)
    actor.log_std.weight.data.zero_()
    actor.log_std.bias.data.fill_(-5.0)

    action, sampled_log_probability, latent_action = actor.sample_with_latent(torch.zeros(1, 1))
    evaluated_log_probability, _ = actor.evaluate_latent_actions(torch.zeros(1, 1), latent_action)

    assert action.item() == 1.0
    assert torch.allclose(evaluated_log_probability, sampled_log_probability)


def _assert_gaussian_actor_entropy_accounts_for_squashing() -> None:
    actor = GaussianActor(nn.Identity(), GaussianActorConfig(1, 1))
    actor.mean.weight.data.zero_()
    assert isinstance(actor.log_std, nn.Linear)
    actor.log_std.weight.data.zero_()
    actor.log_std.bias.data.zero_()
    observation = torch.zeros(128, 1)
    latent_actions = torch.zeros_like(observation)

    torch.manual_seed(3)
    actor.mean.bias.data.zero_()
    _, centered_entropy = actor.evaluate_latent_actions(observation, latent_actions)
    torch.manual_seed(3)
    actor.mean.bias.data.fill_(8.0)
    _, saturated_entropy = actor.evaluate_latent_actions(observation, latent_actions)

    assert saturated_entropy.mean() < centered_entropy.mean() - 5.0


def test_gaussian_actor_samples_and_scores_bounded_actions(subtests: pytest.Subtests) -> None:
    with subtests.test(mode="evaluation", expected="distribution mean"):
        _assert_gaussian_actor_evaluation_uses_distribution_mean()
    with subtests.test(bounds="asymmetric"):
        _assert_gaussian_actor_scores_actions_in_asymmetric_environment_bounds()
    with subtests.test(saturation="latent probability"):
        _assert_gaussian_actor_rescores_exact_latent_when_action_saturates()
    with subtests.test(saturation="entropy correction"):
        _assert_gaussian_actor_entropy_accounts_for_squashing()


def test_polyak_update_copies_batch_norm_buffers() -> None:
    source = nn.BatchNorm1d(2)
    target = nn.BatchNorm1d(2)
    source.train()
    source(torch.tensor([[2.0, 4.0], [6.0, 8.0]]))
    polyak_update(source, target, 0.5)
    assert source.running_mean is not None
    assert target.running_mean is not None
    assert source.running_var is not None
    assert target.running_var is not None
    assert torch.equal(target.running_mean, source.running_mean)
    assert torch.equal(target.running_var, source.running_var)


def test_adaptive_gradient_clipper_limits_spikes_and_restores_state() -> None:
    parameter = nn.Parameter(torch.ones(2))
    clipper = AdaptiveGradientClipper(decay=0.5, warmup_steps=0, clip_factor=1.0)
    parameter.grad = torch.ones_like(parameter)
    baseline = clipper([parameter])
    prior_ema = baseline.ema_norm
    parameter.grad = torch.full_like(parameter, 100.0)

    spike = clipper([parameter])

    assert baseline.coefficient == 1.0
    assert spike.clipped
    assert float(parameter.grad.norm()) == pytest.approx(prior_ema)
    assert spike.ema_norm > prior_ema
    restored = AdaptiveGradientClipper()
    restored.load_state_dict(clipper.state_dict())
    assert restored.step_count == clipper.step_count
    assert restored.ema_norm == clipper.ema_norm
