from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn

from tests.unit.learning._algorithm_fixtures import BatchKind, DiscreteSacModel, _batch
from trackmaniarl.algorithms import StableDiscreteSoftActorCritic
from trackmaniarl.algorithms.sac_support import discrete_batch
from trackmaniarl.algorithms.sd_sac_objectives import actor_diagnostics, soft_q_log_probabilities
from trackmaniarl.models.actors import CategoricalActor


class FixedValues(nn.Module):
    def __init__(self, values: list[float]) -> None:
        super().__init__()
        self.values = nn.Parameter(torch.tensor(values))
        self.saw_grad_enabled = False

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        self.saw_grad_enabled |= torch.is_grad_enabled()
        return self.values.expand(len(observations), -1)


def test_actor_gradient_matches_scalar_objective_without_a_critic_graph() -> None:
    model = nn.Module()
    model.actor = CategoricalActor(nn.Identity(), 4, 3)
    model.q1 = FixedValues([0.0, 0.1, 0.04])
    model.q2 = FixedValues([0.02, 0.08, 0.06])
    learner = StableDiscreteSoftActorCritic(
        model, entropy_penalty_reference="behavior", entropy_penalty_coefficient=0.005
    )
    learner.setup({"seed": 17})
    original = _batch(BatchKind.DISCRETE)
    batch = replace(
        original, metadata={"behavior_entropies": torch.ones(len(original.transition_ids))}
    )
    prepared = discrete_batch(learner._batch(batch))
    step = learner._actor_step(prepared, torch.tensor(0.01))
    actual = torch.autograd.grad(step.loss, model.actor.logits.bias)[0]
    p = model.actor.probabilities(prepared.observations)
    entropy = -(p * p.log()).sum(1)
    expected_loss = (p * (0.01 * p.log() - torch.tensor([0.01, 0.09, 0.05]))).sum(1).mean()
    expected_loss += 0.005 * (entropy - 1).square().mean()
    expected = torch.autograd.grad(expected_loss, model.actor.logits.bias)[0]

    assert torch.allclose(actual, expected)
    assert not model.q1.saw_grad_enabled
    assert not model.q2.saw_grad_enabled
    assert model.q1.values.grad is None
    assert model.q2.values.grad is None
    assert float(step.diagnostics["loss/entropy_penalty"]) == pytest.approx(
        float((0.005 * (entropy - 1).square().mean()).detach())
    )
    assert float(step.diagnostics["critic/action_value_spread"]) == pytest.approx(0.08)


def test_auxiliary_loss_restores_terminal_gradient_when_clipping_blocks_td() -> None:
    model = nn.Module()
    model.actor = CategoricalActor(nn.Identity(), 4, 3)
    model.q1, model.q2 = FixedValues([18.0, 0.0, 0.0]), FixedValues([18.0, 0.0, 0.0])
    learner = StableDiscreteSoftActorCritic(model, terminal_value_loss_coefficient=1.0)
    learner.setup({"seed": 17})
    learner.target_model.q1.values.data[0] = 19
    learner.target_model.q2.values.data[0] = 19
    batch = replace(
        _batch(BatchKind.DISCRETE),
        observations=torch.zeros(2, 4),
        next_observations=torch.zeros(2, 4),
        actions=torch.zeros(2, dtype=torch.long),
        rewards=torch.full((2,), -2.0),
        terminated=torch.tensor([True, False]),
        truncated=torch.tensor([False, True]),
        bootstrap_discounts=torch.zeros(2),
    )
    prepared = discrete_batch(learner._batch(batch))
    step = learner._critic_step(prepared, torch.tensor(0.01))
    step.loss.backward()
    assert float(step.diagnostics["critic/clip_blocked_gradient_fraction"]) == 1
    assert float(step.diagnostics["loss/terminal_value"]) == 800
    assert float(model.q1.values.grad[0]) == 40
    assert float(model.q2.values.grad[0]) == 40


def test_small_temperature_keeps_entropy_and_forward_kl_gradient_finite() -> None:
    values = torch.tensor([[0.0, 1.0]])
    alpha = torch.nextafter(torch.tensor(0.0), torch.tensor(1.0))
    target = soft_q_log_probabilities(values, alpha)
    logits = torch.tensor([[10.0, -10.0]], requires_grad=True)
    logp = logits.log_softmax(1)
    loss = -(target.exp() * logp).sum()
    gradient = torch.autograd.grad(loss, logits)[0]
    metrics = actor_diagnostics((logp.exp(), logp), (values, values), target)
    assert torch.isfinite(target).all()
    assert torch.isfinite(loss)
    assert torch.allclose(gradient, torch.tensor([[1.0, -1.0]]), atol=1e-6)
    assert all(bool(torch.isfinite(value)) for value in metrics.values())
    assert float(metrics["policy/soft_q_entropy"]) == 0


def _learner() -> StableDiscreteSoftActorCritic:
    learner = StableDiscreteSoftActorCritic(
        DiscreteSacModel(),
        entropy_penalty_coefficient=0,
        execution={"device": "cpu", "torch_threads": 1},
    )
    learner.setup({"seed": 17})
    return learner


class _MixedValues(nn.Module):
    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        result = observation.new_ones((len(observation), 3))
        result[[0, 2]] = float("nan")
        return result


def test_only_true_terminal_rows_ignore_invalid_continuation_in_mixed_batch() -> None:
    learner = _learner()
    original = _batch(BatchKind.DISCRETE)
    terminal = torch.zeros(len(original.transition_ids), dtype=torch.bool)
    terminal[[0, 2]] = True
    discounts = original.bootstrap_discounts.clone()
    discounts[terminal] = 0
    batch = replace(original, terminated=terminal, bootstrap_discounts=discounts)
    learner.target_model.q1 = _MixedValues()
    learner.target_model.q2 = _MixedValues()
    targets = learner._critic_targets(discrete_batch(batch), torch.tensor(0.2))
    assert torch.isfinite(targets).all()
    assert torch.equal(targets[terminal], batch.rewards[terminal])
    assert (targets[~terminal] > batch.rewards[~terminal]).all()


def test_saturated_forward_kl_has_a_gradient_toward_the_missed_best_action() -> None:
    model = nn.Module()
    model.actor = CategoricalActor(nn.Identity(), 4, 3)
    model.q1, model.q2 = FixedValues([0, 0, 1.0]), FixedValues([0, 0, 1.0])
    learner = StableDiscreteSoftActorCritic(
        model, actor_objective="soft_q_forward_kl", entropy_penalty_coefficient=0
    )
    learner.setup({"seed": 17})
    with torch.no_grad():
        model.actor.logits.weight.zero_()
        model.actor.logits.bias.copy_(torch.tensor([1000.0, 0.0, -1000.0]))
    batch = replace(_batch(BatchKind.DISCRETE), observations=torch.zeros(2, 4))
    step = learner._actor_step(discrete_batch(learner._batch(batch)), torch.tensor(0.01))
    gradient = torch.autograd.grad(step.loss, model.actor.logits.bias)[0]
    assert torch.isfinite(step.loss)
    assert torch.allclose(gradient, torch.tensor([1.0, 0.0, -1.0]), atol=1e-6)
    assert model.q1.values.grad is None
    assert not model.q1.saw_grad_enabled
    assert float(step.diagnostics["policy/q_greedy_regret"]) == 1
    assert float(step.diagnostics["policy/q_greedy_agreement"]) == 0
    assert all(torch.isfinite(v) for v in step.diagnostics.values())


def test_opposing_twin_critic_errors_keep_their_replay_priority() -> None:
    model = nn.Module()
    model.actor = CategoricalActor(nn.Identity(), 4, 3)
    model.q1, model.q2 = FixedValues([2.0] * 3), FixedValues([-2.0] * 3)
    learner = StableDiscreteSoftActorCritic(model, entropy_penalty_coefficient=0)
    learner.setup({"seed": 17})
    batch = replace(
        _batch(BatchKind.DISCRETE),
        rewards=torch.zeros(8),
        terminated=torch.ones(8, dtype=torch.bool),
        bootstrap_discounts=torch.zeros(8),
    )
    _, priorities = learner.update(batch)
    assert priorities.transition_ids == batch.transition_ids
    assert priorities.priorities == pytest.approx([2.0] * 8)
