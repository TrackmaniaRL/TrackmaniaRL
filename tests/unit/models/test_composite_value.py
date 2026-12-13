from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy

import torch

from tests.unit._composite_value_fixtures import (
    _assert_nested_state_equal,
    _recurrent_core,
    _recurrent_value_model,
    _sequence_batch,
    _value_model,
)
from trackmaniarl.algorithms.value_based import DiscreteValueLearner
from trackmaniarl.algorithms.value_based.batches import ValueBatchView
from trackmaniarl.core.data import PriorityUpdate, TrainingBatch
from trackmaniarl.models.contracts import (
    FractionLossContext,
    ValuePhase,
    ValueSupport,
)
from trackmaniarl.models.strategies import LearnedFractionStrategy

_VALUE_DIAGNOSTICS = {
    "debug/q_selected_mean",
    "debug/q_target_mean",
    "debug/td_abs_mean",
    "debug/n_step_return_mean",
    "debug/bootstrap_zero_fraction",
    "debug/action_batch_entropy",
}


def _assert_sequence_update(
    metrics: Mapping[str, float], priorities: PriorityUpdate, batch: TrainingBatch
) -> None:
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert metrics.keys() >= _VALUE_DIAGNOSTICS
    assert priorities.transition_ids == list(batch.metadata["priority_transition_ids"])
    assert len(priorities.priorities) == batch.rewards.shape[0]


def _composed_returns(batch: TrainingBatch, positions: Sequence[int]) -> torch.Tensor:
    return torch.stack(
        [
            batch.rewards[:, position] + 0.9 * batch.rewards[:, position + 1]
            for position in positions[:-1]
        ],
        dim=1,
    )


def _assert_recurrent_burn_in_gradient(kind: str) -> None:
    core = _recurrent_core(kind, 3, 5)
    features = torch.randn(2, 4, 3, requires_grad=True)
    outputs = core.unroll(features, burn_in=2)
    weights = torch.arange(1, outputs.numel() + 1, dtype=outputs.dtype).reshape_as(outputs)
    (outputs * weights).sum().backward()
    assert torch.count_nonzero(features.grad[:, :2]) == 0
    assert torch.count_nonzero(features.grad[:, 2:]) > 0


def test_recurrent_burn_in_detaches_context_but_trains_suffix() -> None:
    for kind in ("gru", "mamba-torch"):
        _assert_recurrent_burn_in_gradient(kind)


def _assert_fraction_loss_updates_only_fraction_proposal() -> None:
    strategy = LearnedFractionStrategy(4, fraction_count=4, entropy_coefficient=0.0)
    features = torch.randn(2, 4, requires_grad=True)
    support = strategy.support(features, ValuePhase.TRAIN, None)
    boundaries = torch.randn(2, 3, requires_grad=True)
    midpoints = torch.randn(2, 4, requires_grad=True)
    auxiliary = strategy.auxiliary_loss(FractionLossContext(support, boundaries, midpoints))
    assert auxiliary is not None
    auxiliary.loss.backward()
    assert strategy.proposal.weight.grad is not None
    assert features.grad is None
    assert boundaries.grad is None
    assert midpoints.grad is None


def _assert_fraction_boundary_gradient_matches_fqf_objective() -> None:
    strategy = LearnedFractionStrategy(3, fraction_count=4, entropy_coefficient=0.0)
    boundaries = torch.tensor([[0.0, 0.2, 0.5, 0.8, 1.0]], requires_grad=True)
    support = ValueSupport(
        points=torch.tensor([[0.1, 0.35, 0.65, 0.9]]),
        weights=boundaries[:, 1:] - boundaries[:, :-1],
        boundaries=boundaries,
        entropy=torch.zeros(1),
    )
    boundary_values = torch.tensor([[2.0, 4.0, 7.0]])
    midpoint_values = torch.tensor([[1.0, 3.0, 6.0, 10.0]])
    auxiliary = strategy.auxiliary_loss(
        FractionLossContext(support, boundary_values, midpoint_values)
    )
    assert auxiliary is not None
    auxiliary.loss.backward()
    expected = 2 * boundary_values - midpoint_values[:, :-1] - midpoint_values[:, 1:]
    torch.testing.assert_close(boundaries.grad[:, 1:-1], expected)


def test_fraction_proposal_gradient_contracts() -> None:
    _assert_fraction_loss_updates_only_fraction_proposal()
    _assert_fraction_boundary_gradient_matches_fqf_objective()


def _assert_value_strategy_updates_from_sequence_batch(kind: str) -> None:
    learner = DiscreteValueLearner(
        _value_model(kind), target_tau=0.0, diagnostics_interval_updates=1
    )
    learner.setup({"seed": 7})
    batch = _sequence_batch()

    metrics, priorities = learner.update(batch)

    _assert_sequence_update(metrics, priorities, batch)


def test_all_value_strategies_update_from_sequence_sampler_batches() -> None:
    for kind in ("scalar", "qr", "iqn", "fqf"):
        _assert_value_strategy_updates_from_sequence_batch(kind)


def _assert_recurrent_learner_resume_continues_deterministically(kind: str) -> None:
    batch = _sequence_batch()
    learner = DiscreteValueLearner(_recurrent_value_model(kind), burn_in=1)
    learner.setup({"seed": 7})
    learner.update(batch)
    checkpoint = deepcopy(learner.state_dict())

    learner.update(batch)
    expected = deepcopy(learner.state_dict())

    restored = DiscreteValueLearner(_recurrent_value_model(kind), burn_in=1)
    restored.setup({"seed": 99})
    restored.load_state_dict(checkpoint)
    restored.update(batch)

    _assert_nested_state_equal(restored.state_dict(), expected)


def test_recurrent_learner_resume_continues_deterministically() -> None:
    for kind in ("gru", "mamba-torch"):
        _assert_recurrent_learner_resume_continues_deterministically(kind)


def test_sequence_view_does_not_compose_the_final_n_step_return_twice() -> None:
    batch = _sequence_batch()
    view = ValueBatchView.from_batch(batch)
    positions = view.training_positions(burn_in=0)

    returns, discounts = view.returns_and_discounts(positions)

    torch.testing.assert_close(
        returns[:, :-1],
        _composed_returns(batch, positions),
    )
    torch.testing.assert_close(returns[:, -1], batch.rewards[:, -1])
    torch.testing.assert_close(discounts[:, :-1], torch.full_like(discounts[:, :-1], 0.81))
    torch.testing.assert_close(discounts[:, -1], batch.bootstrap_discounts[:, -1])
