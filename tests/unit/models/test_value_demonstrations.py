from __future__ import annotations

import pytest
import torch

from tests.unit._composite_value_fixtures import _scalar_model, _sequence_batch
from trackmaniarl.algorithms.value_based import DiscreteValueLearner
from trackmaniarl.algorithms.value_based.objectives import (
    DemonstrationCrossEntropyObjective,
    DemonstrationMarginObjective,
    DemonstrationProgressWindowCrossEntropyObjective,
    ValueObjective,
    ValueObjectiveContext,
)
from trackmaniarl.core.data import TrainingBatch


def _assert_rejects_masked_action(objective: ValueObjective) -> None:
    context = ValueObjectiveContext(
        expected_values=torch.tensor([[[1.0, 2.0, 3.0]]]),
        actions=torch.tensor([[2]]),
        valid=torch.ones((1, 1), dtype=torch.bool),
        metadata={"demo_flags": (True,)},
        action_mask=torch.tensor([True, True, False]),
    )
    with pytest.raises(ValueError, match="excluded by policy_action_ids"):
        objective.loss(context)


def test_demonstration_objectives_check_masks_only_for_valid_expert_actions(
    subtests: pytest.Subtests,
) -> None:
    for objective in (DemonstrationMarginObjective, DemonstrationCrossEntropyObjective):
        with subtests.test(objective=objective.__name__, row="expert"):
            _assert_rejects_masked_action(objective())
        with subtests.test(objective=objective.__name__, row="non-demo or padded"):
            _assert_ignores_masked_actions(objective())


def _assert_ignores_masked_actions(objective: ValueObjective) -> None:
    context = ValueObjectiveContext(
        expected_values=torch.tensor([[[4.0, 0.0], [0.0, 4.0], [0.0, 4.0]]]),
        actions=torch.tensor([[0, 1, 1]]),
        valid=torch.tensor([[True, True, False]]),
        metadata={"demo_flags": (True, False, True)},
        action_mask=torch.tensor([True, False]),
    )

    loss = objective.loss(context)
    assert loss is not None
    assert torch.isfinite(loss)


def _progress_context() -> ValueObjectiveContext:
    return ValueObjectiveContext(
        expected_values=torch.tensor([[[4.0, 0.0], [4.0, 0.0], [0.0, 4.0]]]),
        actions=torch.tensor([[0, 1, 1]]),
        valid=torch.ones((1, 3), dtype=torch.bool),
        metadata={
            "demo_flags": (True, True, True),
            "demonstration_progress_fractions": (0.40, 0.65, 0.85),
        },
    )


def test_demonstration_progress_objective_only_trains_selected_windows() -> None:
    context = _progress_context()
    first = DemonstrationProgressWindowCrossEntropyObjective(windows=((0.60, 0.70),))
    both = DemonstrationProgressWindowCrossEntropyObjective(windows=((0.60, 0.70), (0.80, 0.90)))

    first_loss = first.loss(context)
    both_loss = both.loss(context)
    assert first_loss is not None
    assert both_loss is not None
    assert first_loss > both_loss


def _add_switch_metadata(batch: TrainingBatch) -> None:
    count = len(batch.transition_ids)
    batch.metadata.update(
        {
            "demo_flags": (True,) * count,
            "demonstration_steering_switches": tuple(index % 2 == 0 for index in range(count)),
        }
    )


def test_sequence_demo_objective_aligns_switch_metadata_to_training_positions() -> None:
    objective = DemonstrationCrossEntropyObjective(steering_switch_weight=4.0)
    learner = DiscreteValueLearner(
        _scalar_model(), objectives=(objective,), diagnostics_interval_updates=1
    )
    learner.setup({"seed": 7})
    batch = _sequence_batch()
    _add_switch_metadata(batch)
    metrics, _ = learner.update(batch)
    assert metrics["loss/objectives"] > 0.0
    assert 0.0 < metrics["debug/demo_steering_switch_fraction"] < 1.0
