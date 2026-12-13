"""Check expert guidance and residual controls."""

import pytest
import torch

from trackmaniarl.algorithms.value_based.objectives import ValueObjectiveContext
from trackmaniarl.experiments.shortcut_demonstrations import AnnealedExpertObjective
from trackmaniarl.experiments.shortcut_residual import REFERENCE_ACTION, residual_tick_action


def test_guidance_is_strong_offline_then_disappears_without_constraining_actions() -> None:
    objective = AnnealedExpertObjective(release_transitions=250_000)
    values = torch.zeros((2, 127))
    context = ValueObjectiveContext(
        values,
        torch.tensor([0, 126]),
        torch.tensor([True, True]),
        {"demo_flags": (True, True), "collected_transition_count": 0},
    )
    initial = objective.loss(context)
    assert initial is not None
    assert torch.isfinite(initial)
    assert initial > 0
    context.metadata["collected_transition_count"] = 125_000
    online = objective.loss(context)
    assert online is not None
    torch.testing.assert_close(online, initial * 0.05)
    context.metadata["collected_transition_count"] = 250_000
    assert objective.loss(context) is None
    del context.metadata["collected_transition_count"]
    with pytest.raises(ValueError, match="counter"):
        objective.loss(context)


def test_neutral_correction_preserves_all_native_commands_and_tick_edges() -> None:
    for reference in range(78):
        for offset in range(5):
            assert residual_tick_action(reference, REFERENCE_ACTION, offset) == reference
