from __future__ import annotations

import pytest
import torch

from trackmaniarl.core.contracts import ActionSelectionRequest, PolicyMode
from trackmaniarl.trackmania.actions import TrackmaniaActionSelector


def test_compact_exploration_obeys_mask_and_rejects_empty_support() -> None:
    selector = TrackmaniaActionSelector({"action_ids": (3, 39, 75)})
    values = torch.tensor([[-torch.inf, 0.0, -torch.inf]])
    request = ActionSelectionRequest(PolicyMode.ONLINE, 1.0)
    assert selector.select(values, values.argmax(-1), request).item() == 1
    with pytest.raises(ValueError, match="allowed action"):
        selector.select(torch.full_like(values, -torch.inf), values.argmax(-1), request)


@pytest.mark.parametrize("epsilon", [0.0, 1.0])
def test_changed_mask_overrides_both_action_holds(epsilon: float) -> None:
    selector = TrackmaniaActionSelector(
        {"action_ids": (3, 39), "minimum_action_hold_steps": 3, "exploration_hold_steps": 3}
    )
    request = ActionSelectionRequest(PolicyMode.ONLINE, epsilon)
    values = torch.tensor([[0.0, -torch.inf]])
    assert selector.select(values, values.argmax(-1), request).item() == 0
    values = values.flip(-1)
    assert selector.select(values, values.argmax(-1), request).item() == 1
    # The replacement action starts its own hold, even when both actions become legal.
    values = torch.tensor([[1.0, 0.0]])
    assert selector.select(values, values.argmax(-1), request).item() == 1
