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


def test_changed_mask_overrides_both_action_holds(subtests: pytest.Subtests) -> None:
    only_first = torch.tensor([[0.0, -torch.inf]])
    only_second = only_first.flip(-1)
    both = torch.tensor([[1.0, 0.0]])
    for epsilon in (0.0, 1.0):
        with subtests.test(epsilon=epsilon):
            selector = TrackmaniaActionSelector(
                {"action_ids": (3, 39), "minimum_action_hold_steps": 3, "exploration_hold_steps": 3}
            )
            request = ActionSelectionRequest(PolicyMode.ONLINE, epsilon)
            # Even when both actions become legal, the replacement keeps its own hold.
            actions = [
                selector.select(values, values.argmax(-1), request).item()
                for values in (only_first, only_second, both)
            ]
            assert actions == [0, 1, 1]
