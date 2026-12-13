"""Check how nearby examples and policy masks affect action selection."""

from __future__ import annotations

import json

import pytest
import torch

from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.policies import (
    ActionFilterRequest,
    NearestNeighborActionFilter,
    NeighborFilterConfig,
)


def _support() -> NearestNeighborActionFilter:
    return NearestNeighborActionFilter(
        torch.tensor([[0.0], [0.1], [0.2]]),
        torch.tensor([0, 1, 1]),
        config=NeighborFilterConfig(action_count=3, neighbors=3, max_squared_distance=1.0),
    )


def test_on_off_preserves_proposal_and_logs_intervention_scale() -> None:
    support = _support()
    values = torch.tensor([2.0, 1.0, 4.0])
    original = support.apply(values, torch.zeros(1), request=ActionFilterRequest(enabled=False))
    filtered = support.apply(values, torch.zeros(1))
    assert original.selected_action == original.proposed_action == 2
    assert filtered.proposed_action == 2
    assert filtered.selected_action == 0  # Q wins over the more frequent reference action.
    assert filtered.log_record() == {
        "proposed_action": 2,
        "selected_action": 0,
        "intervened": True,
        "q_gap": 2.0,
        "supported_action_count": 2,
        "nearest_squared_distance": 0.0,
        "reason": "supported",
    }
    torch.testing.assert_close(values, torch.tensor([2.0, 1.0, 4.0]))


def test_existing_exclusions_are_preserved_and_empty_intersection_falls_back() -> None:
    support = _support()
    partial = support.apply(torch.tensor([-torch.inf, 1.0, 4.0]), torch.zeros(1))
    assert partial.selected_action == 1
    assert torch.isneginf(partial.values[0])
    values = torch.tensor([-torch.inf, -torch.inf, 4.0])
    decision = support.apply(values, torch.zeros(1))
    assert decision.reason == "empty_intersection"
    assert decision.selected_action == 2
    torch.testing.assert_close(decision.values, values)


def test_far_queries_fall_back_and_have_no_effect_on_later_decisions() -> None:
    support = _support()
    values = torch.tensor([[2.0, 1.0, 4.0]])
    before = support.apply(values, torch.zeros(1))
    far = support.apply(values, torch.tensor([10.0]))
    after = support.apply(values, torch.zeros(1))
    assert far.reason == "distant"
    assert far.selected_action == 2
    assert before.log_record() == after.log_record()
    assert after.values.shape == (1, 3)


def test_reference_snapshot_does_not_change_when_caller_mutates_bank() -> None:
    features, actions = torch.zeros(2, 1), torch.tensor([0, 0])
    support = NearestNeighborActionFilter(
        features,
        actions,
        config=NeighborFilterConfig(action_count=2, neighbors=2, max_squared_distance=1.0),
    )
    features.fill_(100)
    actions.fill_(1)
    assert support.apply(torch.tensor([0.0, 1.0]), torch.zeros(1)).selected_action == 0


def test_training_mode_is_rejected_even_when_disabled() -> None:
    with pytest.raises(ValueError, match="evaluation-only"):
        _support().apply(
            torch.ones(3),
            torch.zeros(1),
            request=ActionFilterRequest(mode=PolicyMode.ONLINE, enabled=False),
        )


def test_intervention_gap_is_serializable_even_at_half_precision_limits() -> None:
    values = torch.tensor([-65504, -65504, 65504], dtype=torch.float16)
    record = _support().apply(values, torch.zeros(1)).log_record()
    assert json.loads(json.dumps(record, allow_nan=False))["q_gap"] == 131008
