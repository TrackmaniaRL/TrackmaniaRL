"""Behavioral contracts of the optional, map-independent reference action filter."""

from __future__ import annotations

import json

import pytest
import torch

from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.policies import (
    ReferenceActionSupport,
    ReferenceSupportConfig,
    ReferenceSupportRequest,
)


def _support() -> ReferenceActionSupport:
    return ReferenceActionSupport(
        torch.tensor([[0.0], [0.1], [0.2]]),
        torch.tensor([0, 1, 1]),
        config=ReferenceSupportConfig(action_count=3, neighbors=3, max_squared_distance=1.0),
    )


def test_on_off_preserves_proposal_and_logs_intervention_scale() -> None:
    support = _support()
    values = torch.tensor([2.0, 1.0, 4.0])
    original = support.apply(values, torch.zeros(1), request=ReferenceSupportRequest(enabled=False))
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
    support = ReferenceActionSupport(
        features, actions, config=ReferenceSupportConfig(action_count=2)
    )
    features.fill_(100)
    actions.fill_(1)
    assert support.apply(torch.tensor([0.0, 1.0]), torch.zeros(1)).selected_action == 0


def test_training_mode_is_rejected_even_when_disabled() -> None:
    with pytest.raises(ValueError, match="evaluation-only"):
        _support().apply(
            torch.ones(3),
            torch.zeros(1),
            request=ReferenceSupportRequest(mode=PolicyMode.ONLINE, enabled=False),
        )


@pytest.mark.parametrize(
    "values", [torch.tensor([float("nan"), 0.0, 1.0]), torch.full((3,), -torch.inf)]
)
def test_invalid_q_values_are_not_silently_selected(values: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="Q values"):
        _support().apply(values, torch.zeros(1))


@pytest.mark.parametrize(
    "actions", [torch.tensor([0.0, 1.0]), torch.tensor([0, 3]), torch.tensor([0])]
)
def test_invalid_action_bank_is_rejected(actions: torch.Tensor) -> None:
    with pytest.raises(ValueError, match="reference action"):
        ReferenceActionSupport(
            torch.zeros(2, 1), actions, config=ReferenceSupportConfig(action_count=3)
        )


def test_empty_reference_bank_is_rejected_with_a_clear_error() -> None:
    with pytest.raises(ValueError, match="nonempty"):
        ReferenceActionSupport(
            torch.empty(0, 1),
            torch.empty(0, dtype=torch.long),
            config=ReferenceSupportConfig(action_count=3),
        )


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int16])
def test_full_range_of_small_integer_actions_is_accepted(dtype: torch.dtype) -> None:
    last = torch.iinfo(dtype).max
    support = ReferenceActionSupport(
        torch.zeros(1, 1),
        torch.tensor([last], dtype=dtype),
        config=ReferenceSupportConfig(action_count=last + 1),
    )
    assert support.apply(torch.ones(last + 1), torch.zeros(1)).selected_action == last


def test_intervention_gap_is_serializable_even_at_half_precision_limits() -> None:
    values = torch.tensor([-65504, -65504, 65504], dtype=torch.float16)
    record = _support().apply(values, torch.zeros(1)).log_record()
    assert json.loads(json.dumps(record, allow_nan=False))["q_gap"] == 131008


def test_unrepresentable_intervention_gap_is_rejected() -> None:
    values = torch.tensor([-1e308, -1e308, 1e308], dtype=torch.float64)
    with pytest.raises(ValueError, match="Q gap"):
        _support().apply(values, torch.zeros(1))


def test_historical_neighbor_votes_match_the_original_tensor_calculation() -> None:
    generator = torch.Generator().manual_seed(17)
    features = torch.randn(37, 10, generator=generator)
    actions = torch.randint(78, (37,), generator=generator)
    support = ReferenceActionSupport(
        features, actions, config=ReferenceSupportConfig(action_count=78)
    )
    for query in features[::4]:
        distances = (features - query).square().sum(dim=-1)
        selected = distances.topk(15, largest=False).indices
        expected = torch.bincount(actions[selected], minlength=78)
        torch.testing.assert_close(support.votes(query), expected)


@pytest.mark.parametrize("distance", [float("nan"), float("inf"), -1.0])
def test_invalid_distance_configuration_is_rejected(distance: float) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        ReferenceSupportConfig(action_count=3, max_squared_distance=distance)
