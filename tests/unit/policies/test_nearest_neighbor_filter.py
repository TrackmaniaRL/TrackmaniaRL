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


def test_filter_logs_proposal_and_intervention_gap(subtests: pytest.Subtests) -> None:
    with subtests.test(case="enabled and disabled"):
        _check_logged_decision()
    with subtests.test(case="half precision limits"):
        values = torch.tensor([-65504, -65504, 65504], dtype=torch.float16)
        record = _support().apply(values, torch.zeros(1)).log_record()
        assert json.loads(json.dumps(record, allow_nan=False))["q_gap"] == 131008


def _check_logged_decision() -> None:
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
        "filter_version": "nearest-neighbor-v1",
        "reference_sha256": support.reference_sha256,
    }
    assert original.log_record()["reference_sha256"] == support.reference_sha256
    torch.testing.assert_close(values, torch.tensor([2.0, 1.0, 4.0]))


def test_unsupported_queries_preserve_the_proposal_and_mask(subtests: pytest.Subtests) -> None:
    with subtests.test(reason="empty_intersection"):
        support = _support()
        partial = support.apply(torch.tensor([-torch.inf, 1.0, 4.0]), torch.zeros(1))
        assert partial.selected_action == 1
        assert torch.isneginf(partial.values[0])
        values = torch.tensor([-torch.inf, -torch.inf, 4.0])
        decision = support.apply(values, torch.zeros(1))
        assert decision.reason == "empty_intersection"
        assert decision.selected_action == 2
        torch.testing.assert_close(decision.values, values)

    with subtests.test(reason="distant"):
        support = _support()
        values = torch.tensor([[2.0, 1.0, 4.0]])
        before = support.apply(values, torch.zeros(1))
        far = support.apply(values, torch.tensor([10.0]))
        after = support.apply(values, torch.zeros(1))
        assert far.reason == "distant"
        assert far.selected_action == 2
        assert before.log_record() == after.log_record()
        assert after.values.shape == (1, 3)


def test_reference_hash_identifies_the_immutable_feature_and_action_snapshot(
    subtests: pytest.Subtests,
) -> None:
    with subtests.test(case="caller mutates bank"):
        _check_reference_ownership()
    with subtests.test(case="ordered features and effective actions"):
        _check_reference_hash()


def _check_reference_ownership() -> None:
    features, actions = torch.zeros(2, 1), torch.tensor([0, 0])
    support = NearestNeighborActionFilter(
        features,
        actions,
        config=NeighborFilterConfig(action_count=2, neighbors=2, max_squared_distance=1.0),
    )
    identity = support.reference_sha256
    features.fill_(100)
    actions.fill_(1)
    assert support.apply(torch.tensor([0.0, 1.0]), torch.zeros(1)).selected_action == 0
    assert support.reference_sha256 == identity


def _check_reference_hash() -> None:
    features = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).T
    actions = torch.tensor([1, 0, 1], dtype=torch.uint8)
    config = NeighborFilterConfig(action_count=2, neighbors=3, max_squared_distance=1.0)

    def fingerprint(rows: torch.Tensor, labels: torch.Tensor) -> str:
        return NearestNeighborActionFilter(rows, labels, config=config).reference_sha256

    identity = fingerprint(features, actions)
    assert len(bytes.fromhex(identity)) == 32
    assert identity == fingerprint(features.contiguous(), actions.long())
    assert identity != fingerprint(features, 1 - actions)
    assert identity != fingerprint(features + 1, actions)
    assert identity != fingerprint(features.flip(0), actions)


def test_distance_gates_the_query_including_the_boundary_then_all_neighbors_vote() -> None:
    support = NearestNeighborActionFilter(
        torch.tensor([[1.0], [100.0], [101.0]]),
        torch.tensor([0, 1, 1]),
        config=NeighborFilterConfig(action_count=2, neighbors=3, max_squared_distance=1.0),
    )
    torch.testing.assert_close(support.votes(torch.zeros(1)), torch.tensor([1, 2]))
    assert support.votes(torch.tensor([-0.01])) is None


def test_training_mode_is_rejected_even_when_disabled() -> None:
    with pytest.raises(ValueError, match="evaluation-only"):
        _support().apply(
            torch.ones(3),
            torch.zeros(1),
            request=ActionFilterRequest(mode=PolicyMode.ONLINE, enabled=False),
        )
