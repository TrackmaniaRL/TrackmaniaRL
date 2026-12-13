"""Neighbor support must distinguish state, not just track progress."""

from types import SimpleNamespace

import torch

from benchmarks.tmrl_test_track.neighbors import (
    NeighborPolicy,
    neighbor_config,
    neighbor_votes,
)
from benchmarks.tmrl_test_track.policy import EXPERIMENTS
from trackmaniarl.policies import NearestNeighborActionFilter


def test_historical_neighbor_votes_match_the_original_tensor_calculation() -> None:
    generator = torch.Generator().manual_seed(17)
    features = torch.randn(37, 10, generator=generator)
    actions = torch.randint(78, (37,), generator=generator)
    for query in features[::4]:
        distances = (features - query).square().sum(dim=-1)
        selected = distances.topk(15, largest=False).indices
        expected = torch.bincount(actions[selected], minlength=78)
        torch.testing.assert_close(neighbor_votes((features, actions), query), expected)


def _neighbor_policy(name: str = "neighbors") -> NeighborPolicy:
    values = torch.zeros(1, 78)
    values[0, 59], values[0, 69], values[0, 75] = 10, 8, 7
    base = SimpleNamespace(
        model=SimpleNamespace(action_count=78),
        device=torch.device("cpu"),
        action_selector=None,
        _q_values=lambda features, mode: values,
    )
    policy = NeighborPolicy(base, EXPERIMENTS[name], torch.ones(200, 78, dtype=torch.bool))
    policy.current = {"changed": 0, "envelope_changes": 0}
    policy.action_filter = NearestNeighborActionFilter(
        torch.zeros(15, 10),
        torch.tensor([69] * 5 + [75] * 10),
        config=neighbor_config(majority_only=policy.experiment.neighbor_vote),
    )
    policy.query = torch.zeros(10)
    policy.speed = 0.6
    return policy


def test_global_action_mask_is_not_overridden_by_neighbors() -> None:
    policy = _neighbor_policy()
    values = policy.base._q_values(None, None)
    values[0, [69, 75]] = -torch.inf
    assert policy._values(torch.zeros(1, 4), 0.6).argmax().item() == 59
