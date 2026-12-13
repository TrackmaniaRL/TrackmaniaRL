from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
import torch

from trackmaniarl.algorithms.ppo_support import NormalizerConfig, _ObservationNormalizer
from trackmaniarl.algorithms.proximal_policy_optimization import ProximalPolicyOptimization
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.distributed.codec import WireCodec
from trackmaniarl.trackmania.baseline import TelemetryPpoModel


def _learner() -> ProximalPolicyOptimization:
    learner = ProximalPolicyOptimization(
        TelemetryPpoModel(hidden_dim=8),
        execution={"device": "cpu", "precision": "float32"},
        normalize_observations=True,
    )
    learner.setup({"seed": 17})
    return learner


def test_ppo_policy_round_trip_transfers_observation_statistics() -> None:
    source = _learner()
    target = _learner()
    source.observation_normalizer.update(
        torch.stack((torch.full((33,), 4.0), torch.full((33,), 8.0))), 1
    )
    original = source.policy()
    replica = target.policy()
    observation = torch.linspace(-2.0, 2.0, 33)
    expected, expected_info = original.act_with_info(observation, PolicyMode.EVALUATION)
    before = replica.act(observation, PolicyMode.EVALUATION)
    assert not np.allclose(before, expected)

    codec = WireCodec(max_message_bytes=1_000_000)
    replica.load_state(codec.decode(codec.encode(original.export_state())))
    actual, info = replica.act_with_info(observation, PolicyMode.EVALUATION)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    assert info["_trackmaniarl_behavior_value"] == pytest.approx(
        expected_info["_trackmaniarl_behavior_value"]
    )


def _normalizer() -> _ObservationNormalizer:
    return _ObservationNormalizer(NormalizerConfig(enabled=True, clip=100.0))


def test_distinct_mapping_and_tuple_paths_have_independent_statistics() -> None:
    normalizer = _normalizer()
    tree = {
        "a.b": torch.tensor([[10.0], [10.0]]),
        "a": {"b": torch.tensor([[-10.0], [-10.0]])},
        "items.0": torch.tensor([[20.0], [20.0]]),
        "items": (torch.tensor([[-20.0], [-20.0]]),),
    }
    normalizer.update(tree, 1)
    result = normalizer.normalize(tree, 1)
    assert len(normalizer.state_dict()["moments"]) == 4
    assert all(
        torch.allclose(value, torch.zeros_like(value), atol=0.05)
        for value in (result["a.b"], result["a"]["b"], result["items.0"], result["items"][0])
    )

    codec = WireCodec(1_000_000)
    restored = _normalizer()
    restored.load_state_dict(codec.decode(codec.encode(normalizer.state_dict())))
    assert torch.equal(restored.normalize(tree, 1)["a.b"], result["a.b"])


def test_rejected_normalizer_leaves_ppo_weights_and_optimizer_untouched() -> None:
    learner = _learner()
    original = deepcopy(learner.state_dict())
    invalid = deepcopy(original)
    normalizer = _normalizer()
    normalizer.update({"speed": torch.ones(2, 1)}, 1)
    state = dict(normalizer.state_dict())
    state["moments"] = {"root.speed": next(iter(state["moments"].values()))}
    with pytest.raises(ValueError, match="path"):
        normalizer.load_state_dict(state)
    invalid["observation_normalizer"]["path_format"] = 1
    invalid["optimizer"]["param_groups"][0]["lr"] = 22.0
    next(iter(invalid["model"].values())).add_(1)

    with pytest.raises(ValueError, match="path format"):
        learner.load_state_dict(invalid)

    torch.testing.assert_close(learner.model.state_dict(), original["model"])
    assert learner.optimizer.state_dict() == original["optimizer"]
