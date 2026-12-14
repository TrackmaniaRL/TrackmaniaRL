from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from trackmaniarl.algorithms.value_based import DiscreteValueLearner
from trackmaniarl.core.data import TrainingBatch
from trackmaniarl.models.composite import CompositeModules, CompositeValueModel
from trackmaniarl.models.strategies import RandomQuantileStrategy
from trackmaniarl.models.temporal import IdentityTemporalCore
from trackmaniarl.trackmania.models.graph.encoders import (
    DuelingImplicitQuantileHead,
    TrackArcLengthGnnSimbaEncoder,
    TrackDirectionalGnnSimbaEncoder,
)


def _graph_value_model(encoder: torch.nn.Module) -> CompositeValueModel:
    return CompositeValueModel(
        CompositeModules(
            encoder,
            IdentityTemporalCore(192),
            DuelingImplicitQuantileHead(),
            RandomQuantileStrategy(64, 64, 32),
        )
    )


def _graph_observations(generator: torch.Generator) -> dict[str, torch.Tensor]:
    return {
        "track": torch.randn(2, 3, 88, generator=generator),
        "physics": torch.randn(2, 60, generator=generator),
    }


def _graph_batch() -> TrainingBatch:
    generator = torch.Generator().manual_seed(31)
    return TrainingBatch(
        data={},
        observations=_graph_observations(generator),
        actions=torch.tensor([7, 70]),
        rewards=torch.tensor([0.5, -0.25]),
        next_observations=_graph_observations(generator),
        terminated=torch.tensor([False, True]),
        truncated=torch.zeros(2, dtype=torch.bool),
        bootstrap_discounts=torch.tensor([0.99, 0.0]),
        transition_ids=[0, 1],
    )


def _cpu_graph_learner(seed: int, encoder_type: type[torch.nn.Module]) -> DiscreteValueLearner:
    learner = DiscreteValueLearner(_graph_value_model(encoder_type()), execution={"device": "cpu"})
    learner.setup({"seed": seed})
    return learner


def test_order_aware_model_cpu_update_resumes_exactly(subtests: pytest.Subtests) -> None:
    for encoder in (TrackArcLengthGnnSimbaEncoder, TrackDirectionalGnnSimbaEncoder):
        with subtests.test(encoder=encoder.__name__):
            _check_cpu_resume(encoder)


def _check_cpu_resume(encoder_type: type[torch.nn.Module]) -> None:
    batch = _graph_batch()
    learner = _cpu_graph_learner(17, encoder_type)
    metrics, priorities = learner.update(batch)
    checkpoint = deepcopy(learner.state_dict())
    learner.update(batch)
    expected = deepcopy(learner.model.state_dict())
    restored = _cpu_graph_learner(23, encoder_type)
    restored.load_state_dict(checkpoint)
    restored.update(batch)
    assert metrics["loss/total"] > 0.0
    assert all(torch.isfinite(torch.tensor(priorities.priorities)))
    assert restored.update_count == learner.update_count == 2
    for name, value in restored.model.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0.0, atol=0.0)
