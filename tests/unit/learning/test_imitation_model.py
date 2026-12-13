"""Check lap splits and behavior cloning checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
import torch

from tests.unit.learning._imitation_fixtures import (
    _CheckpointScaler,
    _lap,
    _observation,
)
from trackmaniarl.trackmania.imitation_learning import (
    BehaviorCloningLap,
    BehaviorCloningLearner,
    LidarBehaviorCloningModel,
    split_behavior_cloning_laps,
)


class _SeededModelFactory:
    def build(self) -> LidarBehaviorCloningModel:
        return LidarBehaviorCloningModel(action_ids=(0, 1), spatial_bins=4)


def _initialized_state() -> Mapping[str, torch.Tensor]:
    learner = BehaviorCloningLearner(
        model_factory=_SeededModelFactory(), execution={"device": "cpu"}
    )
    learner.setup({"seed": 31})
    assert learner.model is not None
    return {key: value.clone() for key, value in learner.model.state_dict().items()}


def _checkpoint_case() -> tuple[BehaviorCloningLearner, Mapping[str, Any]]:
    learner = BehaviorCloningLearner(
        LidarBehaviorCloningModel(action_ids=(0, 1), spatial_bins=4),
        execution={"device": "cpu"},
    )
    learner.setup({"seed": 11})
    learner.bind_dataset("dataset-a")
    learner.scaler = _CheckpointScaler(17.0)
    return learner, learner.state_dict()


def _assert_split_keeps_the_elite_lap_in_training() -> None:
    laps = [
        BehaviorCloningLap(
            (_observation(float(index)),),
            torch.tensor([index]),
            quality_weight=1.0 if index == 0 else 0.2,
        )
        for index in range(13)
    ]

    training, validation = split_behavior_cloning_laps(laps, seed=17)

    assert any(lap is laps[0] for lap in training)
    assert not any(lap is laps[0] for lap in validation)


def _assert_split_is_disjoint_and_deterministic(lap_count: int) -> None:
    laps = [_lap(index) for index in range(lap_count)]

    first_training, first_validation = split_behavior_cloning_laps(laps, seed=19)
    second_training, second_validation = split_behavior_cloning_laps(laps, seed=19)

    assert first_training == second_training
    assert first_validation == second_validation
    assert first_training
    assert first_validation
    assert not {id(lap) for lap in first_training} & {id(lap) for lap in first_validation}
    assert len(first_training) + len(first_validation) == lap_count


def test_behavior_cloning_split_contracts() -> None:
    _assert_split_keeps_the_elite_lap_in_training()
    for lap_count in (3, 4, 11):
        _assert_split_is_disjoint_and_deterministic(lap_count)


def _assert_setup_seeds_model_initialization() -> None:
    first = _initialized_state()
    torch.manual_seed(999)
    second = _initialized_state()

    assert first.keys() == second.keys()
    assert all(torch.equal(first[key], second[key]) for key in first)


def _assert_checkpoint_restores_rng_and_scaler() -> None:
    learner, state = _checkpoint_case()
    assert "scaler" in state
    expected = torch.rand(4)
    torch.manual_seed(999)
    learner.scaler = _CheckpointScaler(99.0)

    learner.load_state_dict(state)

    assert learner.scaler.current_scale == 17.0
    assert torch.equal(torch.rand(4), expected)


def test_behavior_cloning_deterministic_setup_and_checkpoint_restore() -> None:
    _assert_setup_seeds_model_initialization()
    _assert_checkpoint_restores_rng_and_scaler()


def _assert_checkpoint_rejects_other_dataset() -> None:
    learner, state = _checkpoint_case()

    learner.bind_dataset("dataset-b")

    with pytest.raises(ValueError, match="dataset fingerprint"):
        learner.load_state_dict(state)


def _assert_checkpoint_rejects_other_schema() -> None:
    learner, state = _checkpoint_case()
    incompatible = {**state, "schema_version": "unsupported"}

    with pytest.raises(ValueError, match="unsupported behavior-cloning checkpoint schema"):
        learner.load_state_dict(incompatible)


def test_behavior_cloning_checkpoint_rejects_incompatible_identity() -> None:
    _assert_checkpoint_rejects_other_dataset()
    _assert_checkpoint_rejects_other_schema()
