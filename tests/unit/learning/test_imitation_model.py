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
from trackmaniarl.trackmania.imitation_learning._learner_metrics import (
    ClassificationBatch,
    LossConfiguration,
    classification_loss_terms,
    steering_classes,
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
    relabelled = BehaviorCloningLap(
        ({**_observation(0.0), "previous_action": torch.tensor(1)},),
        torch.tensor([1]),
        quality_weight=0.25,
        source_id="renamed.npz",
    )
    with pytest.raises(ValueError, match="duplicate effective episode"):
        split_behavior_cloning_laps([_lap(0), relabelled], seed=19)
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


def _assert_focal_gradients(gamma: float) -> None:
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [80.0, 0.0]], requires_grad=True)
    target = torch.zeros(3, dtype=torch.long)
    batch = ClassificationBatch(logits, target, torch.ones(2), {})
    loss, weight = classification_loss_terms(
        batch, LossConfiguration(0.0, 0.0, 1.0, gamma), torch.zeros(2)
    )
    probability = logits.detach().softmax(-1)[:, 0]
    reference = -(probability.log() * (1 - probability).pow(gamma)).sum()
    torch.testing.assert_close(loss, reference)
    assert weight.item() == 3.0
    assert not weight.requires_grad
    (gradient,) = torch.autograd.grad(loss / weight, logits)
    assert torch.isfinite(gradient).all()
    assert (gradient[:2, 0] < 0).all()
    assert torch.count_nonzero(gradient[2]) == 0


def test_behavior_cloning_deterministic_setup_and_checkpoint_restore() -> None:
    for gamma in (0.5, 2.0):
        _assert_focal_gradients(gamma)
    for invalid in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError, match="optimizer parameters"):
            BehaviorCloningLearner(focal_gamma=invalid, execution={"device": "cpu"})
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


def test_steering_accuracy_uses_all_selected_steering_bins() -> None:
    device = torch.device("cpu")
    full = steering_classes(tuple(range(78)), device)
    torch.testing.assert_close(full, torch.arange(13).repeat_interleave(6))
    compact = steering_classes((0, 3, 39, 72, 75), device)
    assert compact.tolist() == [0, 0, 6, 12, 12]
