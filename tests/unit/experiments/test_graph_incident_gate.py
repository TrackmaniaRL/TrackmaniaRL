from __future__ import annotations

import torch

from trackmaniarl.experiments.graph_iqn import IncidentRecoveryOnlyDiscreteValueLearner
from trackmaniarl.models.composite import CompositeValueModel
from trackmaniarl.models.factory import CompositeValueModelFactory
from trackmaniarl.trackmania.features.graph.context import CONTEXT_V3_DIM
from trackmaniarl.trackmania.features.graph.recovery import RECOVERY_V5_DIM


def _observation(batch_size: int = 3) -> dict[str, torch.Tensor]:
    return {
        "physics": torch.randn(batch_size, 60),
        "track": torch.randn(batch_size, 3, 88),
        "context": torch.randn(batch_size, CONTEXT_V3_DIM),
        "recovery": torch.zeros(batch_size, RECOVERY_V5_DIM),
    }


def _model() -> CompositeValueModel:
    return CompositeValueModelFactory(
        encoder={"class_path": ("trackmaniarl.recipes.graph:IncidentGatedTrackGnnSimbaEncoderV6")},
        temporal={
            "class_path": "trackmaniarl.models.temporal:IdentityTemporalCore",
            "kwargs": {"input_dim": 192},
        },
        head={
            "class_path": (
                "trackmaniarl.trackmania.models.graph.encoders:DuelingImplicitQuantileHead"
            )
        },
        strategy={
            "class_path": "trackmaniarl.models.strategies:RandomQuantileStrategy",
            "kwargs": {"train_quantile_count": 8, "target_quantile_count": 8},
        },
    ).build()


def _recovery_learner(model: CompositeValueModel) -> IncidentRecoveryOnlyDiscreteValueLearner:
    learner = IncidentRecoveryOnlyDiscreteValueLearner(model=model, burn_in=0)
    learner.setup({"seed": 0, "run_dir": None, "model_factory": None})
    return learner


def _incident_observation(batch_size: int = 3) -> dict[str, torch.Tensor]:
    observation = _observation(batch_size)
    observation["recovery"][:, 6] = 0.50
    observation["recovery"][:, 7] = 0.30
    return observation


def _changed_parameters(model: CompositeValueModel, before: dict[str, torch.Tensor]) -> set[str]:
    return {
        name for name, value in model.state_dict().items() if not torch.equal(value, before[name])
    }


def test_supervised_recovery_update_changes_only_recovery_adapter() -> None:
    torch.manual_seed(4)
    model = _model()
    learner = _recovery_learner(model)
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    metrics = learner.supervised_recovery_update(
        _incident_observation(batch_size=8),
        torch.full((8,), 39, dtype=torch.int64),
    )
    changed = _changed_parameters(model, before)
    assert changed
    assert all(name.startswith("encoder.recovery_adapter.") for name in changed)
    assert metrics["recovery/loss"] > 0.0
    assert 0.0 <= metrics["recovery/action_accuracy"] <= 1.0
