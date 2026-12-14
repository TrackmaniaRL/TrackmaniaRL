from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

import pytest
import torch

from tests.unit._composite_value_fixtures import (
    _batch,
    _scalar_model,
    _sequence_batch,
    _value_model,
)
from trackmaniarl.algorithms.value_based import DiscreteValueLearner
from trackmaniarl.algorithms.value_based.diagnostics import PriorityInputs
from trackmaniarl.algorithms.value_based.targets import rescale_value
from trackmaniarl.algorithms.value_based.updater import ValueUpdater
from trackmaniarl.models.composite import CompositeModules, CompositeValueModel
from trackmaniarl.models.contracts import (
    RiskDistortion,
    RiskSpec,
    ValuePhase,
    ValueSupport,
)
from trackmaniarl.models.encoders import MlpSensorEncoder
from trackmaniarl.models.heads import (
    ImplicitQuantileHead,
    ImplicitQuantileHeadConfig,
    ScalarQHead,
)
from trackmaniarl.models.strategies import (
    LearnedFractionStrategy,
    RandomQuantileStrategy,
    ScalarValueStrategy,
)
from trackmaniarl.models.temporal import IdentityTemporalCore
from trackmaniarl.trackmania.models.graph.recovery import IncidentGatedTrackGnnSimbaEncoderV6


@dataclass(frozen=True)
class _PriorityCase:
    predictions: torch.Tensor
    current_support: ValueSupport
    targets: torch.Tensor
    target_support: ValueSupport
    valid: torch.Tensor


def _priority_case(learner: DiscreteValueLearner) -> _PriorityCase:
    features = torch.zeros(2, 3, 6, device=learner.device)
    current = learner.model.support(features, ValuePhase.TRAIN)
    target = learner.target_model.support(features, ValuePhase.TARGET)
    predictions = torch.arange(
        current.points.numel(), dtype=torch.float32, device=learner.device
    ).reshape_as(current.points)
    targets = 0.5 * torch.arange(
        target.points.numel(), dtype=torch.float32, device=learner.device
    ).reshape_as(target.points)
    valid = torch.tensor([[True, True, False], [True, False, True]], device=learner.device)
    return _PriorityCase(predictions, current, targets, target, valid)


def _expected_priorities(case: _PriorityCase) -> list[float]:
    predictions = (case.predictions * case.current_support.weights).sum(dim=-1)
    targets = (case.targets * case.target_support.weights).sum(dim=-1)
    errors = (predictions - targets).abs() * case.valid
    averages = errors.sum(dim=1) / case.valid.sum(dim=1)
    return (0.9 * errors.max(dim=1).values + 0.1 * averages).tolist()


@dataclass(frozen=True)
class _LearnerSnapshot:
    online: Mapping[str, torch.Tensor]
    target: Mapping[str, torch.Tensor]


def _learner_snapshot(learner: DiscreteValueLearner) -> _LearnerSnapshot:
    return _LearnerSnapshot(
        deepcopy(learner.model.state_dict()),
        deepcopy(learner.target_model.state_dict()),
    )


def _assert_learner_unchanged(learner: DiscreteValueLearner, snapshot: _LearnerSnapshot) -> None:
    assert learner.update_count == 0
    assert not learner.optimizer.state
    assert all(parameter.grad is None for parameter in learner.model.parameters())
    for name, value in learner.model.state_dict().items():
        torch.testing.assert_close(value, snapshot.online[name])
    for name, value in learner.target_model.state_dict().items():
        torch.testing.assert_close(value, snapshot.target[name])


def _assert_model_state_equal(model: torch.nn.Module, expected: Mapping[str, torch.Tensor]) -> None:
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, expected[name], rtol=0.0, atol=0.0)


def _assert_selected_action_priorities_use_quantile_axis(kind: str) -> None:
    learner = DiscreteValueLearner(_value_model(kind))
    learner.setup({"seed": 7})
    case = _priority_case(learner)

    priorities = learner._priorities(
        PriorityInputs(
            case.predictions,
            case.current_support,
            case.targets,
            case.target_support,
            case.valid,
        )
    )

    assert priorities == pytest.approx(_expected_priorities(case))


def _assert_mixed_bootstrap_priorities(kind: str, *, rescale: bool) -> None:
    learner = DiscreteValueLearner(
        _value_model(kind), value_rescaling=rescale, diagnostics_interval_updates=1
    )
    learner.setup({"seed": 7})
    batch = replace(
        _batch(2),
        terminated=torch.tensor([True, False]),
        truncated=torch.tensor([False, True]),
        bootstrap_discounts=torch.tensor([0.0, 0.9]),
    )
    batch.next_observations[0] = torch.nan
    invalid = replace(
        batch,
        terminated=batch.truncated,
        truncated=batch.terminated,
        bootstrap_discounts=batch.bootstrap_discounts.flip(0),
    )
    snapshot = _learner_snapshot(learner)
    with pytest.raises(ValueError, match="priorities must be finite"):
        learner.update(invalid)
    _assert_learner_unchanged(learner, snapshot)

    updater = ValueUpdater(learner)
    step = updater._forward_step(updater._batch_step(batch))
    expected = rescale_value(batch.rewards[0]) if rescale else batch.rewards[0]
    torch.testing.assert_close(step.targets[0], expected.expand_as(step.targets[0]))
    metrics, priorities = learner.update(batch)
    assert torch.isfinite(
        torch.tensor([*priorities.priorities, metrics["debug/q_target_mean"]])
    ).all()


def test_priorities_require_matching_ids_and_valid_bootstrap_values(
    subtests: pytest.Subtests,
) -> None:
    with subtests.test(case="bad priority IDs abort before backward"):
        _check_priority_id_guard()
    for kind in ("scalar", "qr", "iqn", "fqf"):
        with subtests.test(head=kind, case="quantile axis"):
            _assert_selected_action_priorities_use_quantile_axis(kind)
        for rescale in (False, True):
            with subtests.test(head=kind, case="terminal and truncated", rescale=rescale):
                _assert_mixed_bootstrap_priorities(kind, rescale=rescale)


def _check_priority_id_guard() -> None:
    learner = DiscreteValueLearner(_scalar_model())
    learner.setup({"seed": 7})
    batch = _sequence_batch()
    invalid = replace(
        batch,
        metadata={**batch.metadata, "priority_transition_ids": (batch.transition_ids[-1],)},
    )
    snapshot = _learner_snapshot(learner)

    with pytest.raises(ValueError, match="equal length"):
        learner.update(invalid)

    _assert_learner_unchanged(learner, snapshot)


def test_fqf_uses_dedicated_fraction_optimizer() -> None:
    model = CompositeValueModel(
        CompositeModules(
            MlpSensorEncoder(4, 6, 8),
            IdentityTemporalCore(6),
            ImplicitQuantileHead(ImplicitQuantileHeadConfig(6, 3, 8, True)),
            LearnedFractionStrategy(6, fraction_count=4),
        )
    )
    learner = DiscreteValueLearner(model, fraction_learning_rate=1e-4, execution={"device": "cpu"})
    learner.setup({"seed": 7})
    learner.scaler = torch.amp.GradScaler("cpu", enabled=True)
    proposal_before = model.strategy.proposal.weight.detach().clone()
    encoder_before = model.encoder.network[0].weight.detach().clone()
    learner.update(_batch())
    assert learner.fraction_optimizer is not None
    assert not torch.equal(model.strategy.proposal.weight, proposal_before)
    assert not torch.equal(model.encoder.network[0].weight, encoder_before)
    for parameter in (model.strategy.proposal.weight, model.encoder.network[0].weight):
        before = deepcopy(model.state_dict())
        with (
            parameter.register_hook(lambda grad: torch.full_like(grad, torch.inf)),
            pytest.raises(FloatingPointError, match="AMP gradient overflow"),
        ):
            learner.update(_batch())
        assert learner.update_count == 1
        torch.testing.assert_close(model.state_dict(), before, rtol=0, atol=0)
        for optimizer in (learner.optimizer, learner.fraction_optimizer):
            assert all(state["step"].item() == 1 for state in optimizer.state.values())


def test_random_quantile_upper_cvar_uses_partial_interval_mass() -> None:
    strategy = RandomQuantileStrategy(
        train_quantile_count=4,
        target_quantile_count=4,
        evaluation_quantile_count=4,
    )
    support = strategy.support(torch.zeros(1, 6), ValuePhase.EVALUATE, None)
    values = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])

    result = strategy.expectation(
        values,
        support,
        RiskSpec(RiskDistortion.UPPER_CVAR, alpha=0.1),
    )

    torch.testing.assert_close(result, torch.tensor([[4.0]]))


@dataclass(frozen=True)
class _EvaluatedCheckpointCase:
    learner: DiscreteValueLearner
    evaluated: dict[str, torch.Tensor]
    checkpoint: dict[str, Any]


def _evaluated_checkpoint_case() -> _EvaluatedCheckpointCase:
    learner = DiscreteValueLearner(_value_model("iqn"))
    learner.setup({"seed": 7})
    learner.update(_batch())
    exported = learner.policy().export_state()
    evaluated = {name: value.detach().clone() for name, value in exported.items()}
    changed_name = next(name for name, value in evaluated.items() if value.is_floating_point())
    evaluated[changed_name].add_(0.25)
    return _EvaluatedCheckpointCase(learner, evaluated, learner.state_dict_for_policy(evaluated))


def _assert_checkpoint_models(case: _EvaluatedCheckpointCase) -> None:
    for key, expected in case.evaluated.items():
        module_name, name = key.split(".", 1)
        for network in ("online", "target"):
            torch.testing.assert_close(
                case.checkpoint[network][module_name][name], expected, rtol=0.0, atol=0.0
            )


def _assert_restored_policy(
    restored: DiscreteValueLearner, expected: Mapping[str, torch.Tensor]
) -> None:
    restored_policy = restored.policy().export_state()
    assert restored_policy.keys() == expected.keys()
    for name, value in expected.items():
        torch.testing.assert_close(restored_policy[name], value, rtol=0.0, atol=0.0)
    _assert_model_state_equal(restored.target_model, expected)


def test_iqn_builds_resumable_exact_evaluated_policy_checkpoint() -> None:
    case = _evaluated_checkpoint_case()
    assert case.learner.optimizer.state
    assert case.checkpoint["optimizers"]["main"]["state"] == {}
    assert case.checkpoint["optimizers"]["strategy"] is None
    _assert_checkpoint_models(case)

    restored = DiscreteValueLearner(_value_model("iqn"))
    restored.setup({"seed": 11})
    restored.load_state_dict(case.checkpoint)

    assert not restored.optimizer.state
    _assert_restored_policy(restored, case.evaluated)


def test_tensor_only_fingerprint_allows_policy_weights_but_not_exact_resume() -> None:
    model = CompositeValueModel(
        CompositeModules(
            IncidentGatedTrackGnnSimbaEncoderV6(),
            IdentityTemporalCore(192),
            ScalarQHead(192, 3),
            ScalarValueStrategy(),
        )
    )
    # IDs from the same model before the graph encoder moved out of experiments.
    assert (model.architecture_fingerprint(), model.legacy_architecture_fingerprint()) == (
        "50b406cd2053ea7b51185eb1a8406f5b4c9827fa3900eeb495777c9d98138472",
        "790eaf07d6673a3b541ff34afcd940c58f10c4ca655c5797b73f1ab1ce7989c4",
    )
    learner = DiscreteValueLearner(model)
    learner.setup({"seed": 7})
    checkpoint = deepcopy(learner.state_dict())
    checkpoint["architecture_fingerprint"] = model.legacy_architecture_fingerprint()
    before = deepcopy(model.state_dict())
    with torch.no_grad():
        next(model.parameters()).add_(1)
    with pytest.raises(ValueError, match="architecture fingerprint"):
        learner.load_state_dict(checkpoint)
    with pytest.warns(RuntimeWarning, match="cannot verify non-tensor"):
        learner.load_policy_state_dict(checkpoint)
    _assert_model_state_equal(model, before)
