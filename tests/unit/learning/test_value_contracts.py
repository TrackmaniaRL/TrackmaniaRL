"""Cross-strategy training and inference contracts."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.unit._composite_value_fixtures import (
    _assert_nested_state_equal,
    _batch,
    _recurrent_value_model,
    _scalar_model,
    _sequence_batch,
    _value_model,
)
from tests.unit.learning._algorithm_fixtures import _assert_batch_guards
from trackmaniarl.algorithms import DiscreteValueLearner
from trackmaniarl.algorithms.value_based.targets import inverse_rescale_value, rescale_value
from trackmaniarl.algorithms.value_based.updater import ValueUpdater
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.data import TrainingBatch
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.models.composite import CompositeValueModel
from trackmaniarl.models.contracts import ValueSupport
from trackmaniarl.models.encoders import StructuredMlpSensorEncoder
from trackmaniarl.models.encoders.driving_stack import DrivingStackEncoder
from trackmaniarl.models.encoders.driving_vision import DrivingVisionEncoder
from trackmaniarl.models.factory import CompositeValueModelFactory
from trackmaniarl.models.strategies import TargetWeightedFractionStrategy
from trackmaniarl.models.temporal import GruTemporalCore, ZeroGatedResidualGruTemporalCore
from trackmaniarl.project.scaffold_run_templates import _trackmania_vision_config
from trackmaniarl.trackmania.actions import TrackmaniaActionSelector

_CPU = {"device": "cpu", "precision": "float32", "torch_threads": 1}
_HEADS = ("scalar", "qr", "iqn", "fqf")


def _configured_scalar(mode: str) -> CompositeValueModel:
    config = yaml.safe_load(
        """
        encoder:
          class_path: trackmaniarl.models.encoders:MlpSensorEncoder
          kwargs: {input_dim: 4, output_dim: 6}
        temporal:
          class_path: trackmaniarl.models.temporal:IdentityTemporalCore
          kwargs: {input_dim: 6}
        head:
          class_path: trackmaniarl.models.heads:ScalarQHead
          kwargs: {feature_dim: 6, action_count: 3, mode: dueling}
        strategy:
          class_path: trackmaniarl.models.strategies:ScalarValueStrategy
        """
    )
    config["head"]["kwargs"]["mode"] = mode
    return CompositeValueModelFactory(**config).build()


def test_architecture_fingerprint_covers_non_tensor_settings(subtests: pytest.Subtests) -> None:
    with subtests.test(component="scalar head mode"):
        _check_scalar_head_identity()
    with subtests.test(component="temporal scale and encoder shapes"):
        _check_inference_settings_identity()


def _check_scalar_head_identity() -> None:
    standard = _configured_scalar("standard")
    dueling = _configured_scalar("dueling")
    assert standard.head.value is None
    assert dueling.head.value is not None
    assert standard.architecture_fingerprint() != dueling.architecture_fingerprint()
    with pytest.raises(ValueError, match="ScalarQMode"):
        _configured_scalar("duelling")


def test_masked_double_q_selects_online_then_bootstraps_from_frozen_target() -> None:
    learner = DiscreteValueLearner(
        _configured_scalar("dueling"), execution=_CPU, policy_action_ids=(0, 1)
    )
    learner.setup({"seed": 17})
    with torch.no_grad():
        for model, bias in (
            (learner.model, [1.0, 2.0, 9.0]),
            (learner.target_model, [6.0, 4.0, 11.0]),
        ):
            model.head.advantage.weight.zero_()
            model.head.advantage.bias.copy_(torch.tensor(bias))
            model.head.value.weight.zero_()
            model.head.value.bias.fill_(sum(bias) / len(bias))
    batch = replace(
        _batch(2), actions=torch.tensor([2, 0]), bootstrap_discounts=torch.tensor([0.0, 0.9])
    )
    updater = ValueUpdater(learner)
    forward = updater._forward_step(updater._batch_step(batch))
    torch.testing.assert_close(forward.predictions.flatten(), torch.tensor([9.0, 1.0]))
    torch.testing.assert_close(forward.targets.flatten(), batch.rewards + torch.tensor([0.0, 3.6]))
    assert not forward.targets.requires_grad
    positive = torch.logspace(-8, 4, 512)
    values = torch.cat((-positive.flip(0), torch.zeros(1), positive))
    transformed = rescale_value(values)
    assert (transformed.diff() > 0).all()
    torch.testing.assert_close(transformed, -transformed.flip(0), rtol=0, atol=0)
    reference = (1 + values.double().abs()).sqrt() - 1 + 1e-3 * values.double().abs()
    torch.testing.assert_close(transformed, reference.float() * values.sign(), rtol=1e-6, atol=0)
    torch.testing.assert_close(inverse_rescale_value(transformed), values, rtol=1e-6, atol=0)


def test_invalid_replay_batches_do_not_advance_the_value_learner(subtests: pytest.Subtests) -> None:
    with subtests.test(batch="invalid action or tensor layout"):
        _check_action_guards(subtests)
    with subtests.test(batch="invalid replay metrics"):
        _check_replay_metrics(subtests)


def _check_action_guards(subtests: pytest.Subtests) -> None:
    batch = _batch(1)
    invalid = (
        (-1, ValueError, "discrete actions"),
        (3, ValueError, "discrete actions"),
        (0.1, TypeError, "integer dtype"),
        (False, TypeError, "integer dtype"),
    )
    for kind in _HEADS:
        learner = DiscreteValueLearner(_value_model(kind), execution=_CPU)
        learner.setup({"seed": 17})
        with subtests.test(guard=kind):
            _assert_batch_guards(
                DiscreteValueLearner(_value_model(kind), execution=_CPU), _batch(2)
            )
        for action, error, message in invalid:
            with subtests.test(head=kind, action=action):
                with pytest.raises(error, match=message):
                    learner.update(replace(batch, actions=torch.tensor([action])))
                assert learner.update_count == 0
                assert not learner.optimizer.state


def test_recurrent_updates_train_hidden_weights_and_sync_only_at_interval(
    subtests: pytest.Subtests,
) -> None:
    batch = _sequence_batch()
    for kind in _HEADS:
        with subtests.test(head=kind):
            _check_recurrent_update(kind, batch)
    with subtests.test(head="weighted-target-v1"):
        _check_weighted_target(batch)


def _check_weighted_target(batch: TrainingBatch) -> None:
    model = _value_model("fqf")
    strategy = TargetWeightedFractionStrategy(6, fraction_count=4)
    model.strategy = strategy
    model.temporal = GruTemporalCore(6, 6)
    learner = DiscreteValueLearner(model, execution=_CPU, burn_in=1)
    learner.setup({"seed": 17})
    assert model.execution_manifest()["regression_rule"] == "weighted-target-v1"
    original = _value_model("fqf")
    original.temporal = GruTemporalCore(6, 6)
    baseline = DiscreteValueLearner(original, execution=_CPU, burn_in=1)
    baseline.setup({"seed": 17})
    with pytest.raises(ValueError, match="fingerprint"):
        learner.load_state_dict(baseline.state_dict())
    with torch.no_grad():
        learner.target_model.strategy.proposal.bias[0] = 3.0
    updater = ValueUpdater(learner)
    forward = updater._forward_step(updater._batch_step(batch))
    actual = updater._value_loss(forward)
    expected = strategy.regression_loss(
        forward.predictions,
        forward.targets,
        forward.current_support,
        target_support=forward.target_support,
    )
    per_row = (expected * forward.batch.valid).sum(1) / forward.batch.valid.sum(1)
    torch.testing.assert_close(actual, per_row.mean())
    learner.update(batch)
    with pytest.raises(ValueError, match="fingerprint"):
        baseline.load_state_dict(learner.state_dict())

    pred = torch.zeros(1, 2, requires_grad=True)
    target = torch.tensor([[-2.0, 2.0]])
    points = torch.tensor([[0.25, 0.75]], requires_grad=True)
    support = ValueSupport(points, torch.full_like(points, 0.5))
    for masses, expected_gradient in (([0.5, 0.5], [0.125, -0.125]), ([0.9, 0.1], [0.325, 0.075])):
        weights = torch.tensor([masses], requires_grad=True)
        loss = strategy.regression_loss(
            pred, target, support, target_support=ValueSupport(points, weights)
        )
        torch.testing.assert_close(loss, torch.tensor([0.75]))
        grad, tau_grad, mass_grad = torch.autograd.grad(
            loss, (pred, points, weights), allow_unused=True
        )
        torch.testing.assert_close(grad, torch.tensor([expected_gradient]))
        assert tau_grad is None
        assert mass_grad is None
    for invalid in ([0.5], [0.1, 0.1], [1.1, -0.1], [torch.nan, 0.5], [torch.inf, 0.1]):
        with pytest.raises(ValueError, match="mass"):
            strategy.regression_loss(
                pred, target, support, target_support=ValueSupport(points, torch.tensor([invalid]))
            )


def _check_recurrent_update(kind: str, batch: TrainingBatch) -> None:
    torch.manual_seed(17)
    model = _value_model(kind)
    model.temporal = GruTemporalCore(6, 6)
    learner = DiscreteValueLearner(model, execution=_CPU, burn_in=1, target_update_interval=2)
    learner.setup({"seed": 17})
    weight = model.temporal.recurrent.weight_hh_l0
    initial = weight.detach().clone()
    learner.update(batch)
    assert weight.grad is not None
    assert weight.grad.norm() > 0
    assert not torch.equal(initial, weight)
    torch.testing.assert_close(initial, learner.target_model.temporal.recurrent.weight_hh_l0)
    learner.update(batch)
    torch.testing.assert_close(model.state_dict(), learner.target_model.state_dict())
    assert all(p.grad is None for p in learner.target_model.parameters())
    if kind == "fqf":
        assert model.execution_manifest()["regression_rule"] == "uniform-pairs-v1"


def test_single_frame_recurrent_learning_rejected_before_update(
    subtests: pytest.Subtests, tmp_path: Path
) -> None:
    config = yaml.safe_load(_trackmania_vision_config("q"))
    components = config["components"]
    components.pop("environment")
    components.pop("evaluator")
    for kind in ("gru", "mamba-torch"):
        with subtests.test(core=kind):
            model = _recurrent_value_model(kind)
            learner = DiscreteValueLearner(model, execution=_CPU)
            learner.setup({"seed": 17})
            with pytest.raises(ValueError, match="sequence_length"):
                learner.update(_batch())
            components["model_factory"]["kwargs"]["temporal"]["class_path"] = (
                f"trackmaniarl.models.temporal:{type(model.temporal).__name__}"
            )
            with pytest.raises(ValueError, match="sequence_length"):
                resolve_run(RunSpec.model_validate(config), base_dir=tmp_path)


def _check_inference_settings_identity() -> None:
    source, target = _scalar_model(), _scalar_model()
    source.temporal = ZeroGatedResidualGruTemporalCore(6, residual_scale=0.02)
    target.temporal = ZeroGatedResidualGruTemporalCore(6, residual_scale=1.0)
    first, second = (DiscreteValueLearner(m, execution=_CPU) for m in (source, target))
    first.setup({"seed": 17})
    second.setup({"seed": 17})
    with pytest.raises(ValueError, match="architecture fingerprint"):
        second.load_policy_state_dict(first.state_dict())
    target.temporal = ZeroGatedResidualGruTemporalCore(6, residual_scale=0.02)
    assert source.architecture_fingerprint() == target.architecture_fingerprint()
    source.encoder = StructuredMlpSensorEncoder({"a": (2,), "b": (2,)}, 6)
    target.encoder = StructuredMlpSensorEncoder({"a": (1,), "b": (3,)}, 6)
    assert source.architecture_fingerprint() != target.architecture_fingerprint()


def test_policy_snapshots_and_evaluation_do_not_reuse_exploration_holds() -> None:
    selector = TrackmaniaActionSelector({"action_ids": (0, 1, 2), "exploration_hold_steps": 4})
    selector.weights.copy_(torch.tensor([0.0, 1.0, 0.0]))
    learner = DiscreteValueLearner(
        _scalar_model(), execution=_CPU, action_selector=selector, exploration_epsilon=1.0
    )
    learner.setup({"seed": 17})
    with torch.no_grad():
        learner.model.head.advantage.weight.zero_()
        learner.model.head.advantage.bias.copy_(torch.tensor([5.0, 1.0, 0.0]))
    online, evaluation = learner.policy(), learner.policy()
    observation = torch.zeros(4)
    assert online.act(observation) == 1
    assert online.action_selector is not evaluation.action_selector
    assert evaluation.act(observation, PolicyMode.EVALUATION) == 0
    assert online.act(observation, PolicyMode.EVALUATION) == 0


def test_autocast_keeps_fine_grained_bootstrap_differences(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = DiscreteValueLearner(_scalar_model(), execution=_CPU)
    learner.setup({"seed": 17})
    monkeypatch.setattr(learner, "autocast", lambda: torch.autocast("cpu", dtype=torch.bfloat16))
    with torch.no_grad():
        head = learner.target_model.head
        head.value.weight.zero_()
        head.value.bias.fill_(80.012)
        head.advantage.weight.zero_()
        head.advantage.bias.zero_()
    updater = ValueUpdater(learner)
    batch = replace(_batch(2), rewards=torch.zeros(2), bootstrap_discounts=torch.ones(2))
    step = updater._forward_step(updater._batch_step(batch))
    torch.testing.assert_close(step.targets, torch.full_like(step.targets, 80.012))
    assert step.targets.dtype == torch.float32


def test_camera_encoders_accept_explicit_vehicle_feature_width() -> None:
    image = torch.zeros(1, 1, 90, 160, dtype=torch.uint8)
    for encoder in (
        DrivingStackEncoder(channels=1, frame_stack=1, vehicle_dim=2),
        DrivingVisionEncoder(vehicle_dim=2),
    ):
        output = encoder.eval()({"images": image, "vehicle": torch.ones(1, 2)})
        assert output.shape == (1, 256)


def test_value_optimizer_settings_reject_invalid_numbers(subtests: pytest.Subtests) -> None:
    for name in (
        "learning_rate",
        "fraction_learning_rate",
        "gradient_clip_norm",
        "fraction_gradient_clip_norm",
        "target_tau",
        "exploration_epsilon",
        "upper_cvar_alpha",
    ):
        for value in (True, -1, 1e-50, 1e40, torch.nan, torch.inf):
            options: dict[str, Any] = {name: value}
            message = "risk alpha" if name == "upper_cvar_alpha" else name
            with subtests.test(option=name, value=value), pytest.raises(ValueError, match=message):
                DiscreteValueLearner(**options)

    for name in ("target_update_interval", "diagnostics_interval_updates", "burn_in"):
        for value in (True, 1.1, -1, torch.inf, torch.nan):
            options = {name: value}
            with subtests.test(option=name, value=value), pytest.raises(ValueError, match=name):
                DiscreteValueLearner(**options)
    learner = DiscreteValueLearner(
        _scalar_model(), target_tau=0, target_update_interval=2, execution=_CPU
    )
    learner.setup({"seed": 17})
    for step in range(1, 5):
        old = deepcopy(learner.target_model.state_dict())
        learner.update(_batch())
        expected = learner.model.state_dict() if step % 2 == 0 else old
        _assert_nested_state_equal(learner.target_model.state_dict(), expected)
        assert any(not torch.equal(old[k], p) for k, p in learner.model.named_parameters())


def _check_replay_metrics(subtests: pytest.Subtests) -> None:
    for kind in (*_HEADS, "weighted-target"):
        model = _value_model("fqf" if kind == "weighted-target" else kind)
        if kind == "weighted-target":
            model.strategy = TargetWeightedFractionStrategy(6, fraction_count=4)
        learner = DiscreteValueLearner(model, target_update_interval=1, execution=_CPU)
        learner.setup({"seed": 17})
        batch = _batch()
        learner.update(batch)
        before = deepcopy(learner.state_dict())
        for key in (
            "replay/demo_sample_fraction",
            "replay/expert_demo_active_fraction",
            "replay/expert_demo_sample_fraction",
            "replay/expert_demo_target_fraction",
        ):
            for value in ("invalid", None, torch.nan, -0.5, 1.1):
                with subtests.test(kind=kind, key=key, value=value):
                    with pytest.raises(ValueError, match=key):
                        learner.update(replace(batch, metadata={key: value}))
                    _assert_nested_state_equal(learner.state_dict(), before)
        with subtests.test(kind=kind, case="valid replay fraction"):
            key = "replay/expert_demo_target_fraction"
            metrics, _ = learner.update(replace(batch, metadata={key: 0.125}))
            assert metrics[key] == 0.125


def _quantile_learner(*, rescale: bool, alpha: float) -> DiscreteValueLearner:
    model = _value_model("qr")
    # The means are [30, 50, -2], but the means of h(Z) prefer action 0.
    quantiles = torch.tensor([[30.0, x, -2.0] for x in (0, 0, 100, 100)])
    values = rescale_value(quantiles) if rescale else quantiles
    with torch.no_grad():
        model.head.advantage.weight.zero_()
        model.head.advantage.bias.copy_(values.flatten())
        model.head.value.weight.zero_()
        model.head.value.bias.copy_(values.mean(dim=-1))
    learner = DiscreteValueLearner(
        model,
        execution=_CPU,
        exploration_epsilon=0,
        value_rescaling=rescale,
        evaluation_quantile_distortion="upper_cvar",
        upper_cvar_alpha=alpha,
    )
    learner.setup({"seed": 17})
    return learner


def test_decoded_neutral_and_tail_quantile_action_values(subtests: pytest.Subtests) -> None:
    for rescale in (False, True):
        for alpha in (1.0, 0.75, 0.25, 1e-6, 1e-8):
            with subtests.test(scaled=rescale, alpha=alpha):
                learner = _quantile_learner(rescale=rescale, alpha=alpha)
                policy = learner.policy()
                assert policy.act(torch.zeros(4), PolicyMode.ONLINE) == 1
                assert policy.last_q_max == pytest.approx(50.0)
                assert policy.act(torch.zeros(4), PolicyMode.EVALUATION) == 1
                assert policy.last_q_max == pytest.approx(min(100.0, 50 / alpha))

                batch = replace(
                    _batch(1),
                    rewards=torch.tensor([-0.9]),
                    bootstrap_discounts=torch.tensor([0.81]),
                )
                updater = ValueUpdater(learner)
                step = updater._forward_step(updater._batch_step(batch))
                target = inverse_rescale_value(step.targets) if rescale else step.targets
                expected = torch.tensor([-0.9, -0.9, 80.1, 80.1])
                torch.testing.assert_close(target.flatten(), expected, rtol=2e-6, atol=1e-6)


def test_value_checkpoint_metadata_is_checked_before_loading_weights(
    subtests: pytest.Subtests,
) -> None:
    with subtests.test(field="value_rescaling"):
        _check_rescaled_quantile_checkpoint()
    with subtests.test(field="update_count"):
        _check_invalid_update_count()


def _check_rescaled_quantile_checkpoint() -> None:
    learner = _quantile_learner(rescale=True, alpha=1.0)
    state = deepcopy(learner.state_dict())
    assert state["runtime"]["value_rescaling"] is True
    other = _quantile_learner(rescale=False, alpha=1.0)
    before = deepcopy(other.state_dict())
    for load in (other.load_state_dict, other.load_policy_state_dict):
        with pytest.raises(ValueError, match="value_rescaling"):
            load(state)
        _assert_nested_state_equal(other.state_dict(), before)
    learner.load_state_dict(state)
    assert learner.policy().act(torch.zeros(4)) == 1
    del state["runtime"]["value_rescaling"]
    for load in (learner.load_state_dict, learner.load_policy_state_dict):
        with pytest.raises(ValueError, match="value_rescaling"):
            load(state)
    assert learner.policy().act(torch.zeros(4)) == 1


def _check_invalid_update_count() -> None:
    learner = DiscreteValueLearner(_scalar_model(), execution=_CPU)
    learner.setup({"seed": 17})
    before = deepcopy(learner.state_dict())
    invalid = deepcopy(before)
    invalid["training"]["update_count"] = -0.5
    next(iter(invalid["online"]["head"].values())).add_(1)

    with pytest.raises(ValueError, match="update_count"):
        learner.load_state_dict(invalid)
    _assert_nested_state_equal(learner.state_dict(), before)


def test_interrupted_fqf_step_requires_restore_and_fresh_scaler() -> None:
    learner = DiscreteValueLearner(_value_model("fqf"), execution=_CPU)
    learner.setup({"seed": 17})
    learner.scaler = torch.amp.GradScaler("cpu", enabled=True)
    batch = _batch()
    before = deepcopy(learner.state_dict())
    learner.update(batch)
    reference = deepcopy(learner.state_dict())
    learner.load_state_dict(before)

    def interrupt(*_args: Any) -> None:
        raise ArithmeticError("interrupted after the main optimizer")

    with (
        learner.optimizer.register_step_post_hook(interrupt),
        pytest.raises(ArithmeticError, match="main optimizer"),
    ):
        learner.update(batch)
    assert learner.optimizer.state
    assert learner.fraction_optimizer is not None
    assert not learner.fraction_optimizer.state
    for operation in (learner.state_dict, learner.policy, lambda: learner.update(batch)):
        with pytest.raises(RuntimeError, match="restore"):
            operation()

    learner.load_state_dict(before)
    learner.update(batch)
    _assert_nested_state_equal(learner.state_dict(), reference)
