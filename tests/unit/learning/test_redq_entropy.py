"""REDQ objectives and recovery on the actual three-axis telemetry actor."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import Any

import pytest
import torch

from tests.unit.learning._algorithm_fixtures import BatchKind, _batch
from trackmaniarl.algorithms import RandomizedEnsembleSAC
from trackmaniarl.algorithms.sac.pedal_entropy import PedalEntropyREDQ
from trackmaniarl.algorithms.sac.support import continuous_batch
from trackmaniarl.core.data import TrainingBatch
from trackmaniarl.trackmania.models.actor_critic import TelemetryRedqModelFactory

_PEDALS = (0.002, 0.002, 0.2)


def _redq(alpha: Any = 0.2) -> RandomizedEnsembleSAC:
    learner = RandomizedEnsembleSAC(
        model_factory=TelemetryRedqModelFactory(input_dim=4, hidden_dim=8, critic_count=3),
        entropy_coefficient=alpha,
        execution={"device": "cpu", "torch_threads": 1},
    )
    learner.setup({"seed": 17})
    return learner


def _transitions() -> TrainingBatch:
    return replace(_batch(BatchKind.CONTINUOUS), actions=torch.rand(8, 3))


def _reference_sample(
    actor: Any, observations: Any, alpha: tuple[float, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    # Use the direct Jacobian in float64 on moderate draws as an independent oracle.
    distribution = actor._distribution(observations)
    raw = distribution.rsample()
    action = raw.tanh() * actor.action_scale + actor.action_bias
    jacobian = actor.action_scale.double() * (1 - raw.double().tanh().square())
    terms = distribution.log_prob(raw).double() - jacobian.log()
    return action, (terms * terms.new_tensor(alpha)).sum(-1)


def test_axis_weights_enter_the_critic_target_and_actor_gradient(subtests: pytest.Subtests) -> None:
    completed = set()
    for alpha in (_PEDALS, (0.01, 0.03, 0.2)):
        with subtests.test(alpha=alpha):
            learner = _redq(alpha)
            batch = continuous_batch(_transitions())
            actor = learner.model.actor
            rng = torch.get_rng_state()
            subset_rng = torch.Generator().set_state(learner._target_rng.get_state())
            subset = torch.randperm(3, generator=subset_rng)[:2].tolist()
            with torch.no_grad():
                obs = batch.next_observations
                actions, penalty = _reference_sample(actor, obs, alpha)
                qs = [learner.target_model.critics[i](obs, actions).reshape(-1) for i in subset]
                target = batch.rewards + batch.discounts * (torch.stack(qs).amin(0) - penalty)
            torch.set_rng_state(rng)
            torch.testing.assert_close(learner._critic_targets(batch), target.float())

            rng = torch.get_rng_state()
            actions, penalty = _reference_sample(actor, batch.observations, alpha)
            values = [q(batch.observations, actions).reshape(-1) for q in learner.model.critics]
            loss = (penalty - torch.stack(values).mean(0)).mean()
            expected = torch.autograd.grad(loss, tuple(actor.parameters()))
            torch.set_rng_state(rng)
            learner.update_count = learner.policy_update_interval
            actual = learner._actor_step(batch)
            assert actual is not None
            torch.testing.assert_close(actual, loss.float())
            for parameter, gradient in zip(actor.parameters(), expected, strict=True):
                torch.testing.assert_close(parameter.grad, gradient)
            with torch.no_grad():
                actor.mean.bias.copy_(torch.tensor([-40.0, 40.0, 40.0]))
                _, weighted = learner._sample(batch.observations, 8)
                assert torch.isfinite(weighted).all()
            completed.add(alpha)
    # Equal pedal temperatures alone cannot detect an axis swap.
    assert completed == {(0.002, 0.002, 0.2), (0.01, 0.03, 0.2)}


def test_default_delay_and_resume_are_exact_for_scalar_and_vector_temperatures() -> None:
    batch = _transitions()
    baseline = _redq()
    reference = [baseline.update(batch) for _ in range(20)]
    uniform = _redq([0.2, 0.2, 0.2])
    assert [uniform.update(batch) for _ in range(20)] == reference
    torch.testing.assert_close(
        uniform.model.state_dict(), baseline.model.state_dict(), rtol=0, atol=0
    )
    learner = _redq(list(_PEDALS))
    initial = deepcopy(learner.model.actor.state_dict())
    for _ in range(19):
        metrics, _ = learner.update(batch)
        assert metrics["actor_updates"] == 0
        assert metrics["critic_updates"] == 1
    torch.testing.assert_close(initial, learner.model.actor.state_dict(), rtol=0, atol=0)
    checkpoint = deepcopy(learner.state_dict())
    step = learner.update(batch)
    assert step[0]["actor_updates"] == 1
    assert step[0]["critic_updates"] == 1
    assert any(not torch.equal(initial[k], v) for k, v in learner.model.actor.state_dict().items())
    restored = _redq(_PEDALS)
    restored.load_state_dict(checkpoint)
    assert restored.update(batch) == step
    assert restored.update_count == 20
    _check_amp_retry(batch)
    for name in ("model", "target_model", "actor_optimizer", "critic_optimizer", "target_rng"):
        torch.testing.assert_close(
            restored.state_dict()[name], learner.state_dict()[name], rtol=0, atol=0
        )


def _check_amp_retry(batch: TrainingBatch) -> None:
    learner = _redq()
    learner.scaler = torch.amp.GradScaler("cpu", enabled=True)
    calls = 0

    def overflow_once(gradient: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return torch.full_like(gradient, torch.inf) if calls == 1 else gradient

    parameter = learner.critic_optimizer.param_groups[0]["params"][0]
    with parameter.register_hook(overflow_once):
        metrics, _ = learner.update(batch)
    assert calls == 2
    assert learner.scaler.get_scale() == 32768
    assert learner.update_count == metrics["critic_updates"] == 1
    assert metrics["actor_updates"] == 0
    assert learner.critic_optimizer.state[parameter]["step"].item() == 1


def test_vector_entropy_requires_a_matching_experiment(subtests: pytest.Subtests) -> None:
    for invalid in (
        [],
        [0.2],
        [0, 0.2, 0.2],
        [True, 1, 1],
        "0.2",
        float("inf"),
        float("nan"),
        1e-50,
        1e40,
    ):
        with subtests.test(invalid=invalid), pytest.raises(ValueError, match="entropy_coefficient"):
            _redq(invalid)
    _check_scalar_checkpoint_guards()
    for key in ("target_subset_size", "policy_update_interval"):
        for bad in (True, 1.1, torch.nan, torch.inf, 0):
            options: dict[str, Any] = {key: bad}
            with subtests.test(key=key, bad=bad), pytest.raises(ValueError, match=key):
                RandomizedEnsembleSAC(**options)
    scalar = _redq()
    legacy = dict(scalar.state_dict())
    del legacy["redq_entropy_v1"]
    with pytest.raises(ValueError, match="entropy_coefficient"):
        scalar.load_state_dict(legacy)
    learner = _redq(_PEDALS)
    state = learner.state_dict_for_policy(learner.policy().export_state())
    assert state["redq_entropy_v1"] == list(_PEDALS)
    variant = PedalEntropyREDQ(
        model_factory=TelemetryRedqModelFactory(input_dim=4, hidden_dim=8, critic_count=3),
        pedal_alpha=0.002,
        entropy_coefficient=0.2,
        execution={"device": "cpu"},
    )
    variant.setup({"seed": 17})
    assert variant.entropy_coefficient == learner.entropy_coefficient
    experimental = variant.state_dict()
    assert experimental["pedal_entropy_v1"] == list(_PEDALS)
    variant.load_state_dict(experimental)
    with pytest.raises(ValueError, match="entropy_coefficient"):
        learner.load_state_dict(experimental)
    with pytest.raises(ValueError, match="entropy_coefficient"):
        variant.load_state_dict(state)
    with pytest.raises(ValueError, match="entropy_coefficient"):
        scalar.load_state_dict(state)
    for wrong in (legacy, scalar.state_dict(), _redq([0.2, 0.002, 0.002]).state_dict()):
        with subtests.test(recorded=wrong.get("redq_entropy_v1")):
            before = deepcopy(learner.model.state_dict())
            changed = deepcopy(wrong)
            changed["model"]["actor.mean.bias"].fill_(88)
            with pytest.raises(ValueError, match="entropy_coefficient"):
                learner.load_state_dict(changed)
            torch.testing.assert_close(learner.model.state_dict(), before, rtol=0, atol=0)
    state["target_model"]["actor.action_scale"][0] = 1.0
    with pytest.raises(ValueError, match="action bounds"):
        learner.load_state_dict(state)


def _check_scalar_checkpoint_guards() -> None:
    scalar = _redq()
    before = deepcopy(scalar.state_dict())
    for name in ("model", "target_model"):
        for key in ("actor.action_scale", "actor.action_bias"):
            altered = deepcopy(before)
            altered["model"]["actor.mean.bias"].fill_(88)
            altered[name][key][0] += 1
            with pytest.raises(ValueError, match="action bounds"):
                scalar.load_state_dict(altered)
    for count in (-1, 2.5, True):
        altered = deepcopy(before)
        altered["model"]["actor.mean.bias"].fill_(88)
        with pytest.raises(ValueError, match="update_count"):
            scalar.load_state_dict({**altered, "update_count": count})
    for key in ("model", "target_model", "actor_optimizer", "critic_optimizer", "target_rng"):
        torch.testing.assert_close(scalar.state_dict()[key], before[key], rtol=0, atol=0)
    assert scalar.update_count == 0
