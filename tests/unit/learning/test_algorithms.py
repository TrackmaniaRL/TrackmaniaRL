"""Run CPU updates for the continuous actor-critic learners."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from tests.unit._composite_value_fixtures import _assert_nested_state_equal
from tests.unit.learning._algorithm_fixtures import (
    BatchKind,
    ContinuousModel,
    ContinuousPpoModel,
    DiscreteSacModel,
    RedqModel,
    _assert_batch_guards,
    _assert_policy_batches_single_chw_image,
    _assert_update,
    _batch,
    _mapping_continuous_case,
    _with_column_log_probabilities,
    _with_column_scalar_outputs,
)
from trackmaniarl.algorithms import (
    ProximalPolicyOptimization,
    RandomizedEnsembleSAC,
    SoftActorCritic,
    StableDiscreteSoftActorCritic,
    TruncatedQuantileCritic,
)
from trackmaniarl.algorithms.sac_support import continuous_batch
from trackmaniarl.algorithms.truncated_quantile_critic import (
    _truncate_quantile_mixture,
    quantile_huber_loss,
)
from trackmaniarl.core.data import TrainingBatch
from trackmaniarl.models.actors import GaussianActorConfig, PpoGaussianActor


def _assert_dense_continuous_updates() -> None:
    batch = _batch(BatchKind.CONTINUOUS)
    model = ContinuousModel()
    critics = (model.q1, model.q2)
    before = [deepcopy(q.state_dict()) for q in critics]
    _assert_update(SoftActorCritic(model), _batch(BatchKind.CONTINUOUS))
    for critic, initial in zip(critics, before, strict=True):
        assert any(not torch.equal(p, initial[name]) for name, p in critic.named_parameters())
    _assert_update(
        RandomizedEnsembleSAC(RedqModel(), policy_update_interval=1),
        batch,
    )
    _assert_update(TruncatedQuantileCritic(ContinuousModel(quantiles=5)), batch)
    _assert_update(
        SoftActorCritic(_with_column_scalar_outputs(ContinuousModel())),
        batch,
    )
    _assert_update(
        RandomizedEnsembleSAC(_with_column_scalar_outputs(RedqModel()), policy_update_interval=1),
        batch,
    )


def _assert_structured_continuous_updates() -> None:
    _assert_update(
        TruncatedQuantileCritic(_with_column_log_probabilities(ContinuousModel(quantiles=5))),
        _batch(BatchKind.CONTINUOUS),
    )
    model, batch = _mapping_continuous_case()
    _assert_update(SoftActorCritic(model), batch)
    model, batch = _mapping_continuous_case(quantiles=5)
    _assert_update(TruncatedQuantileCritic(model), batch)


def test_continuous_learners_update_with_supported_observation_structures(
    subtests: pytest.Subtests,
) -> None:
    for learner in (
        SoftActorCritic(ContinuousModel(), execution={"device": "cpu"}),
        RandomizedEnsembleSAC(RedqModel(), execution={"device": "cpu"}),
        TruncatedQuantileCritic(ContinuousModel(quantiles=5), execution={"device": "cpu"}),
        StableDiscreteSoftActorCritic(DiscreteSacModel(), execution={"device": "cpu"}),
    ):
        with subtests.test(guard=type(learner).__name__):
            kind = (
                BatchKind.DISCRETE
                if isinstance(learner, StableDiscreteSoftActorCritic)
                else BatchKind.CONTINUOUS
            )
            _assert_batch_guards(learner, _batch(kind, 2))
    _assert_dense_continuous_updates()
    _assert_structured_continuous_updates()
    _assert_policy_batches_single_chw_image()


@dataclass(frozen=True)
class _TqcCase:
    batch_size: int
    critic_count: int
    quantile_count: int
    drop_count: int
    learn_alpha: bool


_Observations = torch.Tensor | dict[str, torch.Tensor]


@dataclass(frozen=True)
class _BehaviorSample:
    actions: torch.Tensor
    metadata: dict[str, torch.Tensor]


def _behavior_sample(
    learner: ProximalPolicyOptimization, observations: _Observations
) -> _BehaviorSample:
    with torch.no_grad():
        actions, probabilities, latent = learner.model.actor.sample_with_latent(observations)
        values = learner.model.value(observations)
    metadata = {
        "behavior_log_probabilities": probabilities,
        "behavior_values": values,
        "behavior_latent_actions": latent,
    }
    return _BehaviorSample(actions, metadata)


def _sequence_shape(observations: _Observations) -> tuple[int, int]:
    reference = (
        observations
        if isinstance(observations, torch.Tensor)
        else next(iter(observations.values()))
    )
    return int(reference.shape[0]), int(reference.shape[1])


def _ppo_batch(
    learner: ProximalPolicyOptimization,
    observations: _Observations,
    next_observations: _Observations,
) -> TrainingBatch:
    behavior = _behavior_sample(learner, observations)
    shape = _sequence_shape(observations)
    return TrainingBatch(
        data=observations,
        observations=observations,
        actions=behavior.actions,
        rewards=torch.randn(shape),
        next_observations=next_observations,
        terminated=torch.zeros(shape, dtype=torch.bool),
        truncated=torch.zeros(shape, dtype=torch.bool),
        bootstrap_discounts=torch.full(shape, 0.99),
        transition_ids=list(range(shape[0] * shape[1])),
        metadata={**behavior.metadata, "gamma": 0.99},
    )


@pytest.fixture
def ppo_sequence_case() -> tuple[ProximalPolicyOptimization, TrainingBatch]:
    learner = ProximalPolicyOptimization(
        ContinuousPpoModel(),
        update_epochs=2,
        minibatch_size=8,
        execution={"device": "cpu", "precision": "float32"},
    )
    learner.setup({"seed": 0, "total_transitions": 32})
    observations = torch.randn(4, 4, 4)
    return learner, _ppo_batch(learner, observations, torch.randn(4, 4, 4))


_TQC_CASES = (
    _TqcCase(1, 2, 3, 0, False),
    _TqcCase(3, 2, 5, 2, True),
    _TqcCase(7, 3, 7, 3, True),
    _TqcCase(11, 4, 4, 1, False),
)


def _assert_tqc_update(case: _TqcCase) -> None:
    model = ContinuousModel(quantiles=case.quantile_count, critic_count=case.critic_count)
    learner = TruncatedQuantileCritic(
        model,
        top_quantiles_to_drop_per_critic=case.drop_count,
        learn_entropy_coefficient=case.learn_alpha,
    )
    _assert_update(learner, _batch(BatchKind.CONTINUOUS, case.batch_size))
    assert (learner.alpha_optimizer is not None) is case.learn_alpha


def test_tqc_truncates_and_trains_the_target_quantiles(subtests: pytest.Subtests) -> None:
    with subtests.test(target="global mixture"):
        _check_global_quantile_drop()
    with subtests.test(target="pairwise Huber loss"):
        _check_quantile_huber_gradient()
    _check_target_settings(subtests)
    for case in _TQC_CASES:
        with subtests.test(critic_count=case.critic_count, quantiles=case.quantile_count):
            _assert_tqc_update(case)


def _check_quantile_huber_gradient() -> None:
    predictions = torch.tensor([[0.0, 2.0]], requires_grad=True)
    loss = quantile_huber_loss(predictions, torch.ones(1, 1))
    torch.testing.assert_close(loss, torch.tensor([0.125]))
    (gradient,) = torch.autograd.grad(loss, predictions)
    torch.testing.assert_close(gradient, torch.tensor([[-0.125, 0.125]]))


def _check_target_settings(subtests: pytest.Subtests) -> None:
    for invalid in (True, 1.1, torch.inf, torch.nan):
        options: dict[str, Any] = {"top_quantiles_to_drop_per_critic": invalid}
        with subtests.test(drop_count=invalid), pytest.raises(ValueError, match="integer"):
            TruncatedQuantileCritic(**options)
    for cls in (SoftActorCritic, TruncatedQuantileCritic):
        for key in ("target_entropy", "entropy_coefficient", "learning_rate", "target_tau"):
            for value in (True, torch.inf, torch.nan):
                options = {key: value}
                with pytest.raises(ValueError, match=key):
                    cls(**options)
        with pytest.raises(ValueError, match="float32"):
            cls(entropy_coefficient=1e-50)


_CPU = {"device": "cpu"}
_ACTOR_CRITIC_LEARNERS = (
    SoftActorCritic(ContinuousModel(), execution=_CPU),
    RandomizedEnsembleSAC(RedqModel(), execution=_CPU),
    TruncatedQuantileCritic(ContinuousModel(quantiles=5), execution=_CPU),
    StableDiscreteSoftActorCritic(DiscreteSacModel(), execution=_CPU),
)


def _assert_resumable_policy_state(learner: Any) -> None:
    learner.setup({"seed": 0})
    parameters = dict(learner.model.actor.named_parameters())
    policy_state = {
        name: value.detach().clone() + (1.0 if name in parameters else 0)
        for name, value in learner.policy().export_state().items()
    }
    state = learner.state_dict_for_policy(policy_state)
    for name, value in policy_state.items():
        torch.testing.assert_close(state["model"][f"actor.{name}"], value)
        torch.testing.assert_close(state["target_model"][f"actor.{name}"], value)
    assert state["actor_optimizer"]["state"] == {}


def test_actor_critic_builds_resumable_exact_evaluated_policy_state() -> None:
    for learner in _ACTOR_CRITIC_LEARNERS:
        _assert_resumable_policy_state(learner)


def _assert_quantile_drop(critic_count: int, quantile_count: int, drop_count: int) -> None:
    total = critic_count * quantile_count
    quantiles = torch.arange(2 * total, dtype=torch.float32).reshape(2, total)

    truncated = _truncate_quantile_mixture(
        quantiles,
        critic_count=critic_count,
        top_quantiles_to_drop_per_critic=drop_count,
    )

    expected_count = critic_count * (quantile_count - drop_count)
    torch.testing.assert_close(truncated, quantiles[:, :expected_count])


def _check_global_quantile_drop() -> None:
    # Both highest quantiles belong to the same critic. Per-critic sorting
    # or global descending order would retain at least one of them.
    batch = continuous_batch(_batch(BatchKind.CONTINUOUS, 1))
    critics = (
        lambda _obs, _actions: torch.tensor([[9.0, 1.0, 8.0]]),
        lambda _obs, _actions: torch.tensor([[3.0, 4.0, 2.0]]),
    )
    mixture = TruncatedQuantileCritic._sorted_target_quantiles(batch, batch.actions, critics)
    actual = _truncate_quantile_mixture(mixture, critic_count=2, top_quantiles_to_drop_per_critic=1)
    torch.testing.assert_close(actual, torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    for case in ((2, 5, 0), (2, 5, 2), (3, 7, 3)):
        _assert_quantile_drop(*case)


def test_ppo_sequence_updates_anneal_and_persist_runtime_state(
    ppo_sequence_case: tuple[ProximalPolicyOptimization, TrainingBatch],
) -> None:
    learner, batch = ppo_sequence_case
    learner.update(batch)

    annealed = learner.update(batch)

    assert annealed["state/learning_rate"] == pytest.approx(1.5e-4)
    assert learner.state_dict()["observation_normalizer"]["moments"]
    assert "scaler" in learner.state_dict()


def test_sac_temperature_adam_step_and_polyak_direction() -> None:
    torch.set_rng_state(torch.Generator().manual_seed(17).get_state())
    model = ContinuousModel()
    tau = 0.125
    learner = SoftActorCritic(model, target_tau=tau, execution=_CPU)
    learner.setup({"seed": 17})
    assert learner.log_alpha is not None
    assert learner.alpha_optimizer is not None
    with torch.no_grad():
        for parameter in learner.target_model.parameters():
            parameter.add_(0.1)
    original = deepcopy(dict(learner.target_model.named_parameters()))
    initial = learner.log_alpha.detach().clone()
    densities: list[torch.Tensor] = []

    def observe(_module: Any, _inputs: Any, outputs: Any) -> None:
        densities.append(outputs[1].detach())

    with model.actor.register_forward_hook(observe):
        learner.update(_batch(BatchKind.CONTINUOUS))

    # The last draw supplies the policy density. The target entropy is -dim(A).
    gradient = 2.0 - densities[-1].mean()
    assert gradient.abs() > 1e-4
    expected = initial - 3e-4 * gradient / (gradient.abs() + 1e-8)
    torch.testing.assert_close(learner.log_alpha.grad, gradient)
    torch.testing.assert_close(learner.log_alpha, expected, rtol=0, atol=2e-7)
    assert learner.alpha_optimizer.state[learner.log_alpha]["step"].item() == 1

    online = dict(model.named_parameters())
    for name, actual in learner.target_model.named_parameters():
        expected = (1 - tau) * original[name] + tau * online[name].detach()
        torch.testing.assert_close(actual, expected, rtol=0, atol=2e-7)


def test_gaussian_actor_load_rejects_foreign_action_bounds(subtests: pytest.Subtests) -> None:
    ppo = ContinuousPpoModel()
    ppo.actor = PpoGaussianActor(ppo.actor.encoder, GaussianActorConfig(16, 2))
    for learner in (
        SoftActorCritic(ContinuousModel(), execution=_CPU),
        TruncatedQuantileCritic(ContinuousModel(quantiles=5), execution=_CPU),
        RandomizedEnsembleSAC(RedqModel(), execution=_CPU),
        ProximalPolicyOptimization(ppo, execution=_CPU),
    ):
        with subtests.test(learner=type(learner).__name__):
            _assert_action_bounds_preserved(learner)


def _assert_action_bounds_preserved(learner: Any) -> None:
    learner.setup({"seed": 17})
    before = deepcopy(learner.state_dict())
    policy = learner.policy()
    exported = deepcopy(policy.export_state())
    for name in ("action_scale", "action_bias"):
        for key in ("model", "target_model"):
            if key not in before:
                continue
            altered = deepcopy(before)
            altered["model"]["actor.mean.bias"].fill_(5.0)
            altered[key][f"actor.{name}"].add_(1.0)
            with pytest.raises(ValueError, match="action bounds"):
                learner.load_state_dict(altered)
            _assert_nested_state_equal(learner.state_dict(), before)

        invalid = deepcopy(exported)
        field = f"actor.{name}" if f"actor.{name}" in invalid else name
        invalid[field].add_(1.0)
        with pytest.raises(ValueError, match="action bounds"):
            policy.load_state(invalid)
        _assert_nested_state_equal(policy.export_state(), exported)
        if hasattr(learner, "state_dict_for_policy"):
            with pytest.raises(ValueError, match="action bounds"):
                learner.state_dict_for_policy(invalid)

    learner.load_state_dict(before)
    _assert_nested_state_equal(learner.state_dict(), before)
