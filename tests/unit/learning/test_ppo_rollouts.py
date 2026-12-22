"""Numerical, checkpoint and live-clock contracts for synchronous PPO."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from torch import nn

from tests.integration.runtime.core_runtime_support import ppo_spec
from tests.unit.learning._algorithm_fixtures import ContinuousPpoModel
from trackmaniarl.algorithms import ProximalPolicyOptimization
from trackmaniarl.algorithms.ppo.support import (
    AdvantageInputs,
    NormalizerConfig,
    _RewardNormalizer,
    generalized_advantage_estimate,
)
from trackmaniarl.algorithms.ppo.update import PPOUpdater, _FlatBatch, _normalized_rewards
from trackmaniarl.core.collection.collector import (
    FixedStepRolloutCollector,
    RolloutCollectionConfig,
)
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.data import BatchRequest, TrainingBatch, Transition
from trackmaniarl.core.replay import InMemoryReplayStore, OnPolicySequenceSampler
from trackmaniarl.core.runtime.components import TensorFeaturePipeline
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.models.encoders import ConvolutionalSensorEncoder, MlpSensorEncoder
from trackmaniarl.project.scaffold_run_templates import (
    _trackmania_ppo_config,
    _trackmania_sensor_config,
)


def _learner(**kwargs: Any) -> ProximalPolicyOptimization:
    torch.manual_seed(17)
    learner = ProximalPolicyOptimization(
        ContinuousPpoModel(),
        update_epochs=1,
        minibatch_size=4,
        execution={"device": "cpu", "precision": "float32", "torch_threads": 1},
        **kwargs,
    )
    learner.setup({"seed": 17})
    return learner


def _rollout(
    learner: ProximalPolicyOptimization, rewards: list[float], shape: tuple[int, ...] = (4,)
) -> TrainingBatch:
    policy = learner.policy()
    store = InMemoryReplayStore(len(rewards))
    for step, reward in enumerate(rewards):
        observation = torch.full(shape, float(step))
        action, info = policy.act_with_info(observation)
        store.append(
            Transition(
                observation,
                action,
                reward,
                observation + 1,
                step == len(rewards) - 1,
                False,
                info,
                "episode",
                step,
            )
        )
    sampler = OnPolicySequenceSampler(TensorFeaturePipeline())
    return sampler.sample(store, BatchRequest(1, sequence_length=len(rewards), gamma=0.9))


def test_ppo_normalized_returns_are_independent_of_rollout_partition() -> None:
    learner = _learner()
    batch = _rollout(learner, [1.0, 2.0])
    assert batch.metadata["gamma"] == 0.9
    assert batch.bootstrap_discounts[0, 1] == 0.0
    ends = batch.terminated | batch.truncated
    whole = _normalized_rewards(batch, ends, learner.reward_normalizer)
    split = _learner().reward_normalizer

    def part(i: int) -> torch.Tensor:
        one = replace(batch, rewards=batch.rewards[:, i : i + 1])
        return _normalized_rewards(one, ends[:, i : i + 1], split)

    torch.testing.assert_close(torch.cat([part(0), part(1)], dim=1), whole)
    assert whole[0, 1].item() == pytest.approx(2 / 0.95, rel=0.001)


def test_ppo_update_recovery_depends_on_whether_weights_changed(subtests: pytest.Subtests) -> None:
    with subtests.test(failure="invalid rollout before optimization"):
        _assert_invalid_rollouts_leave_state_unchanged()
    with subtests.test(failure="gradient clipping before first step"):
        _assert_amp_retry_before_first_step()
    with subtests.test(failure="second minibatch after first step"):
        _assert_partial_update_requires_checkpoint()


def _assert_invalid_rollouts_leave_state_unchanged() -> None:
    learner = _learner()
    batch = _rollout(learner, [0.0, 1.0] * 4)
    state = deepcopy(learner.state_dict())
    meta = batch.metadata
    bad = (
        replace(batch, masks=torch.zeros_like(batch.rewards, dtype=torch.bool)),
        replace(batch, rewards=batch.rewards * torch.nan),
        replace(batch, next_observations=batch.next_observations * torch.inf),
        replace(batch, actions=batch.actions[..., :1]),
        replace(
            batch,
            metadata={**meta, "behavior_latent_actions": meta["behavior_latent_actions"][..., :1]},
        ),
        replace(batch, metadata={**meta, "behavior_values": batch.rewards * torch.nan}),
        replace(
            batch,
            metadata={**meta, "behavior_log_probabilities": torch.full_like(batch.rewards, -110)},
        ),
    )
    for sample in bad:
        with pytest.raises((ValueError, FloatingPointError)):
            learner.update(sample)
        for key in (
            "optimizer",
            "model",
            "reward_normalizer",
            "observation_normalizer",
            "processed_transitions",
        ):
            torch.testing.assert_close(learner.state_dict()[key], state[key], rtol=0, atol=0)


def _assert_amp_retry_before_first_step() -> None:
    learner = _learner()
    learner.scaler = torch.amp.GradScaler("cpu", enabled=True)
    batch = _rollout(learner, [1.0, 2.0])
    # Each gradient stays finite after unscaling, but its squared L2 norm overflows.
    with (
        learner.model.actor.mean.bias.register_hook(lambda grad: torch.full_like(grad, 1e30)),
        pytest.raises(RuntimeError, match="non-finite"),
    ):
        learner.update(batch)

    learner.update(batch)
    assert learner.processed_transitions == 2


def _assert_partial_update_requires_checkpoint() -> None:
    learner = _learner()
    batch = _rollout(learner, [0.0, 1.0] * 4)
    state = deepcopy(learner.state_dict())
    count = 0

    def overflow_second(grad: torch.Tensor) -> torch.Tensor:
        nonlocal count
        count += 1
        return grad if count == 1 else grad * torch.nan

    with (
        learner.model.actor.mean.bias.register_hook(overflow_second),
        pytest.raises(RuntimeError, match="non-finite"),
    ):
        learner.update(batch)
    with pytest.raises(RuntimeError, match="restore"):
        learner.state_dict()
    learner.load_state_dict(state)
    learner.update(batch)
    assert learner.processed_transitions == 8


def test_restored_reward_carry_is_owned_and_finite() -> None:
    initial = _RewardNormalizer(NormalizerConfig(enabled=True, clip=10.0))
    initial.normalize(torch.tensor([[1.0]]), torch.tensor([[False]]), 0.9)
    state = initial.state_dict()
    copies = [_RewardNormalizer(NormalizerConfig(enabled=True, clip=10.0)) for _ in range(2)]
    for restored in copies:
        restored.load_state_dict(state)
    copies[0].normalize(torch.tensor([[3.0]]), torch.tensor([[False]]), 0.9)
    assert copies[1].discounted_returns is not None
    assert state["discounted_returns"].item() == copies[1].discounted_returns.item() == 1
    with pytest.raises(ValueError, match="discounted returns"):
        initial.load_state_dict({**state, "discounted_returns": torch.tensor([torch.nan])})


def test_ppo_restore_blocks_training_and_export_only_after_live_state_may_change(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for count in (-1, -0.5, 0.5, False, "0"):
        with subtests.test(processed_transitions=count):
            learner = _learner()
            with pytest.raises(ValueError, match="processed_transitions"):
                learner.load_state_dict({**learner.state_dict(), "processed_transitions": count})
            assert learner.state_dict()["processed_transitions"] == 0
    with subtests.test(statistics="pipeline shape"):
        _assert_statistics_match_pipeline(tmp_path)
    _check_trained_statistics(subtests)
    _check_failed_restore(subtests)


def _check_failed_restore(subtests: pytest.Subtests) -> None:
    source = _learner()
    source.update(_rollout(source, [1.0, 2.0]))
    checkpoint = deepcopy(source.state_dict())
    incomplete_model = dict(checkpoint["model"])
    incomplete_model.popitem()
    for field, invalid, error, message in (
        ("model", incomplete_model, RuntimeError, "Missing key"),
        (
            "optimizer",
            {**checkpoint["optimizer"], "param_groups": []},
            ValueError,
            "parameter groups",
        ),
        ("scaler", None, ValueError, "gradient scaler state"),
        ("rng", {}, ValueError, "RNG state"),
    ):
        with subtests.test(failed_restore=field):
            target = _learner()
            batch = _rollout(target, [1.0, 2.0])
            with pytest.raises(error, match=message):
                target.load_state_dict({**checkpoint, field: invalid})
            with pytest.raises(RuntimeError, match="restore"):
                target.update(batch)
            with pytest.raises(RuntimeError, match="restore"):
                target.policy()
            with pytest.raises(RuntimeError, match="restore"):
                target.state_dict()

            target.load_state_dict(checkpoint)
            torch.testing.assert_close(target.state_dict()["model"], checkpoint["model"])
            target.update(_rollout(target, [1.0, 2.0]))
            assert target.processed_transitions == 4


def _check_trained_statistics(subtests: pytest.Subtests) -> None:
    learner = _learner()
    learner.load_state_dict(learner.state_dict())
    learner.update(_rollout(learner, [1.0, 2.0]))
    original = deepcopy(learner.state_dict())
    for problem in (
        "empty",
        "missing shapes",
        "wrong key",
        "extra",
        "broadcast",
        "variance",
        "count",
        "mean",
    ):
        with subtests.test(invalid_statistic=problem):
            target = _learner()
            state = deepcopy(original)
            moments = state["observation_normalizer"]["moments"]
            key = next(iter(moments))
            item = moments[key]
            if problem == "empty":
                moments.clear()
            elif problem == "missing shapes":
                state["observation_normalizer"].pop("shapes")
            elif problem == "wrong key":
                moments['[["mapping",["str","x"]]]'] = moments.pop(key)
            elif problem == "extra":
                moments['[["tuple",0]]'] = item
            elif problem == "broadcast":
                item.update(mean=torch.zeros(1), variance=torch.ones(1))
            elif problem == "count":
                item["count"] = float("nan")
            elif problem == "variance":
                item["variance"].fill_(-1)
            elif problem == "mean":
                item["mean"].fill_(torch.inf)
            before = deepcopy(target.model.state_dict())
            next(iter(state["model"].values())).add_(1)
            with pytest.raises(ValueError, match="statistics"):
                target.load_state_dict(state)
            torch.testing.assert_close(target.model.state_dict(), before)
            assert not target.optimizer.state


def _assert_statistics_match_pipeline(tmp_path: Path) -> None:
    run = resolve_run(ppo_spec(tmp_path))
    try:
        run.learner.setup(run.learner_context())
        state = deepcopy(dict(run.learner.state_dict()))
        state["processed_transitions"] = 1
        normalizer = state["observation_normalizer"]
        normalizer["shapes"] = {"[]": (1,)}
        normalizer["moments"]["[]"] = {
            "mean": torch.zeros(1),
            "variance": torch.ones(1),
            "count": 1.0,
        }
        with pytest.raises(ValueError, match="statistics mismatch"):
            run.learner.load_state_dict(state)
    finally:
        run.logger.close()


class _ColumnValue(nn.Module):
    def __init__(self, value: nn.Module) -> None:
        super().__init__()
        self.value = value

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        values: torch.Tensor = self.value(observations)
        return values.unsqueeze(-1)


def test_single_column_values_do_not_broadcast_across_actions_or_time() -> None:
    learner = _learner()
    flat = learner.update(_rollout(learner, [1.0, 2.0, 3.0, 2.0, 0.0, -1.0]))
    learner = _learner()
    learner.model.value = _ColumnValue(learner.model.value)
    columns = learner.update(_rollout(learner, [1.0, 2.0, 3.0, 2.0, 0.0, -1.0]))
    assert columns == pytest.approx(flat)
    for shape in ((4,), (3, 16, 16)):

        def encoder(dimensions: tuple[int, ...]) -> nn.Module:
            if len(dimensions) == 1:
                return MlpSensorEncoder(4, 16, 8)
            return ConvolutionalSensorEncoder(3, 16, 8)

        model = ContinuousPpoModel()
        model.actor.encoder = encoder(shape)
        model.value.encoder = encoder(shape)
        learner = ProximalPolicyOptimization(
            model, update_epochs=1, minibatch_size=2, execution={"device": "cpu"}
        )
        learner.setup({"seed": 17})
        learner.update(_rollout(learner, [1.0, 0.0, -1.0], shape))
        assert learner.processed_transitions == 3


def test_single_step_actor_gradient_tracks_reward_sign() -> None:
    changes = []
    for reward in (-5.0, 5.0):
        learner = _learner(normalize_rewards=False, entropy_coefficient=0.0, value_coefficient=0.0)
        bias = learner.model.actor.mean.bias
        initial = bias.detach().clone()
        learner.update(_rollout(learner, [reward]))
        changes.append(bias.detach() - initial)
    assert torch.all(changes[0] * changes[1] < 0)


def _check_single_step_returns() -> None:
    learner = _learner(normalize_rewards=False)
    updater = PPOUpdater(learner)
    prepared = updater._prepare_batch(_rollout(learner, [1.0]), learner.reward_normalizer)
    r = torch.ones(1, 1)
    terminal = replace(prepared, old_values=0 * r)
    advantage, returns = updater._advantages(terminal)
    torch.testing.assert_close(advantage, r)
    torch.testing.assert_close(returns, r)
    learner.model.value = nn.Linear(4, 1)
    with torch.no_grad():
        learner.model.value.weight.zero_()
        learner.model.value.bias.fill_(4.0)
    truncated = replace(prepared, old_values=2 * r, discounts=0.5 * r)
    advantage, returns = updater._advantages(truncated)
    torch.testing.assert_close(advantage, r)
    torch.testing.assert_close(returns, 3 * r)


def test_ppo_clipping_limits_policy_and_value_improvement(subtests: pytest.Subtests) -> None:
    updater = PPOUpdater(_learner())
    with subtests.test(loss="policy", case="zero gradients outside clipping range"):
        ratios = torch.tensor([1.5, 0.5], requires_grad=True)
        policy = updater._policy_loss(ratios, torch.tensor([1.0, -1.0]))
        torch.testing.assert_close(policy, torch.tensor(-0.2))
        (gradient,) = torch.autograd.grad(policy, ratios)
        torch.testing.assert_close(gradient, torch.zeros(2))

    with subtests.test(loss="value", case="larger of clipped and raw error"):
        z = torch.zeros(1)
        sample = _FlatBatch(z, z, z, z, z, torch.ones(1))
        value = updater._value_loss(torch.ones(1), sample)
        torch.testing.assert_close(value, torch.tensor(0.32))
        # Moving away from the return must use the worse, unclipped error.
        torch.testing.assert_close(updater._value_loss(-torch.ones(1), sample), torch.tensor(2.0))


def test_gae_respects_episode_boundaries_for_single_and_batched_rollouts(
    subtests: pytest.Subtests,
) -> None:
    with subtests.test(rollout="single terminal or truncated step"):
        _check_single_step_returns()
    with subtests.test(rollout="independent rows with truncation"):
        _check_batched_returns()


def _check_batched_returns() -> None:
    rewards = torch.tensor([[1.0, 2.0, 50.0], [3.0, 5.0, 8.0]])
    ends = torch.tensor([[False, True, True], [True, False, True]])
    discounts = torch.tensor([[0.9, 0.9, 0.0], [0.0, 0.9, 0.9]])
    values = torch.tensor([[1.0, 0.0, 1.0], [2.0, -3.0, -4.0]])
    successors = torch.tensor([[0.0, 3.0, torch.nan], [torch.inf, -4.0, -5.0]])
    data = AdvantageInputs(rewards, values, successors, discounts, ends, 0.7)
    for trace in (0.7, 1.0):
        advantage, returns = generalized_advantage_estimate(replace(data, gae_lambda=trace))
        expected = torch.tensor(
            [[0.9 * trace * 4.7, 4.7, 49.0], [1.0, 4.4 + 0.9 * trace * 7.5, 7.5]]
        )
        torch.testing.assert_close(advantage, expected)
        torch.testing.assert_close(returns, expected + values)
    with pytest.raises(FloatingPointError, match="bootstrap target"):
        generalized_advantage_estimate(
            replace(data, bootstrap_discounts=torch.full_like(discounts, 0.9))
        )
    flat = AdvantageInputs(rewards[0], values[0], successors[0], discounts[0], ends[0], 0.7)
    torch.testing.assert_close(
        generalized_advantage_estimate(flat)[0], torch.tensor([0.0, 4.7, 49.0])
    )
    with pytest.raises(ValueError, match="GAE inputs"):
        generalized_advantage_estimate(replace(data, values=values.unsqueeze(-1)))


class _Clock:
    def __init__(self) -> None:
        self.tick = 0
        self.releases = 0

    def reset(self, *, seed: int | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
        self.tick = 0
        return torch.zeros(4), {}

    def step(self, action: Any) -> tuple[torch.Tensor, float, bool, bool, dict[str, Any]]:
        self.tick += 1
        return torch.full((4,), float(self.tick)), 1.0, False, False, {}

    def release_controls(self) -> None:
        self.releases += 1


def test_live_ppo_truncates_releases_and_resets_before_next_decision() -> None:
    for source in (
        _trackmania_ppo_config(),
        _trackmania_ppo_config(vision=True),
        _trackmania_sensor_config("ppo"),
        _trackmania_sensor_config("ppo", fusion=True),
    ):
        spec = RunSpec.model_validate(yaml.safe_load(source))
        assert spec.training.reset_after_on_policy_rollout
    learner, store = _learner(), InMemoryReplayStore(4)
    env, pipeline = _Clock(), TensorFeaturePipeline()
    config = RolloutCollectionConfig(
        learner.policy(),
        env,
        100,
        reset_at_rollout_end=spec.training.reset_after_on_policy_rollout,
    )
    collector = FixedStepRolloutCollector(store, pipeline, config)
    collector.collect(2, "first")
    assert env.releases == 1
    batch = OnPolicySequenceSampler(pipeline).sample(store, BatchRequest(1, sequence_length=2))
    assert batch.truncated[0, -1]
    assert not batch.terminated[0, -1]
    assert batch.bootstrap_discounts[0, -1].item() == pytest.approx(0.99)
    learner.update(batch)
    env.tick += 40
    collector.set_policy(learner.policy())
    collector.collect(2, "second")
    after = store.get(store.available_ids())[2]
    assert (after.observation[0].item(), after.next_observation[0].item()) == (0, 1)
