from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from trackmaniarl.algorithms._torch import backward_checked
from trackmaniarl.algorithms.batch_validation import (
    checked_observations,
    continuous_actions,
    real_tensor,
    validate_ids,
    validate_samples,
)
from trackmaniarl.algorithms.ppo_support import (
    AdvantageInputs,
    _flatten_samples,
    _float_tensor_tree,
    _index_samples,
    _RewardNormalizer,
    generalized_advantage_estimate,
)
from trackmaniarl.core.data import TrainingBatch

if TYPE_CHECKING:
    from trackmaniarl.algorithms.proximal_policy_optimization import ProximalPolicyOptimization


@dataclass(frozen=True, slots=True)
class _PreparedBatch:
    raw_observations: Any
    observations: Any
    latent_actions: torch.Tensor
    old_log_probabilities: torch.Tensor
    old_values: torch.Tensor
    rewards: torch.Tensor
    discounts: torch.Tensor
    episode_ends: torch.Tensor
    next_observations: Any


@dataclass(frozen=True, slots=True)
class _FlatBatch:
    observations: Any
    latent_actions: torch.Tensor
    old_log_probabilities: torch.Tensor
    old_values: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor

    def select(self, indices: torch.Tensor) -> _FlatBatch:
        return _FlatBatch(
            observations=_index_samples(self.observations, indices),
            latent_actions=self.latent_actions[indices],
            old_log_probabilities=self.old_log_probabilities[indices],
            old_values=self.old_values[indices],
            advantages=self.advantages[indices],
            returns=self.returns[indices],
        )


@dataclass(frozen=True, slots=True)
class _Losses:
    policy: torch.Tensor
    value: torch.Tensor
    entropy: torch.Tensor
    total: torch.Tensor
    ratio: torch.Tensor
    log_ratio: torch.Tensor


_METRIC_NAMES = (
    "loss/policy",
    "loss/value",
    "state/entropy",
    "state/approx_kl",
    "state/clip_fraction",
)
_KL_INDEX = _METRIC_NAMES.index("state/approx_kl")


@dataclass(frozen=True, slots=True)
class _TrainingOutcome:
    totals: torch.Tensor
    samples: int
    stopped_early: bool


class PPOUpdater:
    def __init__(self, owner: ProximalPolicyOptimization) -> None:
        self.owner = owner

    def update(self, batch: TrainingBatch) -> tuple[Mapping[str, float], int]:
        batch = _validated_rollout(batch)
        # Commit new moments and discounted carry only after all minibatches succeed.
        reward_normalizer = deepcopy(self.owner.reward_normalizer)
        observation_normalizer = deepcopy(self.owner.observation_normalizer)
        prepared = self._prepare_batch(batch, reward_normalizer)
        flat = self._flat_batch(prepared)
        observation_normalizer.update(prepared.raw_observations, prepared.rewards.ndim)
        outcome = self._optimize_epochs(flat)
        self.owner.reward_normalizer = reward_normalizer
        self.owner.observation_normalizer = observation_normalizer
        return self._metrics(outcome), prepared.rewards.numel()

    def _prepare_batch(
        self, batch: TrainingBatch, reward_normalizer: _RewardNormalizer
    ) -> _PreparedBatch:
        device = self.owner.device
        latent_actions = _behavior_tensor(batch, "behavior_latent_actions", device)
        if latent_actions.shape != batch.actions.shape:
            raise ValueError("PPO latent actions must match the sampled action shape")

        def behavior(name: str) -> torch.Tensor:
            return _scalar_field(_behavior_tensor(batch, name, device), name, batch.rewards)

        observations = _float_tensor_tree(batch.observations, "observations")
        successors = _float_tensor_tree(batch.next_observations, "next_observations")
        normalize = self.owner.observation_normalizer.normalize
        ends = batch.terminated | batch.truncated
        return _PreparedBatch(
            raw_observations=observations,
            observations=normalize(observations, batch.rewards.ndim),
            latent_actions=latent_actions,
            old_log_probabilities=behavior("behavior_log_probabilities"),
            old_values=behavior("behavior_values"),
            rewards=_normalized_rewards(batch, ends, reward_normalizer),
            discounts=batch.bootstrap_discounts.float(),
            episode_ends=ends,
            next_observations=normalize(successors, batch.rewards.ndim),
        )

    def _flat_batch(self, prepared: _PreparedBatch) -> _FlatBatch:
        advantages, returns = self._advantages(prepared)
        return _FlatBatch(
            _flatten_samples(prepared.observations, returns),
            _flatten_samples(prepared.latent_actions, returns),
            prepared.old_log_probabilities.reshape(-1),
            prepared.old_values.reshape(-1),
            advantages.reshape(-1),
            returns.reshape(-1),
        )

    def _advantages(self, prepared: _PreparedBatch) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            # PPO's frame encoders expect the same single sample axis used in minibatches.
            successors = _flatten_samples(prepared.next_observations, prepared.rewards)
            next_values = _scalar_field(
                self.owner.model.value(successors), "next values", prepared.rewards.reshape(-1)
            ).reshape_as(prepared.rewards)
            advantages, returns = generalized_advantage_estimate(
                AdvantageInputs(
                    prepared.rewards,
                    prepared.old_values,
                    next_values,
                    prepared.discounts,
                    prepared.episode_ends,
                    self.owner.gae_lambda,
                )
            )
            if not bool(torch.isfinite(advantages).all() & torch.isfinite(returns).all()):
                raise FloatingPointError("non-finite PPO advantages or returns")
            if advantages.numel() == 1:
                return advantages, returns
            scale = advantages.std(unbiased=False).clamp_min(1e-8)
            return (advantages - advantages.mean()) / scale, returns

    def _optimize_epochs(self, batch: _FlatBatch) -> _TrainingOutcome:
        totals = torch.zeros(len(_METRIC_NAMES), device=self.owner.device)
        samples = 0
        count = batch.returns.numel()
        target_kl = self.owner.target_kl
        for _ in range(self.owner.update_epochs):
            epoch = self._optimize_epoch(batch)
            totals += epoch
            samples += count
            if target_kl is not None and float(epoch[_KL_INDEX].item()) / count > target_kl:
                return _TrainingOutcome(totals, samples, stopped_early=True)
        return _TrainingOutcome(totals, samples, stopped_early=False)

    def _optimize_epoch(self, batch: _FlatBatch) -> torch.Tensor:
        permutation = torch.randperm(batch.returns.numel(), device=self.owner.device)
        totals = torch.zeros(len(_METRIC_NAMES), device=self.owner.device)
        size = self.owner.minibatch_size
        for start in range(0, len(permutation), size):
            indices = permutation[start : start + size]
            totals += self._minibatch_step(batch.select(indices)) * indices.numel()
        return totals

    def _minibatch_step(self, batch: _FlatBatch) -> torch.Tensor:
        losses = self._losses(batch)
        self._optimize(losses.total)
        return self._loss_metrics(losses)

    def _losses(self, batch: _FlatBatch) -> _Losses:
        with self.owner.autocast():
            log_probabilities, entropy = self.owner.model.actor.evaluate_latent_actions(
                batch.observations, batch.latent_actions
            )
            log_probabilities = _scalar_field(log_probabilities, "log probabilities", batch.returns)
            values = _scalar_field(
                self.owner.model.value(batch.observations), "values", batch.returns
            )
            log_ratio = log_probabilities - batch.old_log_probabilities
            ratio = log_ratio.exp()
            policy = self._policy_loss(ratio, batch.advantages)
            value = self._value_loss(values, batch)
            total = policy + self.owner.value_coefficient * value
            total -= self.owner.entropy_coefficient * entropy.mean()
        if not bool(
            torch.isfinite(total) & torch.isfinite(ratio).all() & torch.isfinite(log_ratio).all()
        ):
            raise FloatingPointError("non-finite PPO likelihood ratio or loss")
        return _Losses(policy, value, entropy, total, ratio, log_ratio)

    def _policy_loss(self, ratio: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
        clipped = ratio.clamp(1.0 - self.owner.clip_epsilon, 1.0 + self.owner.clip_epsilon)
        return -torch.minimum(ratio * advantages, clipped * advantages).mean()

    def _value_loss(self, values: torch.Tensor, batch: _FlatBatch) -> torch.Tensor:
        clipped = batch.old_values + (values - batch.old_values).clamp(
            -self.owner.value_clip_epsilon, self.owner.value_clip_epsilon
        )
        raw_error = (values - batch.returns).square()
        clipped_error = (clipped - batch.returns).square()
        return 0.5 * torch.maximum(raw_error, clipped_error).mean()

    def _optimize(self, loss: torch.Tensor) -> None:
        owner = self.owner
        assert owner.scaler is not None
        backward_checked(owner.scaler, (loss, owner.optimizer))
        torch.nn.utils.clip_grad_norm_(
            owner.model.parameters(),
            owner.max_gradient_norm,
            error_if_nonfinite=True,
        )
        owner._step_optimizer(owner.optimizer)
        owner.scaler.update()

    def _loss_metrics(self, losses: _Losses) -> torch.Tensor:
        with torch.no_grad():
            approximate_kl = ((losses.ratio - 1.0) - losses.log_ratio).mean()
            clip_fraction = ((losses.ratio - 1.0).abs() > self.owner.clip_epsilon).float().mean()
        return torch.stack(
            (losses.policy, losses.value, losses.entropy.mean(), approximate_kl, clip_fraction)
        ).detach()

    @staticmethod
    def _metrics(outcome: _TrainingOutcome) -> Mapping[str, float]:
        means = (outcome.totals / outcome.samples).tolist()
        metrics = dict(zip(_METRIC_NAMES, means, strict=True))
        metrics["state/early_stop"] = float(outcome.stopped_early)
        return metrics


def _normalized_rewards(
    batch: TrainingBatch, ends: torch.Tensor, normalizer: _RewardNormalizer
) -> torch.Tensor:
    rewards = _tensor(batch.rewards, "rewards").float()
    if not normalizer.enabled:
        return rewards
    if "gamma" not in batch.metadata:
        raise ValueError("PPO reward normalization requires gamma in batch metadata")
    gamma = float(batch.metadata["gamma"])
    if rewards.ndim == 2:
        return normalizer.normalize(rewards, ends, gamma)
    # Flat transitions have no history and cannot supply carry for the next update.
    normalizer.discounted_returns = None
    normalized = normalizer.normalize(rewards[:, None], ends[:, None], gamma)
    normalizer.discounted_returns = None
    return normalized[:, 0]


def _scalar_field(value: Any, name: str, reference: torch.Tensor) -> torch.Tensor:
    tensor = _tensor(value, name)
    if tensor.shape == (*reference.shape, 1):
        return tensor.squeeze(-1)
    if tensor.shape != reference.shape:
        raise ValueError(f"PPO {name} must have one scalar per reward")
    return tensor


def _tensor(value: Any, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor after feature collation")
    return value


def _behavior_tensor(batch: TrainingBatch, key: str, device: torch.device) -> torch.Tensor:
    value = batch.metadata.get(key)
    if value is None:
        raise ValueError(f"PPO batch is missing {key} captured by EpisodeCollector")
    tensor = real_tensor(torch.as_tensor(value, device=device), key)
    if not bool(torch.isfinite(tensor).all()):
        raise FloatingPointError(f"non-finite PPO {key}")
    return tensor


def _validated_rollout(batch: TrainingBatch) -> TrainingBatch:
    rewards = _tensor(batch.rewards, "rewards")
    batch = replace(
        batch,
        bootstrap_discounts=_scalar_field(
            batch.bootstrap_discounts, "bootstrap_discounts", rewards
        ),
        terminated=_scalar_field(batch.terminated, "terminated", rewards),
        truncated=_scalar_field(batch.truncated, "truncated", rewards),
    )
    validate_samples(batch)
    validate_ids(batch.transition_ids, rewards.numel())
    continuous_actions(batch)
    return checked_observations(batch, batch.bootstrap_discounts)
