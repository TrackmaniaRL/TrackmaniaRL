"""Randomized Ensemble Double-Q SAC learner."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Unpack

import torch
from torch import nn

from trackmaniarl.algorithms._torch import (
    TorchLearnerBase,
    TorchPolicy,
    evaluated_actor_state,
    finite_bootstrap_target,
    polyak_update,
    weighted_mean,
)
from trackmaniarl.algorithms.sac_config import REDQConfig, REDQOptions, redq_temperature
from trackmaniarl.algorithms.sac_support import (
    SACBatch,
    continuous_batch,
    frozen_modules,
    scalar_batch_output,
)
from trackmaniarl.core.contracts import ModelContract
from trackmaniarl.core.data import PriorityUpdate, TrainingBatch
from trackmaniarl.models.actors import GaussianActor


@dataclass(frozen=True, slots=True)
class _REDQCriticStep:
    loss: torch.Tensor
    td_errors: torch.Tensor


class RandomizedEnsembleSAC(TorchLearnerBase):
    """Research REDQ-SAC with random target subsets and delayed policy updates."""

    checkpoint_progress = ("updates", "update_count")
    accepted_model_contracts = frozenset({ModelContract.ENSEMBLE_ACTOR_CRITIC})
    supports_sequence_training = False
    supports_n_step = False
    priority_rule = "mean-absolute-td-v1"
    _entropy_marker = "redq_entropy_v1"

    def __init__(
        self,
        model: nn.Module | None = None,
        **options: Unpack[REDQOptions],
    ) -> None:
        config = REDQConfig(**options)
        super().__init__(
            model,
            model_factory=config.model_factory,
            initialization=config,
            execution=config.execution,
            seed=config.seed,
        )
        config.validate()
        self._configure(config)

    def _configure(self, config: REDQConfig) -> None:
        self.target_tau = config.target_tau
        self.learning_rate = config.learning_rate
        self.entropy_coefficient = config.entropy_coefficient
        self.target_subset_size = config.target_subset_size
        self.policy_update_interval = config.policy_update_interval
        self.update_count = 0

    def _setup_model(self) -> None:
        assert self.model is not None
        if not hasattr(self.model, "actor") or not hasattr(self.model, "critics"):
            raise TypeError("REDQ model must expose actor and critics")
        if len(self.model.critics) < self.target_subset_size:
            raise ValueError("target_subset_size exceeds ensemble size")
        self._setup_entropy()
        self.target_model = deepcopy(self.model).to(self.device).eval()
        for parameter in self.target_model.parameters():
            parameter.requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(
            self.model.actor.parameters(), lr=self.learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.model.critics.parameters(), lr=self.learning_rate
        )
        self._target_rng = torch.Generator().manual_seed(self.seed)
        # A gradient scaler may skip an optimizer step. Count completed steps
        # independently of the learner clock that schedules policy updates.
        self._steps = {"actor_updates": 0, "critic_updates": 0}
        self.actor_optimizer.register_step_post_hook(self._record_step)
        self.critic_optimizer.register_step_post_hook(self._record_step)

    def _record_step(self, optimizer: torch.optim.Optimizer, *args: Any) -> None:
        key = "actor_updates" if optimizer is self.actor_optimizer else "critic_updates"
        self._steps[key] += 1

    def update(self, batch: TrainingBatch) -> tuple[Mapping[str, float], PriorityUpdate]:
        with self.autocast():
            return self._update(batch)

    def _update(self, batch: TrainingBatch) -> tuple[Mapping[str, float], PriorityUpdate]:
        assert self.model is not None
        prepared = continuous_batch(self._batch(batch), actor=self.model.actor)
        before = self._steps.copy()
        critic = self._critic_step(prepared)
        priority = PriorityUpdate(prepared.source.transition_ids, critic.td_errors.cpu().tolist())
        self._optimize(critic.loss, self.critic_optimizer)
        self.update_count += 1
        actor_loss = self._actor_step(prepared)
        polyak_update(self.model, self.target_model, self.target_tau)
        metrics = {key: float(value - before[key]) for key, value in self._steps.items()}
        metrics["loss/critic"] = float(critic.loss.item())
        if actor_loss is not None and metrics["actor_updates"]:
            metrics["loss/actor"] = float(actor_loss.item())
            metrics["loss/actor_per_update"] = metrics["loss/actor"]
        return metrics, priority

    def _setup_entropy(self) -> None:
        alpha = self.entropy_coefficient
        self._axis_weights: torch.Tensor | None = None
        if isinstance(alpha, (tuple, list)):
            actor = self.model.actor
            if not isinstance(actor, GaussianActor):
                raise TypeError("vector entropy_coefficient requires a GaussianActor")
            if len(alpha) != actor.mean.out_features:
                raise ValueError("entropy_coefficient needs one weight per action dimension")
            # Equal temperatures use the scalar reduction order for exact parity.
            if len(set(alpha)) > 1:
                self._axis_weights = torch.tensor(alpha, device=self.device, dtype=torch.float32)
            self._scalar_weight = alpha[0]
        else:
            self._scalar_weight = alpha

    def _sample(self, observations: Any, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Use the same entropy objective in both optimization steps."""
        actor = self.model.actor
        if self._axis_weights is None:
            actions, log_prob = actor(observations)
            density = scalar_batch_output(log_prob, "actor log probabilities", size)
            return actions, self._scalar_weight * density
        actions, terms, _ = actor.sample_with_log_probabilities(observations)
        if terms.shape != (size, self._axis_weights.numel()):
            raise ValueError("REDQ requires one log probability per action dimension")
        return actions, (terms * self._axis_weights).sum(dim=-1)

    def _critic_targets(self, batch: SACBatch) -> torch.Tensor:
        with torch.no_grad():
            actions, penalty = self._sample(batch.next_observations, batch.rewards.shape[0])
            return finite_bootstrap_target(
                batch.rewards, batch.discounts, self._target_values(batch, actions) - penalty
            )

    def _target_values(self, batch: SACBatch, actions: torch.Tensor) -> torch.Tensor:
        subset = torch.randperm(len(self.model.critics), generator=self._target_rng)[
            : self.target_subset_size
        ].tolist()
        values = [
            scalar_batch_output(
                self.target_model.critics[index](batch.next_observations, actions),
                f"target critic {index} output",
                batch.rewards.shape[0],
            )
            for index in subset
        ]
        return torch.stack(values).amin(dim=0)

    def _critic_step(self, batch: SACBatch) -> _REDQCriticStep:
        targets = self._critic_targets(batch)
        batch_size = batch.rewards.shape[0]
        predictions = torch.stack(
            [
                scalar_batch_output(
                    critic(batch.observations, batch.actions),
                    f"critic {index} output",
                    batch_size,
                )
                for index, critic in enumerate(self.model.critics)
            ]
        )
        errors = predictions - targets.unsqueeze(0)
        td_errors = errors.detach().abs().mean(dim=0)
        loss = weighted_mean(errors.square().mean(dim=0), batch.weights)
        return _REDQCriticStep(loss, td_errors)

    def _actor_step(self, batch: SACBatch) -> torch.Tensor | None:
        if self.update_count % self.policy_update_interval != 0:
            return None
        with frozen_modules(self.model.critics):
            actions, penalty = self._sample(batch.observations, batch.rewards.shape[0])
            actor_loss = (penalty - self._policy_values(batch, actions)).mean()
            self._optimize(actor_loss, self.actor_optimizer)
        return actor_loss

    def _policy_values(self, batch: SACBatch, actions: torch.Tensor) -> torch.Tensor:
        values = [
            scalar_batch_output(
                critic(batch.observations, actions),
                f"critic {index} output",
                batch.rewards.shape[0],
            )
            for index, critic in enumerate(self.model.critics)
        ]
        return torch.stack(values).mean(dim=0)

    def policy(self) -> TorchPolicy:
        assert self.model is not None
        return TorchPolicy(self.model.actor, self.device)

    def state_dict(self) -> Mapping[str, Any]:
        assert self.model is not None
        return {
            self._entropy_marker: (
                list(self.entropy_coefficient)
                if isinstance(self.entropy_coefficient, (list, tuple))
                else self.entropy_coefficient
            ),
            "model": self.model.state_dict(),
            "target_model": self.target_model.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "update_count": self.update_count,
            "target_rng": self._target_rng.get_state(),
            "scaler": self._scaler_state(),
            "rng": self._rng_state(),
        }

    def state_dict_for_policy(self, policy_state: Mapping[str, Any]) -> Mapping[str, Any]:
        assert self.model is not None
        state = evaluated_actor_state(self.state_dict(), self.model, policy_state)
        state["actor_optimizer"] = torch.optim.Adam(
            self.model.actor.parameters(), lr=self.learning_rate
        ).state_dict()
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        assert self.model is not None
        count = state["update_count"]
        if type(count) is not int or count < 0:
            raise ValueError("REDQ checkpoint update_count must be a non-negative integer")
        alpha = self.entropy_coefficient
        markers = {"redq_entropy_v1", "pedal_entropy_v1"}.intersection(state)
        legacy_scalar = not markers and isinstance(alpha, float)
        if not legacy_scalar and (
            markers != {self._entropy_marker}
            or redq_temperature(state[self._entropy_marker]) != alpha
        ):
            raise ValueError("REDQ checkpoint entropy_coefficient does not match")
        if legacy_scalar:
            logging.getLogger(__name__).warning(
                "Legacy REDQ checkpoint has no temperature marker. Cannot verify scalar alpha."
            )
        if isinstance(self.model.actor, GaussianActor):
            for name in ("action_scale", "action_bias"):
                expected = getattr(self.model.actor, name)
                for key in ("model", "target_model"):
                    actual = state[key].get(f"actor.{name}")
                    if not isinstance(actual, torch.Tensor) or not torch.equal(
                        actual.to(expected.device), expected
                    ):
                        raise ValueError("REDQ checkpoint action bounds do not match")
        self.model.load_state_dict(state["model"])
        self.target_model.load_state_dict(state["target_model"])
        self.actor_optimizer.load_state_dict(deepcopy(state["actor_optimizer"]))
        self.critic_optimizer.load_state_dict(deepcopy(state["critic_optimizer"]))
        self.update_count = count
        self._target_rng.set_state(state["target_rng"])
        self._restore_scaler(state["scaler"])
        self._restore_rng(state["rng"])
