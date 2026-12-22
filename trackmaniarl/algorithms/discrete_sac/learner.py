"""Stable discrete soft actor-critic with optional research objectives."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from typing import Any, Unpack

import torch
from torch import nn

from trackmaniarl.algorithms.common.torch import (
    TorchLearnerBase,
    evaluated_actor_state,
    polyak_update,
    weighted_mean,
)
from trackmaniarl.algorithms.discrete_sac.batches import (
    action_values,
    checked_batch,
    flatten_scalars,
    policy_shape,
)
from trackmaniarl.algorithms.discrete_sac.config import SDSACConfig, SDSACOptions
from trackmaniarl.algorithms.discrete_sac.objectives import (
    ClippedCriticObjective,
    EntropyMatchedTarget,
    actor_diagnostics,
    categorical_statistics,
    entropy_matched_diagnostics,
    entropy_matched_target,
    soft_q_log_probabilities,
    terminal_value_loss,
)
from trackmaniarl.algorithms.discrete_sac.policy import DiscretePolicy
from trackmaniarl.algorithms.discrete_sac.update import ActorStep, CriticStep, DiscreteUpdate
from trackmaniarl.algorithms.sac.support import (
    EntropyConfig,
    EntropyRestoreTarget,
    SACBatch,
    alpha_value,
    entropy_state,
    restore_entropy_state,
)
from trackmaniarl.core.contracts import ModelContract
from trackmaniarl.core.data import PriorityUpdate, TrainingBatch
from trackmaniarl.models.backbones import HypersphericalLinear, project_hyperspherical_weights


class StableDiscreteSoftActorCritic(TorchLearnerBase):
    """Supported one-step SD-SAC with target-policy entropy anchoring by default.

    Entropy-matched targets and forward-KL policy projection are experimental.
    """

    accepted_model_contracts = frozenset({ModelContract.DISCRETE_ACTOR_CRITIC})
    supports_sequence_training = False
    supports_n_step = False
    priority_rule = "mean-absolute-td-v1"

    def __init__(
        self,
        model: nn.Module | None = None,
        **options: Unpack[SDSACOptions],
    ) -> None:
        config = SDSACConfig(**options)
        super().__init__(
            model,
            model_factory=config.model_factory,
            initialization=config,
            execution=config.execution,
            seed=config.seed,
        )
        config.validate()
        self._configure(config)

    def _configure(self, config: SDSACConfig) -> None:
        self.learning_rate = config.learning_rate
        self.actor_learning_rate = (
            config.learning_rate
            if config.actor_learning_rate is None
            else config.actor_learning_rate
        )
        self.entropy_learning_rate = (
            config.learning_rate
            if config.entropy_learning_rate is None
            else config.entropy_learning_rate
        )
        self.entropy_coefficient_min = config.entropy_coefficient_min
        self.entropy_coefficient_max = config.entropy_coefficient_max
        self.actor_objective = config.actor_objective
        self.target_tau = config.target_tau
        self.initial_entropy_coefficient = config.entropy_coefficient
        self.entropy_mode = "learned" if config.learn_entropy_coefficient else "fixed"
        self.target_entropy = config.target_entropy
        self.q_clip_epsilon = config.q_clip_epsilon
        self.terminal_value_loss_coefficient = config.terminal_value_loss_coefficient
        self.entropy_penalty_coefficient = config.entropy_penalty_coefficient
        self.entropy_penalty_reference = config.entropy_penalty_reference
        self.actor_temperature = config.actor_temperature
        self.backup_entropy_coefficient = config.backup_entropy_coefficient

    def _setup_model(self) -> None:
        assert self.model is not None
        if not all(hasattr(self.model, name) for name in ("actor", "q1", "q2")):
            raise TypeError("SD-SAC model must expose actor, q1 and q2")
        if self.actor_objective == "soft_q_forward_kl" and not callable(
            getattr(self.model.actor, "log_probabilities", None)
        ):
            raise TypeError("soft_q_forward_kl requires actor.log_probabilities")
        self.target_model = deepcopy(self.model).to(self.device).eval()
        for parameter in self.target_model.parameters():
            parameter.requires_grad_(False)
        self._setup_optimizers()
        config = EntropyConfig(
            self.initial_entropy_coefficient, self.entropy_learning_rate, self.entropy_mode
        )
        self.log_alpha, self.alpha_optimizer = entropy_state(config, self.device)

    def _setup_optimizers(self) -> None:
        assert self.model is not None
        groups = {
            name: list(getattr(self.model, name).parameters()) for name in ("actor", "q1", "q2")
        }
        owners: set[int] = set()
        for name, parameters in groups.items():
            identifiers = {id(parameter) for parameter in parameters}
            if owners.intersection(identifiers) or len(identifiers) != len(parameters):
                raise ValueError(f"SD-SAC actor, q1 and q2 parameters must be disjoint ({name})")
            owners.update(identifiers)
        self.actor_optimizer = torch.optim.Adam(groups["actor"], lr=self.actor_learning_rate)
        self.critic_optimizer = torch.optim.Adam(
            groups["q1"] + groups["q2"],
            lr=self.learning_rate,
        )

    def update(self, batch: TrainingBatch) -> tuple[Mapping[str, float], PriorityUpdate]:
        with self._optimization_cycle():
            return self._update(batch)

    def _update(self, batch: TrainingBatch) -> tuple[Mapping[str, float], PriorityUpdate]:
        assert self.model is not None
        if batch.metadata.get("n_step", 1) != 1:
            raise ValueError("SD-SAC requires n_step=1; generic n-step omits intermediate entropy")
        prepared = self._prepare_batch(batch)
        alpha = alpha_value(self.log_alpha, self.initial_entropy_coefficient, self.device)
        if alpha.numel() != 1 or not bool(torch.isfinite(alpha) & (alpha > 0)):
            raise ValueError("SD-SAC alpha must be finite and positive")
        with self.autocast():
            critic = self._critic_step(prepared, alpha)
            policy = self._current_policy(prepared)
        if policy[0].shape[1] != critic.action_count:
            raise ValueError("SD-SAC current actor and critic action counts must match")
        self._optimize(critic.loss, self.critic_optimizer)
        # Forward normalizes effective rows, but Adam updates the raw rows.
        # Keep their radius fixed so the effective step cannot shrink as the
        # redundant raw norm drifts. Match the value learner's Simba contract.
        project_hyperspherical_weights(self.model.q1)
        project_hyperspherical_weights(self.model.q2)
        # Leave the previous autocast cache before re-reading the updated critics.
        with self.autocast():
            actor = self._actor_step(prepared, alpha, policy=policy)
        self._optimize(actor.loss, self.actor_optimizer)
        project_hyperspherical_weights(self.model.actor)
        alpha_loss = self._entropy_loss(actor)
        polyak_update(self.model, self.target_model, self.target_tau)
        current_alpha = alpha_value(self.log_alpha, self.initial_entropy_coefficient, self.device)
        update = DiscreteUpdate(critic, actor, alpha_loss, current_alpha, alpha)
        return update.result(prepared.source.transition_ids)

    def _prepare_batch(self, batch: TrainingBatch) -> SACBatch:
        size = len(batch.transition_ids)
        # A scalar column is supported; a declared or actual temporal batch is not.
        layout_rewards = batch.rewards
        if isinstance(layout_rewards, torch.Tensor) and layout_rewards.shape == (size, 1):
            layout_rewards = layout_rewards.reshape(size)
        self._validate_batch_layout(replace(batch, rewards=layout_rewards))
        normalized = self._batch(flatten_scalars(batch))
        return checked_batch(normalized)

    def _current_policy(self, batch: SACBatch) -> tuple[torch.Tensor, torch.Tensor]:
        policy = categorical_statistics(self.model.actor, batch.observations)
        shape = policy_shape(policy, batch.rewards.numel())
        self._desired_entropy(shape[1])
        valid = torch.isfinite(policy[0]).all() & torch.isfinite(policy[1]).all()
        valid = valid & (batch.actions < shape[1]).all()
        if self.entropy_penalty_coefficient and self.entropy_penalty_reference == "behavior":
            reference = self._entropy_reference(batch, batch.rewards)
            valid = valid & (reference <= math.log(shape[1]) + 1e-6).all()
        if not bool(valid):
            raise ValueError("SD-SAC invalid actor probabilities, action index or behavior entropy")
        return policy

    def _critic_targets(self, batch: SACBatch, alpha: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            next_probabilities, next_log_probabilities = categorical_statistics(
                self.model.actor, batch.next_observations
            )
            next_shape = policy_shape(
                (next_probabilities, next_log_probabilities), batch.rewards.numel()
            )
            self._desired_entropy(next_probabilities.shape[-1])
            q1 = action_values(
                self.target_model.q1(batch.next_observations), next_shape, "target q1"
            )
            q2 = action_values(
                self.target_model.q2(batch.next_observations), next_shape, "target q2"
            )
            next_q = 0.5 * q1 + 0.5 * q2
            # An explicit coefficient decouples the backed-up entropy bonus from the
            # temperature that shapes the actor target; zero backs up E_pi[Q].
            weight = (
                alpha
                if self.backup_entropy_coefficient is None
                else alpha.new_tensor(self.backup_entropy_coefficient)
            )
            next_value = (next_probabilities * (next_q - weight * next_log_probabilities)).sum(1)
            terminal = batch.discounts.eq(0)
            continuation = torch.where(terminal, torch.zeros_like(next_value), next_value)
            targets = batch.rewards + batch.discounts * continuation
            if not bool(torch.isfinite(continuation).all() & torch.isfinite(targets).all()):
                raise ValueError("SD-SAC non-finite continuation or critic target")
            return targets

    def _critic_step(self, batch: SACBatch, alpha: torch.Tensor) -> CriticStep:
        targets = self._critic_targets(batch, alpha)
        indices = batch.actions[:, None]
        values1 = self.model.q1(batch.observations)
        if values1.ndim != 2 or values1.shape[1] < 2:
            raise ValueError("SD-SAC q1 must produce [batch, actions] with at least two actions")
        shape = (batch.rewards.numel(), int(values1.shape[1]))
        values1 = action_values(values1, shape, "q1")
        values2 = action_values(self.model.q2(batch.observations), shape, "q2")
        valid = torch.isfinite(values1).all() & torch.isfinite(values2).all()
        if not bool(valid & (batch.actions >= 0).all() & (batch.actions < shape[1]).all()):
            raise ValueError("SD-SAC current critics or action indices are invalid")
        q1 = values1.gather(1, indices).squeeze(1)
        q2 = values2.gather(1, indices).squeeze(1)
        clipping = ClippedCriticObjective(targets, batch.source.terminated, self.q_clip_epsilon)
        losses, diagnostics = clipping.losses((q1, q2), self._clipping_reference(batch, shape))
        loss = weighted_mean(losses, batch.weights)
        terminal_loss = loss.new_zeros(())
        if self.terminal_value_loss_coefficient:
            terminal_loss = terminal_value_loss(
                (q1, q2), batch.rewards, batch.source.terminated, batch.weights
            )
            loss = loss + self.terminal_value_loss_coefficient * terminal_loss
        return CriticStep(
            loss,
            q1,
            q2,
            targets,
            {**diagnostics, "loss/terminal_value": terminal_loss.detach()},
            action_count=shape[1],
        )

    @torch.no_grad()
    def _clipping_reference(
        self, batch: SACBatch, shape: tuple[int, int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values1 = action_values(
            self.target_model.q1(batch.observations), shape, "current target q1"
        )
        values2 = action_values(
            self.target_model.q2(batch.observations), shape, "current target q2"
        )
        if not bool(torch.isfinite(values1).all() & torch.isfinite(values2).all()):
            raise ValueError("SD-SAC current target critics produced non-finite values")
        indices = batch.actions[:, None]
        return values1.gather(1, indices).squeeze(1), values2.gather(1, indices).squeeze(1)

    def _actor_step(
        self,
        batch: SACBatch,
        alpha: torch.Tensor,
        *,
        policy: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> ActorStep:
        # Actor parameters are disjoint from critics; reuse its graph across the
        # critic step while evaluating the actor loss against the updated critics.
        probabilities, log_probabilities = (
            categorical_statistics(self.model.actor, batch.observations)
            if policy is None
            else policy
        )
        shape = policy_shape((probabilities, log_probabilities), probabilities.shape[0])
        # The actor improves against fixed critic values. Building a critic graph
        # only to detach it wastes memory and compute on every actor update.
        with torch.no_grad():
            q1 = action_values(self.model.q1(batch.observations), shape, "q1").float()
            q2 = action_values(self.model.q2(batch.observations), shape, "q2").float()
            q_values = 0.5 * q1 + 0.5 * q2
            matched: EntropyMatchedTarget | None = None
            if self.actor_temperature == "entropy_matched":
                matched = entropy_matched_target(q_values, self._desired_entropy(shape[1]))
                target_log_probabilities = matched.log_probabilities
            else:
                target_log_probabilities = soft_q_log_probabilities(q_values, alpha)
        if self.actor_objective == "soft_q_forward_kl":
            # An explicit variant, not canonical SD-SAC. Detached cross-entropy
            # keeps a gradient toward missed actions even for saturated logits.
            actor_loss = -(target_log_probabilities.exp() * log_probabilities).sum(1).mean()
        else:
            actor_loss = (probabilities * (alpha * log_probabilities - q_values)).sum(1).mean()
        entropy = -(probabilities * log_probabilities).sum(1)
        diagnostics = actor_diagnostics(
            (probabilities.detach(), log_probabilities.detach()), (q1, q2), target_log_probabilities
        )
        if matched is not None:
            diagnostics.update(entropy_matched_diagnostics(matched))
        desired = self._desired_entropy(probabilities.shape[-1])
        diagnostics["policy/entropy_target"] = entropy.new_tensor(desired)
        diagnostics["policy/entropy_target_error"] = entropy.detach().mean() - desired
        diagnostics["loss/entropy_penalty"] = torch.zeros((), device=entropy.device)
        if self.entropy_penalty_coefficient:
            reference = self._entropy_reference(batch, entropy)
            penalty = self.entropy_penalty_coefficient * (entropy - reference).square().mean()
            actor_loss = actor_loss + penalty
            diagnostics["loss/entropy_penalty"] = penalty.detach()
            diagnostics["policy/reference_entropy"] = reference.mean()
            diagnostics["policy/entropy_reference_gap"] = (entropy.detach() - reference).mean()
        return ActorStep(actor_loss, entropy, int(probabilities.shape[-1]), diagnostics)

    def _entropy_penalty(self, batch: SACBatch, entropy: torch.Tensor) -> torch.Tensor:
        return (entropy - self._entropy_reference(batch, entropy)).square().mean()

    def _entropy_reference(self, batch: SACBatch, entropy: torch.Tensor) -> torch.Tensor:
        if self.entropy_penalty_reference == "behavior":
            stored = batch.source.metadata.get("behavior_entropies")
            if not isinstance(stored, torch.Tensor) or stored.shape != entropy.shape:
                raise ValueError(
                    "Behavior entropy penalty requires one stored entropy per transition"
                )
            target_entropy = stored.detach().to(device=entropy.device, dtype=entropy.dtype)
            if not bool(torch.isfinite(target_entropy).all() & (target_entropy >= 0).all()):
                raise ValueError("Stored behavior entropies must be finite and non-negative")
            return target_entropy
        with torch.no_grad():
            target_probabilities, target_logs = categorical_statistics(
                self.target_model.actor, batch.observations
            )
            target_entropy = -(target_probabilities * target_logs).sum(1)
        return target_entropy

    def _desired_entropy(self, action_count: int) -> float:
        maximum = math.log(action_count)
        if self.target_entropy is None:
            return 0.98 * maximum
        if self.target_entropy > maximum:
            raise ValueError("SD-SAC target_entropy cannot exceed log(action_count)")
        if self.actor_temperature == "entropy_matched" and self.target_entropy >= maximum:
            # Critic targets ask for this before any optimizer step, so an
            # unreachable matched target fails before weights change.
            raise ValueError("entropy_matched target_entropy must be below log(action_count)")
        return self.target_entropy

    def _entropy_loss(self, actor: ActorStep) -> torch.Tensor:
        alpha_loss = torch.zeros((), device=self.device)
        if self.log_alpha is None:
            return alpha_loss
        desired = self._desired_entropy(actor.action_count)
        alpha_loss = (self.log_alpha * (actor.entropy.detach() - desired)).mean()
        assert self.alpha_optimizer is not None
        self._optimize(alpha_loss, self.alpha_optimizer)
        with torch.no_grad():
            if self.entropy_coefficient_min is not None:
                self.log_alpha.clamp_(min=math.log(self.entropy_coefficient_min))
            if self.entropy_coefficient_max is not None:
                self.log_alpha.clamp_(max=math.log(self.entropy_coefficient_max))
        return alpha_loss

    def policy(self) -> DiscretePolicy:
        self._require_complete_cycle()
        assert self.model is not None
        return DiscretePolicy(self.model.actor, self.device)

    def state_dict(self) -> Mapping[str, Any]:
        self._require_complete_cycle()
        assert self.model is not None
        return {
            "model": self.model.state_dict(),
            "target_model": self.target_model.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu() if self.log_alpha is not None else None,
            "alpha_optimizer": self.alpha_optimizer.state_dict() if self.alpha_optimizer else None,
            "scaler": self._scaler_state(),
            "rng": self._rng_state(),
            "sd_sac_options": self._checkpoint_options(),
        }

    def state_dict_for_policy(self, policy_state: Mapping[str, Any]) -> Mapping[str, Any]:
        assert self.model is not None
        state = evaluated_actor_state(self.state_dict(), self.model, policy_state)
        state["actor_optimizer"] = torch.optim.Adam(
            self.model.actor.parameters(), lr=self.actor_learning_rate
        ).state_dict()
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        assert self.model is not None
        self._validate_checkpoint_options(state)
        self._incomplete_cycle = True
        self.model.load_state_dict(state["model"])
        self.target_model.load_state_dict(state["target_model"])
        # Optimizer loading may otherwise retain same-device checkpoint tensors.
        self.actor_optimizer.load_state_dict(deepcopy(state["actor_optimizer"]))
        self.critic_optimizer.load_state_dict(deepcopy(state["critic_optimizer"]))
        entropy = EntropyRestoreTarget(self.log_alpha, self.alpha_optimizer, self.device)
        restore_entropy_state(
            entropy,
            {
                "log_alpha": state["log_alpha"],
                "alpha_optimizer": deepcopy(state["alpha_optimizer"]),
            },
        )
        self._restore_scaler(state["scaler"])
        self._restore_rng(state["rng"])
        self._incomplete_cycle = False

    def _checkpoint_options(self) -> Mapping[str, Any]:
        options: dict[str, Any] = {
            "actor_objective": self.actor_objective,
            "priority_td_error": "mean_absolute",
            "learning_rate": self.learning_rate,
            "actor_learning_rate": self.actor_learning_rate,
            "entropy_learning_rate": self.entropy_learning_rate,
            "entropy_coefficient_min": self.entropy_coefficient_min,
            "entropy_coefficient_max": self.entropy_coefficient_max,
            "entropy_mode": self.entropy_mode,
            "initial_entropy_coefficient": self.initial_entropy_coefficient,
            "target_entropy": self.target_entropy,
            "target_tau": self.target_tau,
            "q_clip_epsilon": self.q_clip_epsilon,
            "entropy_penalty_coefficient": self.entropy_penalty_coefficient,
            "entropy_penalty_reference": self.entropy_penalty_reference,
        }
        if self.terminal_value_loss_coefficient:
            options["terminal_value_loss_coefficient"] = self.terminal_value_loss_coefficient
        if self.actor_temperature != "learned":
            options["actor_temperature"] = self.actor_temperature
        if self.backup_entropy_coefficient is not None:
            options["backup_entropy_coefficient"] = self.backup_entropy_coefficient
        if self.model is not None and any(
            isinstance(module, HypersphericalLinear) for module in self.model.modules()
        ):
            # A saved Adam trajectory without projection is a different optimizer
            # contract. Do not silently resume it under the repaired behavior.
            options["hyperspherical_projection"] = True
        return options

    def _validate_checkpoint_options(self, state: Mapping[str, Any]) -> None:
        for required in ("log_alpha", "alpha_optimizer"):
            if required not in state:
                raise KeyError(required)
        if state.get("sd_sac_options") != self._checkpoint_options():
            raise ValueError("checkpoint SD-SAC options do not match the learner")
        for name, expected_rate in (
            ("actor_optimizer", self.actor_learning_rate),
            ("critic_optimizer", self.learning_rate),
            ("alpha_optimizer", self.entropy_learning_rate),
        ):
            optimizer = state.get(name)
            if name == "alpha_optimizer" and self.entropy_mode == "fixed":
                continue
            if not isinstance(optimizer, Mapping) or not optimizer.get("param_groups"):
                raise ValueError(f"checkpoint is missing {name} parameter groups")
            if any(group.get("lr") != expected_rate for group in optimizer["param_groups"]):
                raise ValueError(f"checkpoint {name} learning rate does not match the learner")
        if self.entropy_mode == "learned":
            log_alpha = state.get("log_alpha")
            if not isinstance(log_alpha, torch.Tensor) or log_alpha.numel() != 1:
                raise ValueError("checkpoint must contain scalar learned log_alpha")
            if not bool(torch.isfinite(log_alpha).all()):
                raise ValueError("checkpoint log_alpha must be finite")
            coefficient = log_alpha.float().exp()
            if not bool(torch.isfinite(coefficient).all()) or not bool(coefficient > 0):
                raise ValueError("checkpoint alpha must be finite and positive in float32")
            for bound, lower in (
                (self.entropy_coefficient_min, True),
                (self.entropy_coefficient_max, False),
            ):
                if bound is not None:
                    limit = log_alpha.new_tensor(math.log(bound))
                    outside = bool(log_alpha < limit) if lower else bool(log_alpha > limit)
                    if outside:
                        raise ValueError("checkpoint log_alpha is outside configured bounds")
