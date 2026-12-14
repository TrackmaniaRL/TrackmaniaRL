"""Continuous-control Proximal Policy Optimization for bounded racing actions."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Unpack, cast

import numpy as np
import torch
from torch import nn

from trackmaniarl.algorithms.common.torch import (
    TorchLearnerBase,
    checkpoint_count,
    validate_action_bounds,
)
from trackmaniarl.algorithms.ppo.config import PPOConfig, PPOOptions
from trackmaniarl.algorithms.ppo.support import (
    NormalizerConfig,
    _ObservationNormalizer,
    _RewardNormalizer,
)
from trackmaniarl.algorithms.ppo.update import PPOUpdater
from trackmaniarl.core.contracts import ModelContract, PolicyMode
from trackmaniarl.core.data import TrainingBatch
from trackmaniarl.core.pytree import sanitize_finite, tree_map, tree_to_device


class _PpoPolicy:
    def __init__(
        self, model: nn.Module, device: torch.device, normalizer: _ObservationNormalizer
    ) -> None:
        self.actor = deepcopy(cast(Any, model).actor).to(device).eval()
        self.value = deepcopy(cast(Any, model).value).to(device).eval()
        self.device = device
        self.observation_normalizer = deepcopy(normalizer)
        self._inference_warmed = False

    def warm_up(self, observation: Any) -> None:
        """Initialize inference kernels without sampling or changing training state."""
        if not self._inference_warmed:
            self._sample(observation, PolicyMode.EVALUATION)
            self._inference_warmed = True

    def act(self, observation: Any, mode: PolicyMode = PolicyMode.ONLINE) -> np.ndarray[Any, Any]:
        action, _ = self._sample(observation, mode)
        return action

    def act_with_info(
        self, observation: Any, mode: PolicyMode = PolicyMode.ONLINE
    ) -> tuple[np.ndarray[Any, Any], Mapping[str, Any]]:
        action, info = self._sample(observation, mode)
        return action, info

    def _sample(
        self, observation: Any, mode: PolicyMode
    ) -> tuple[np.ndarray[Any, Any], dict[str, Any]]:
        prepared = self._prepare_observation(observation)
        with torch.no_grad():
            sample = cast(Any, self.actor).sample_with_latent
            action, log_probability, latent_action = sample(prepared, mode=mode)
            value = self.value(prepared)
        if log_probability.numel() != 1 or value.numel() != 1:
            raise ValueError("PPO rollout policy expects one unbatched observation")
        return action[0].detach().cpu().numpy(), self._rollout_info(
            log_probability, value, latent_action
        )

    def _prepare_observation(self, observation: Any) -> Any:
        prepared = tree_to_device(sanitize_finite(observation), self.device)
        prepared = self.observation_normalizer.normalize(prepared, sample_dimensions=0)
        return tree_map(
            lambda leaf: leaf.unsqueeze(0) if isinstance(leaf, torch.Tensor) else leaf,
            prepared,
        )

    @staticmethod
    def _rollout_info(
        log_probability: torch.Tensor, value: torch.Tensor, latent_action: torch.Tensor
    ) -> dict[str, Any]:
        return {
            "_trackmaniarl_behavior_log_probability": float(log_probability.item()),
            "_trackmaniarl_behavior_value": float(value.item()),
            "_trackmaniarl_behavior_latent_action": latent_action[0].detach().cpu().numpy(),
        }

    def export_state(self) -> Mapping[str, Any]:
        return {
            **{f"actor.{key}": value for key, value in self.actor.state_dict().items()},
            **{f"value.{key}": value for key, value in self.value.state_dict().items()},
            "observation_normalizer": deepcopy(self.observation_normalizer.state_dict()),
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        expected = {
            *(f"actor.{key}" for key in self.actor.state_dict()),
            *(f"value.{key}" for key in self.value.state_dict()),
            "observation_normalizer",
        }
        if set(state) != expected:
            raise ValueError("PPO policy state does not match the actor-value model")
        normalizer_state = state["observation_normalizer"]
        if not isinstance(normalizer_state, Mapping):
            raise ValueError("PPO policy observation normalizer state must be a mapping")
        normalizer = deepcopy(self.observation_normalizer)
        normalizer.load_state_dict(deepcopy(normalizer_state))
        actor = {
            key.removeprefix("actor."): value
            for key, value in state.items()
            if key.startswith("actor.")
        }
        value = {
            key.removeprefix("value."): item
            for key, item in state.items()
            if key.startswith("value.")
        }
        validate_action_bounds(self.actor, actor, prefix="")
        self.actor.load_state_dict(actor)
        self.value.load_state_dict(value)
        self.observation_normalizer = normalizer


class ProximalPolicyOptimization(TorchLearnerBase):
    """PPO with GAE, value clipping, KL stopping and bounded Gaussian actions."""

    checkpoint_progress = ("transitions", "processed_transitions")
    accepted_model_contracts = frozenset({ModelContract.CONTINUOUS_ACTOR_VALUE})
    on_policy = True

    def __init__(
        self,
        model: nn.Module | None = None,
        **options: Unpack[PPOOptions],
    ) -> None:
        config = PPOConfig(**options)
        super().__init__(
            model,
            model_factory=config.model_factory,
            initialization=config,
            execution=config.execution,
            seed=config.seed,
        )
        config.validate()
        self._configure(config)
        self._configure_normalizers(config)
        self.total_transitions: int | None = None
        self.processed_transitions = 0

    def _configure_normalizers(self, config: PPOConfig) -> None:
        self.observation_normalizer = _ObservationNormalizer(
            NormalizerConfig(config.normalize_observations, config.observation_clip)
        )
        self.reward_normalizer = _RewardNormalizer(
            NormalizerConfig(config.normalize_rewards, config.reward_clip)
        )

    def _configure(self, config: PPOConfig) -> None:
        self.learning_rate = config.learning_rate
        self.clip_epsilon = config.clip_epsilon
        self.value_clip_epsilon = config.value_clip_epsilon
        self.gae_lambda = config.gae_lambda
        self.entropy_coefficient = config.entropy_coefficient
        self.value_coefficient = config.value_coefficient
        self.max_gradient_norm = config.max_gradient_norm
        self.update_epochs = config.update_epochs
        self.minibatch_size = config.minibatch_size
        self.target_kl = config.target_kl

    def setup(self, context: Mapping[str, Any]) -> None:
        total_transitions = context.get("total_transitions")
        self.total_transitions = int(total_transitions) if total_transitions is not None else None
        pipeline = context.get("feature_pipeline")
        self._observation_example = None
        if (
            pipeline is not None
            and self.observation_normalizer.enabled
            and callable(getattr(pipeline, "synthetic_observation", None))
        ):
            # Keep synthetic history out of the live pipeline. This also checks
            # legacy statistics against the current feature schema on restore.
            probe = deepcopy(pipeline)
            self._observation_example = probe.transform_observation(probe.synthetic_observation())
        super().setup(context)

    def _setup_model(self) -> None:
        assert self.model is not None
        if not all(hasattr(self.model, name) for name in ("actor", "value")):
            raise TypeError("PPO model must expose actor and value modules")
        required = ("sample_with_latent", "evaluate_latent_actions")
        if not all(callable(getattr(self.model.actor, name, None)) for name in required):
            raise TypeError(
                "PPO actor must expose sample_with_latent() and evaluate_latent_actions()"
            )
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, eps=1e-5)

    def update(self, batch: TrainingBatch) -> Mapping[str, float]:
        with self._optimization_cycle():
            return self._update(self._batch(batch))

    def _update(self, batch: TrainingBatch) -> Mapping[str, float]:
        previous_lr = self._current_learning_rate()
        self._anneal_learning_rate()
        try:
            metrics, transition_count = PPOUpdater(self).update(batch)
        except BaseException:
            for group in self.optimizer.param_groups:
                group["lr"] = previous_lr
            raise
        self.processed_transitions += transition_count
        return {**metrics, "state/learning_rate": self._current_learning_rate()}

    def policy(self) -> _PpoPolicy:
        self._require_complete_cycle()
        assert self.model is not None
        return _PpoPolicy(
            self.model,
            self.device,
            self.observation_normalizer,
        )

    def reset_environment_state(self) -> None:
        self.reward_normalizer.discounted_returns = None

    def state_dict(self) -> Mapping[str, Any]:
        self._require_complete_cycle()
        assert self.model is not None
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "observation_normalizer": self.observation_normalizer.state_dict(),
            "reward_normalizer": self.reward_normalizer.state_dict(),
            "processed_transitions": self.processed_transitions,
            "scaler": self._scaler_state(),
            "rng": self._rng_state(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        assert self.model is not None
        # Check both normalizers before replacing any live training state.
        observation = deepcopy(self.observation_normalizer)
        reward = deepcopy(self.reward_normalizer)
        processed = checkpoint_count(state["processed_transitions"], "PPO processed_transitions")
        observation.load_state_dict(state["observation_normalizer"], trained=processed > 0)
        if self._observation_example is not None:
            observation.normalize(self._observation_example, sample_dimensions=0)
        reward.load_state_dict(state["reward_normalizer"])
        model_state = state["model"]
        validate_action_bounds(self.model.actor, model_state)

        # PyTorch may copy some weights before rejecting a state dict. Only a
        # complete restore can make the model and optimizer consistent again.
        self._incomplete_cycle = True
        self.model.load_state_dict(model_state)
        self.optimizer.load_state_dict(deepcopy(state["optimizer"]))
        self.observation_normalizer = observation
        self.reward_normalizer = reward
        self.processed_transitions = processed
        self._restore_scaler(state["scaler"])
        self._restore_rng(state["rng"])
        self._incomplete_cycle = False

    def _anneal_learning_rate(self) -> None:
        if self.total_transitions is None:
            return
        fraction = 1.0 - min(1.0, self.processed_transitions / self.total_transitions)
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate * fraction

    def _current_learning_rate(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])
