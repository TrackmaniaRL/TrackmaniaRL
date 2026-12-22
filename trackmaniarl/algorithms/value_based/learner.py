"""Unified scalar, QR-DQN, IQN and FQF discrete value learner."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any, Unpack

import torch

from trackmaniarl.algorithms.common.optimization import AdaptiveGradientClipper
from trackmaniarl.algorithms.common.torch import TorchLearnerBase, polyak_update
from trackmaniarl.algorithms.value_based import checkpoints
from trackmaniarl.algorithms.value_based.batches import validate_actions
from trackmaniarl.algorithms.value_based.config import (
    DiscreteValueConfig,
    DiscreteValueOptions,
    configured,
)
from trackmaniarl.algorithms.value_based.diagnostics import PriorityInputs, ValueEstimates
from trackmaniarl.algorithms.value_based.optimization import GradientStep, ValueOptimizers
from trackmaniarl.algorithms.value_based.policy import (
    DiscreteValuePolicy,
    DiscreteValuePolicyConfig,
    masked_action_values,
)
from trackmaniarl.algorithms.value_based.updater import ValueUpdater
from trackmaniarl.core.checkpoints.schema import CHECKPOINT_SCHEMA_VERSION
from trackmaniarl.core.contracts import ModelContract
from trackmaniarl.core.data import PriorityUpdate, TrainingBatch
from trackmaniarl.models.backbones import project_hyperspherical_weights
from trackmaniarl.models.composite import CompositeValueModel
from trackmaniarl.models.contracts import AuxiliaryLoss, RiskDistortion, RiskSpec


class DiscreteValueLearner(TorchLearnerBase):
    runtime_parameters = TorchLearnerBase.runtime_parameters | {"base_dir"}
    checkpoint_progress = ("updates", "training", "update_count")
    accepted_model_contracts = frozenset({ModelContract.DISCRETE_VALUE})

    def __init__(
        self,
        model: CompositeValueModel | None = None,
        *,
        warm_start_metadata: Mapping[str, Any] | None = None,
        **options: Unpack[DiscreteValueOptions],
    ) -> None:
        config = DiscreteValueConfig(**options)
        super().__init__(
            model, model_factory=config.model_factory, execution=config.execution, seed=config.seed
        )
        config.validate()
        self._configure_training(config)
        self._configure_policy(config)
        self._configure_components(config)
        self.warm_start_metadata = warm_start_metadata
        self._configure_warm_start(config)
        self._offline_warm_start_requires_grad: (
            tuple[tuple[torch.nn.Parameter, bool], ...] | None
        ) = None
        self.update_count = 0

    def _configure_training(self, config: DiscreteValueConfig) -> None:
        self.learning_rate = config.learning_rate
        self.fraction_learning_rate = config.fraction_learning_rate
        self.target_update_interval = config.target_update_interval
        self.target_tau = config.target_tau
        self.diagnostics_interval_updates = config.diagnostics_interval_updates
        self.gradient_clip_norm = config.gradient_clip_norm
        self.fraction_gradient_clip_norm = config.fraction_gradient_clip_norm
        self.burn_in = config.burn_in
        self.value_rescaling = config.value_rescaling

    def _configure_policy(self, config: DiscreteValueConfig) -> None:
        self.exploration_epsilon = config.exploration_epsilon
        self.policy_action_ids = config.policy_action_ids
        self.online_risk = RiskSpec(
            RiskDistortion(config.online_quantile_distortion),
            config.upper_cvar_alpha,
            value_rescaling=config.value_rescaling,
        )
        self.evaluation_risk = RiskSpec(
            RiskDistortion(config.evaluation_quantile_distortion),
            config.upper_cvar_alpha,
            value_rescaling=config.value_rescaling,
        )
        self.neutral_risk = RiskSpec(value_rescaling=config.value_rescaling)

    def _configure_components(self, config: DiscreteValueConfig) -> None:
        configured_clipper = configured(config.adaptive_gradient_clipper)
        if configured_clipper is not None and not isinstance(
            configured_clipper, AdaptiveGradientClipper
        ):
            raise TypeError("adaptive_gradient_clipper must be an AdaptiveGradientClipper")
        self.adaptive_gradient_clipper = configured_clipper
        self.objectives = tuple(configured(value) for value in config.objectives)
        self.action_selector = configured(config.action_selector)

    def _configure_warm_start(self, config: DiscreteValueConfig) -> None:
        initialization = (
            None
            if config.model_initialization_checkpoint is None
            else (Path(config.base_dir) / config.model_initialization_checkpoint).resolve()
        )
        self.model_initialization_checkpoint = initialization
        self.warm_start_submodules = tuple(config.warm_start_submodules)
        self.warm_start_action_prior = config.warm_start_action_prior
        self.warm_start_required_tensors = config.warm_start_required_tensors
        self.freeze_warm_start_during_offline_pretraining = (
            config.freeze_warm_start_during_offline_pretraining
        )

    def _setup_model(self) -> None:
        self._validate_model()
        assert isinstance(self.model, CompositeValueModel)
        self._prepare_model()
        self.target_model = deepcopy(self.model).to(self.device).eval()
        for parameter in self.target_model.parameters():
            parameter.requires_grad_(False)
        self._setup_optimizers()

    def _validate_model(self) -> None:
        if not isinstance(self.model, CompositeValueModel):
            raise TypeError("DiscreteValueLearner requires CompositeValueModel")
        if (
            self.policy_action_ids is not None
            and max(self.policy_action_ids) >= self.model.action_count
        ):
            raise ValueError("policy_action_ids must be below the model action_count")

    def _prepare_model(self) -> None:
        assert isinstance(self.model, CompositeValueModel)
        resolver = getattr(self.model.temporal, "resolve_backend", None)
        if callable(resolver):
            resolver(self.device)
        if self.adaptive_gradient_clipper is not None:
            self.adaptive_gradient_clipper.to(self.device)
        if self.model_initialization_checkpoint is not None and not self._restoring_checkpoint:
            from trackmaniarl.models.loading import WarmStartOptions, warm_start_composite_model

            options = WarmStartOptions(
                submodules=self.warm_start_submodules,
                required_tensors=self.warm_start_required_tensors,
                metadata=self.warm_start_metadata,
                action_prior=self.warm_start_action_prior,
            )
            report = warm_start_composite_model(
                self.model, self.model_initialization_checkpoint, options
            )
            if self.run_dir is not None:
                report.record(self.run_dir)

    def _setup_optimizers(self) -> None:
        assert isinstance(self.model, CompositeValueModel)
        auxiliary = self.model.auxiliary_parameters()
        auxiliary_ids = {id(parameter) for parameter in auxiliary}
        main_parameters = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad and id(parameter) not in auxiliary_ids
        ]
        self.optimizer = torch.optim.Adam(main_parameters, lr=self.learning_rate)
        self.fraction_optimizer = (
            torch.optim.Adam(auxiliary, lr=self.fraction_learning_rate) if auxiliary else None
        )

    def prepare_batch(self, batch: TrainingBatch) -> TrainingBatch:
        if self._transfer_stream is not None:
            validate_actions(batch.actions, self.model.action_count)
        return super().prepare_batch(batch)

    def update(self, batch: TrainingBatch) -> tuple[Mapping[str, float], PriorityUpdate]:
        return ValueUpdater(self).update(batch)

    @property
    def _optimizers(self) -> ValueOptimizers:
        return ValueOptimizers(
            self.optimizer,
            self.fraction_optimizer,
            self.gradient_clip_norm,
            self.fraction_gradient_clip_norm,
            self.adaptive_gradient_clipper,
        )

    def optimize_values(self, loss: torch.Tensor, fraction: AuxiliaryLoss | None) -> GradientStep:
        assert self.scaler is not None
        gradients = self._optimizers.backward(self.scaler, loss, fraction)
        self._step_optimizer(self.optimizer)
        project_hyperspherical_weights(self.model)
        if self.fraction_optimizer is not None:
            self._step_optimizer(self.fraction_optimizer)
        self.scaler.update()
        return gradients

    def advance_target(self) -> bool:
        self.update_count += 1
        if self.target_tau:
            polyak_update(self.model, self.target_model, self.target_tau)
            return True
        if self.update_count % self.target_update_interval:
            return False
        self._sync_target()
        return True

    def _sync_target(self) -> None:
        self.target_model.load_state_dict(self.model.state_dict(), strict=True)

    def estimates(self, inputs: PriorityInputs) -> ValueEstimates:
        return inputs.estimates(self.model.strategy, self.target_model.strategy, self.neutral_risk)

    def _priorities(self, inputs: PriorityInputs) -> list[float]:
        return self.estimates(inputs).priorities()

    def _masked(self, values: torch.Tensor) -> torch.Tensor:
        return masked_action_values(values, self.policy_action_ids)

    def policy(self) -> DiscreteValuePolicy:
        self._require_complete_cycle()
        assert isinstance(self.model, CompositeValueModel)
        config = DiscreteValuePolicyConfig(
            self.exploration_epsilon,
            self.policy_action_ids,
            self.online_risk,
            self.evaluation_risk,
            self.action_selector,
        )
        return DiscreteValuePolicy(self.model, self.device, config)

    def begin_offline_pretraining(self) -> None:
        if (
            not self.freeze_warm_start_during_offline_pretraining
            or self.model_initialization_checkpoint is None
            or self._offline_warm_start_requires_grad is not None
        ):
            return
        assert isinstance(self.model, CompositeValueModel)
        modules = torch.nn.ModuleList(
            getattr(self.model, name) for name in self.warm_start_submodules
        )
        self._offline_warm_start_requires_grad = tuple(
            (parameter, parameter.requires_grad) for parameter in modules.parameters()
        )
        modules.requires_grad_(False)

    def end_offline_pretraining(self) -> None:
        if self._offline_warm_start_requires_grad is not None:
            for parameter, requires_grad in self._offline_warm_start_requires_grad:
                parameter.requires_grad_(requires_grad)
            self._offline_warm_start_requires_grad = None
        self._sync_target()

    def execution_manifest(self) -> Mapping[str, object]:
        manifest = dict(super().execution_manifest())
        manifest["value_rescaling"] = self.value_rescaling
        if isinstance(self.model, CompositeValueModel):
            manifest["value_model"] = self.model.execution_manifest()
        return manifest

    def state_dict(self) -> Mapping[str, Any]:
        self._require_complete_cycle()
        assert isinstance(self.model, CompositeValueModel)
        return {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "architecture_fingerprint": self.model.architecture_fingerprint(),
            "online": checkpoints.module_state(self.model),
            "target": checkpoints.module_state(self.target_model),
            "optimizers": self._optimizers.state_dict(),
            "objectives": checkpoints.objective_state(self.objectives),
            "training": self._training_state(),
            "runtime": {**self.model.execution_manifest(), "value_rescaling": self.value_rescaling},
        }

    def _training_state(self) -> Mapping[str, Any]:
        clipper = self.adaptive_gradient_clipper
        return {
            "update_count": self.update_count,
            "scaler": self._scaler_state(),
            "rng": self._rng_state(),
            "schedules": {
                "adaptive_gradient_clipper": clipper.state_dict() if clipper is not None else None
            },
        }

    def state_dict_for_policy(self, policy_state: Mapping[str, Any]) -> Mapping[str, Any]:
        return checkpoints.state_dict_for_policy(self.model, self.state_dict(), policy_state)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        count = checkpoints.validate_training_state(
            self.model, state, value_rescaling=self.value_rescaling
        )
        self._incomplete_cycle = True
        checkpoints.load_modules(self.model, state["online"])
        checkpoints.load_modules(self.target_model, state["target"])
        self._optimizers.load_state_dict(state["optimizers"])
        self.update_count = count
        training = state["training"]
        self._restore_scaler(training["scaler"])
        self._restore_rng(training["rng"])
        checkpoints.restore_clipper(self.adaptive_gradient_clipper, training)
        checkpoints.load_objective_state(self.objectives, state["objectives"])
        self._incomplete_cycle = False

    def load_policy_state_dict(self, state: Mapping[str, Any]) -> None:
        self._require_complete_cycle()
        checkpoints.validate_policy_state(self.model, state, value_rescaling=self.value_rescaling)
        self._incomplete_cycle = True
        checkpoints.load_modules(self.model, state["online"])
        self._sync_target()
        self._incomplete_cycle = False
