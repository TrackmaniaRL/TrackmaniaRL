from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any

import torch

from trackmaniarl.algorithms.common.torch import weighted_mean
from trackmaniarl.algorithms.value_based.batches import (
    FeatureInputs,
    ValueBatchView,
    objective_metadata,
    validate_actions,
)
from trackmaniarl.algorithms.value_based.diagnostics import (
    BatchDiagnostics,
    PriorityInputs,
    ValueEstimates,
    demonstration_diagnostics,
)
from trackmaniarl.algorithms.value_based.features import SequenceEncoder
from trackmaniarl.algorithms.value_based.objectives import ValueObjectiveContext
from trackmaniarl.algorithms.value_based.optimization import GradientStep
from trackmaniarl.algorithms.value_based.policy import action_mask, masked_action_values
from trackmaniarl.algorithms.value_based.targets import BootstrapInputs, bootstrap_target
from trackmaniarl.core.data import PriorityUpdate, TrainingBatch
from trackmaniarl.models.composite import CompositeValueModel
from trackmaniarl.models.contracts import (
    AuxiliaryLoss,
    FractionLossContext,
    ValuePhase,
    ValueStrategy,
    ValueSupport,
)

if TYPE_CHECKING:
    from trackmaniarl.algorithms.value_based.learner import DiscreteValueLearner


@dataclass(frozen=True, slots=True)
class _BatchStep:
    batch: TrainingBatch
    view: ValueBatchView
    positions: list[int]
    valid: torch.Tensor
    actions: torch.Tensor


@dataclass(frozen=True, slots=True)
class _ForwardStep:
    batch: _BatchStep
    features: torch.Tensor
    current_support: ValueSupport
    predictions: torch.Tensor
    target_support: ValueSupport
    targets: torch.Tensor
    rewards: torch.Tensor
    discounts: torch.Tensor


@dataclass(frozen=True, slots=True)
class _LossStep:
    value: torch.Tensor
    objective: torch.Tensor
    total: torch.Tensor
    fraction: AuxiliaryLoss | None
    priority: PriorityInputs


@dataclass(frozen=True, slots=True)
class _MetricStep:
    forward: _ForwardStep
    losses: _LossStep
    gradients: GradientStep
    target_state: tuple[bool, float]


class ValueUpdater:
    def __init__(self, learner: DiscreteValueLearner) -> None:
        self.learner = learner

    def update(self, batch: TrainingBatch) -> tuple[Mapping[str, float], PriorityUpdate]:
        with self.learner._optimization_cycle():
            return self._update(batch)

    def _update(self, batch: TrainingBatch) -> tuple[Mapping[str, float], PriorityUpdate]:
        started = perf_counter()
        prepared = self._batch_step(batch)
        replay_metrics = self._replay_metrics(prepared.batch)
        forward, losses = self._forward_losses(prepared)
        estimates = self.learner.estimates(losses.priority)
        priority_update = PriorityUpdate(
            prepared.view.priority_transition_ids(), estimates.priorities()
        )
        diagnostics = self._diagnostics(forward, estimates)
        gradients = self.learner.optimize_values(losses.total, losses.fraction)
        synced = self.learner.advance_target()
        metric_step = _MetricStep(forward, losses, gradients, (synced, perf_counter() - started))
        metrics = self._metrics(metric_step)
        metrics.update(replay_metrics)
        metrics.update(diagnostics)
        self._optional_metrics(metrics, losses, gradients)
        return metrics, priority_update

    def _forward_losses(self, batch: _BatchStep) -> tuple[_ForwardStep, _LossStep]:
        forward = self._forward_step(batch)
        return forward, self._loss_step(forward)

    def _ragged_successor_count(self, batch: TrainingBatch) -> int | None:
        """Only explicit ragged adapters may validate and select a NEXT subset."""
        return None

    def _batch_step(self, batch: TrainingBatch) -> _BatchStep:
        model = self.learner.model
        assert isinstance(model, CompositeValueModel)
        prefetched = batch.metadata.get("_trackmaniarl_transfer_event") is not None
        if prefetched:
            # Await transfer before an adapter inspects any of the device tensors.
            batch = self.learner._batch(batch)
        ragged_rows = self._ragged_successor_count(batch)
        if not prefetched:
            validate_actions(batch.actions, model.action_count)
            batch = self.learner._batch(batch)
        view = ValueBatchView.from_batch(batch, ragged_rows=ragged_rows)
        if view.time_steps < getattr(model.temporal, "minimum_sequence_length", 1):
            raise ValueError("Recurrent training requires sequence_length >= 2")
        positions = view.training_positions(self.learner.burn_in)
        valid = view.position_masks(positions)
        if not bool(valid.any(dim=1).all()):
            raise ValueError("each sequence must contain an unmasked training position")
        return _BatchStep(
            view.batch,
            view,
            positions,
            valid,
            view.position_actions(positions),
        )

    def _forward_step(self, batch: _BatchStep) -> _ForwardStep:
        learner = self.learner
        assert isinstance(learner.model, CompositeValueModel)
        with learner.autocast():
            encoder = SequenceEncoder(learner.model, learner.target_model, learner.burn_in)
            features, online_next, target_next = encoder.encode(
                FeatureInputs(batch.view, batch.positions)
            )
        # Value heads and bootstrap targets run in float32. Near typical Q values a
        # bfloat16 step (~0.016 at 3) is as large as a few steps of reward, so
        # reduced precision would round the TD signal away and flip greedy actions
        # whose values differ by less than that.
        features, online_next, target_next = (
            features.float(),
            online_next.float(),
            target_next.float(),
        )
        support = learner.model.support(features, ValuePhase.TRAIN)
        predictions = learner.model.distribution_for_actions(
            features, support.detached_points(), batch.actions
        )
        target_support, targets, rewards, discounts = self._targets(batch, online_next, target_next)
        return _ForwardStep(
            batch, features, support, predictions, target_support, targets, rewards, discounts
        )

    def _targets(
        self, batch: _BatchStep, online_next: torch.Tensor, target_next: torch.Tensor
    ) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor]:
        learner = self.learner
        assert isinstance(learner.model, CompositeValueModel)
        with torch.no_grad():
            next_actions = self._next_actions(learner, online_next)
            rewards, discounts = batch.view.returns_and_discounts(batch.positions)
            if learner.fraction_optimizer is not None:
                # FQF also derives the integration masses used for replay priorities
                # from these features. A terminal point mass needs no successor.
                target_next = torch.where(discounts.unsqueeze(-1) == 0, 0.0, target_next)
            target_support = learner.target_model.support(target_next, ValuePhase.TARGET)
            target_values = learner.target_model.distribution_for_actions(
                target_next, target_support, next_actions
            )
            inputs = BootstrapInputs(rewards, discounts, target_values, learner.value_rescaling)
            return target_support, bootstrap_target(inputs), rewards, discounts

    @staticmethod
    def _next_actions(learner: DiscreteValueLearner, online_next: torch.Tensor) -> torch.Tensor:
        support = learner.model.support(online_next, ValuePhase.EVALUATE)
        values = learner.model.expected_all_actions(online_next, support, learner.neutral_risk)
        return masked_action_values(values, learner.policy_action_ids).argmax(dim=-1)

    def _loss_step(self, forward: _ForwardStep) -> _LossStep:
        value_loss = self._value_loss(forward)
        objective_loss = self._objective_loss(forward)
        fraction = self._fraction_loss(forward)
        priority = self._priority_inputs(forward)
        return _LossStep(
            value_loss, objective_loss, value_loss + objective_loss, fraction, priority
        )

    def _value_loss(self, forward: _ForwardStep) -> torch.Tensor:
        learner = self.learner
        batch = forward.batch
        strategy = learner.model.strategy
        extra = (
            {"target_support": forward.target_support}
            if getattr(strategy, "requires_target_support", False)
            else {}
        )
        losses = strategy.regression_loss(
            forward.predictions.float(), forward.targets.float(), forward.current_support, **extra
        )
        per_sample = (losses * batch.valid).sum(dim=1) / batch.valid.sum(dim=1).clamp_min(1)
        importance = self._importance_weights(batch.batch)
        return weighted_mean(per_sample, importance)

    def _objective_loss(self, forward: _ForwardStep) -> torch.Tensor:
        loss = torch.zeros((), device=self.learner.device)
        if not self.learner.objectives:
            return loss
        context = self._objective_context(forward)
        if context is None:
            raise RuntimeError("configured objectives require all-action values")
        for objective in self.learner.objectives:
            value = objective.loss(context)
            if value is not None:
                loss = loss + value
        return loss

    def _objective_context(self, forward: _ForwardStep) -> ValueObjectiveContext | None:
        learner = self.learner
        if not any(objective.requires_all_actions for objective in learner.objectives):
            return None
        batch = forward.batch
        expected = learner.model.expected_all_actions(
            forward.features, forward.current_support.detached(), learner.neutral_risk
        )
        features = FeatureInputs(batch.view, batch.positions)
        return ValueObjectiveContext(
            expected,
            batch.actions,
            batch.valid,
            objective_metadata(features, batch.batch.metadata),
            action_mask(expected, learner.policy_action_ids),
        )

    def _fraction_loss(self, forward: _ForwardStep) -> AuxiliaryLoss | None:
        if self.learner.fraction_optimizer is None:
            return None
        model = self.learner.model
        assert isinstance(model, CompositeValueModel)
        boundaries = model.values_at_internal_boundaries(
            forward.features, forward.current_support, forward.batch.actions
        )
        context = FractionLossContext(
            forward.current_support, boundaries, forward.predictions, forward.batch.valid
        )
        strategy: ValueStrategy = model.strategy
        return strategy.auxiliary_loss(context)

    @staticmethod
    def _importance_weights(batch: TrainingBatch) -> torch.Tensor | None:
        if not isinstance(batch.importance_weights, torch.Tensor):
            return None
        return batch.importance_weights.float().reshape(-1)

    @staticmethod
    def _replay_metrics(batch: TrainingBatch) -> dict[str, float]:
        keys = (
            "replay/demo_sample_fraction",
            "replay/expert_demo_active_fraction",
            "replay/expert_demo_sample_fraction",
            "replay/expert_demo_target_fraction",
        )
        metrics = {}
        for key in keys:
            if key not in batch.metadata:
                continue
            try:
                value = float(batch.metadata[key])
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{key} must be a fraction in [0, 1]") from error
            if not 0 <= value <= 1:
                raise ValueError(f"{key} must be a fraction in [0, 1]")
            metrics[key] = value
        return metrics

    @staticmethod
    def _priority_inputs(forward: _ForwardStep) -> PriorityInputs:
        return PriorityInputs(
            forward.predictions,
            forward.current_support,
            forward.targets,
            forward.target_support,
            forward.batch.valid,
        )

    @torch.no_grad()
    def _diagnostics(self, forward: _ForwardStep, estimates: ValueEstimates) -> dict[str, float]:
        next_update = self.learner.update_count + 1
        if next_update % self.learner.diagnostics_interval_updates:
            return {}
        batch = BatchDiagnostics(forward.rewards, forward.discounts, forward.batch.actions)
        metrics = estimates.metrics()
        metrics.update(batch.metrics(estimates.valid, self.learner.model.action_count))
        context = self._objective_context(forward)
        if context is not None:
            metrics.update(demonstration_diagnostics(context))
        return metrics

    @staticmethod
    def _metrics(step: _MetricStep) -> dict[str, float]:
        synced, elapsed = step.target_state
        return {
            "loss/value": float(step.losses.value.detach().item()),
            "loss/total": float(step.losses.total.detach().item()),
            "loss/objectives": float(step.losses.objective.detach().item()),
            "gradients/norm": float(step.gradients.main.detach().item()),
            "gradients/fraction_norm": float(step.gradients.fraction.detach().item()),
            "debug/trained_positions": float(len(step.forward.batch.positions)),
            "debug/target_synced_fraction": float(synced),
            "timing/update_s": elapsed,
        }

    def _optional_metrics(
        self, metrics: dict[str, float], losses: _LossStep, gradients: GradientStep
    ) -> None:
        if gradients.adaptive is None:
            norm = metrics["gradients/norm"]
            limit = self.learner.gradient_clip_norm
            metrics["debug/gradient_clip_coefficient"] = min(1.0, limit / (norm + 1e-6))
            metrics["debug/gradient_clipped_fraction"] = float(norm > limit)
        if gradients.adaptive is not None:
            metrics.update(
                {
                    "gradients/adaptive_ema_norm": gradients.adaptive.ema_norm,
                    "gradients/adaptive_coefficient": gradients.adaptive.coefficient,
                    "gradients/adaptive_clipped": float(gradients.adaptive.clipped),
                }
            )
        if losses.fraction is not None:
            metrics.update(
                {key: float(value.item()) for key, value in losses.fraction.metrics.items()}
            )
