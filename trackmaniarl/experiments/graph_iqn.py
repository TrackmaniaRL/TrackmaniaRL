"""Graph policy adaptation and stable component exports for saved configurations."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch.nn import functional as F

from trackmaniarl.algorithms.common.torch import backward_checked
from trackmaniarl.algorithms.value_based import DiscreteValueLearner
from trackmaniarl.models.composite import BatchLayout, CompositeValueModel
from trackmaniarl.models.contracts import ValuePhase
from trackmaniarl.trackmania.features.graph.boundary import BoundaryGraphFeaturePipeline
from trackmaniarl.trackmania.features.graph.context import BoundaryGraphFeaturePipelineV3
from trackmaniarl.trackmania.features.graph.kinematics import BoundaryGraphFeaturePipelineV2
from trackmaniarl.trackmania.features.graph.recovery import BoundaryGraphFeaturePipelineV5
from trackmaniarl.trackmania.models.graph.adapters import (
    OrderedTrackResidualAdapter,
    TrackGnnSimbaEncoderV3,
    TrackGnnSimbaEncoderV4,
)
from trackmaniarl.trackmania.models.graph.encoders import (
    DuelingImplicitQuantileHead,
    TrackArcLengthGnnSimbaEncoder,
    TrackDirectionalGnnSimbaEncoder,
    TrackGnnSimbaEncoder,
    TrackGnnSimbaEncoderV2,
    TrackGtnSimbaEncoder,
)
from trackmaniarl.trackmania.models.graph.recovery import (
    IncidentGatedTrackGnnSimbaEncoderV6,
    TrackGnnSimbaEncoderV5,
)


class AdapterOnlyDiscreteValueLearner(DiscreteValueLearner):
    """Warm-start learner that updates only the V3 context adapter.

    The inherited V2 encoder, temporal core and IQN head remain fixed.  This is
    the first-stage safety gate for a new residual feature branch: no gradient
    can degrade the established source policy except through the adapter.
    """

    def _prepare_model(self) -> None:
        super()._prepare_model()
        assert isinstance(self.model.encoder, TrackGnnSimbaEncoderV3)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        for parameter in self.model.encoder.context_adapter.parameters():
            parameter.requires_grad_(True)


class SpatialAdapterOnlyDiscreteValueLearner(DiscreteValueLearner):
    """Freeze the V3 policy and optimize only the new ordered track branch."""

    def _prepare_model(self) -> None:
        super()._prepare_model()
        assert isinstance(self.model.encoder, TrackGnnSimbaEncoderV4)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        for parameter in self.model.encoder.spatial_adapter.parameters():
            parameter.requires_grad_(True)


class RecoveryTemporalOnlyDiscreteValueLearner(DiscreteValueLearner):
    """Train only V5 recovery features and residual recurrent memory."""

    def _prepare_model(self) -> None:
        super()._prepare_model()
        assert isinstance(self.model.encoder, TrackGnnSimbaEncoderV5)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        for parameter in self.model.encoder.recovery_adapter.parameters():
            parameter.requires_grad_(True)
        for parameter in self.model.temporal.parameters():
            parameter.requires_grad_(True)


def _recovery_metric_values(
    values: torch.Tensor, actions: torch.Tensor, loss: torch.Tensor
) -> Mapping[str, float]:
    accuracy = (values.detach().argmax(dim=-1) == actions).float().mean()
    return {
        "recovery/loss": float(loss.detach().cpu()),
        "recovery/action_accuracy": float(accuracy.cpu()),
    }


class IncidentRecoveryOnlyDiscreteValueLearner(DiscreteValueLearner):
    """Freeze the source policy and optimize only the incident-gated adapter."""

    def _prepare_model(self) -> None:
        super()._prepare_model()
        assert isinstance(self.model.encoder, IncidentGatedTrackGnnSimbaEncoderV6)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        for parameter in self.model.encoder.recovery_adapter.parameters():
            parameter.requires_grad_(True)

    def supervised_recovery_update(
        self,
        observations: Mapping[str, torch.Tensor],
        actions: torch.Tensor,
    ) -> Mapping[str, float]:
        """Imitate post-incident human controls without a TD update."""
        self._validate_supervised_batch(observations, actions)
        prepared = {name: value.to(self.device) for name, value in observations.items()}
        labels = actions.to(device=self.device, dtype=torch.int64)
        self.model.train()
        values, loss = self._supervised_recovery_loss(prepared, labels)
        self._optimize_recovery_loss(loss)
        self.update_count += 1
        return _recovery_metric_values(values, labels, loss)

    def _validate_supervised_batch(
        self, observations: Mapping[str, torch.Tensor], actions: torch.Tensor
    ) -> None:
        assert isinstance(self.model, CompositeValueModel)
        if actions.ndim != 1:
            raise ValueError("supervised recovery actions must have shape (batch,)")
        if not actions.numel():
            raise ValueError("supervised recovery batch must not be empty")
        if any(value.shape[0] != len(actions) for value in observations.values()):
            raise ValueError("supervised recovery observation batch dimensions must match")
        if torch.any(actions < 0) or torch.any(actions >= self.model.action_count):
            raise ValueError("supervised recovery action is outside the model action space")

    def _supervised_recovery_loss(
        self, observations: Mapping[str, torch.Tensor], actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self.autocast():
            values = self._supervised_recovery_values(observations)
            loss = F.cross_entropy(values, actions)
        if not torch.isfinite(loss):
            raise FloatingPointError("supervised recovery loss is non-finite")
        return values, loss

    @torch.no_grad()
    def supervised_recovery_metrics(
        self,
        observations: Mapping[str, torch.Tensor],
        actions: torch.Tensor,
    ) -> Mapping[str, float]:
        """Measure deterministic imitation loss for an episode-held-out batch."""

        prepared = {name: value.to(self.device) for name, value in observations.items()}
        labels = actions.to(device=self.device, dtype=torch.int64)
        self.model.eval()
        with self.autocast():
            values = self._supervised_recovery_values(prepared)
            loss = F.cross_entropy(values, labels)
        return _recovery_metric_values(values, labels, loss)

    @torch.no_grad()
    def supervised_recovery_predictions(
        self, observations: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        """Return deterministic action IDs for recovery-dataset diagnostics."""

        prepared = {name: value.to(self.device) for name, value in observations.items()}
        self.model.eval()
        with self.autocast():
            values = self._supervised_recovery_values(prepared)
        return values.argmax(dim=-1).detach().cpu()

    def _supervised_recovery_values(self, observations: Mapping[str, torch.Tensor]) -> torch.Tensor:
        sequence = self.model.encode_sequence(observations, BatchLayout.FRAMES, burn_in=0)
        features = sequence[:, 0]
        support = self.model.support(features, ValuePhase.EVALUATE)
        return self._masked(self.model.expected_all_actions(features, support, self.neutral_risk))

    def _optimize_recovery_loss(self, loss: torch.Tensor) -> None:
        if self.scaler is None:
            raise RuntimeError("learner setup() must be called before recovery fine-tuning")
        backward_checked(self.scaler, (loss, self.optimizer))
        trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        torch.nn.utils.clip_grad_norm_(trainable, self.gradient_clip_norm, error_if_nonfinite=True)
        self.scaler.step(self.optimizer)
        self.scaler.update()

    def finish_supervised_recovery(self) -> None:
        """Publish the adapted online weights as an exact evaluation target."""

        self.target_model.load_state_dict(self.model.state_dict(), strict=True)
        self.model.eval()


__all__ = [
    "AdapterOnlyDiscreteValueLearner",
    "BoundaryGraphFeaturePipeline",
    "BoundaryGraphFeaturePipelineV2",
    "BoundaryGraphFeaturePipelineV3",
    "BoundaryGraphFeaturePipelineV5",
    "DuelingImplicitQuantileHead",
    "IncidentGatedTrackGnnSimbaEncoderV6",
    "IncidentRecoveryOnlyDiscreteValueLearner",
    "OrderedTrackResidualAdapter",
    "RecoveryTemporalOnlyDiscreteValueLearner",
    "SpatialAdapterOnlyDiscreteValueLearner",
    "TrackArcLengthGnnSimbaEncoder",
    "TrackDirectionalGnnSimbaEncoder",
    "TrackGnnSimbaEncoder",
    "TrackGnnSimbaEncoderV2",
    "TrackGnnSimbaEncoderV3",
    "TrackGnnSimbaEncoderV4",
    "TrackGnnSimbaEncoderV5",
    "TrackGtnSimbaEncoder",
]
