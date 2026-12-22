"""Correct graph embeddings with recovery signals and an optional incident gate."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import cast

import torch
from torch import nn

from trackmaniarl.trackmania.features.graph.recovery import GRAPH_V5_SHAPES, RECOVERY_V5_DIM
from trackmaniarl.trackmania.models.graph.adapters import TrackGnnSimbaEncoderV4


class TrackGnnSimbaEncoderV5(TrackGnnSimbaEncoderV4):
    """V4 encoder plus an initially inert recovery-state correction."""

    fingerprint_parameters: tuple[str, ...] = (
        *TrackGnnSimbaEncoderV4.fingerprint_parameters,
        "recovery_residual_scale",
    )

    def __init__(
        self,
        context_residual_scale: float = 1.0,
        spatial_residual_scale: float = 1.0,
        recovery_residual_scale: float = 0.02,
    ) -> None:
        super().__init__(context_residual_scale, spatial_residual_scale)
        if not isfinite(recovery_residual_scale) or not 0.0 < recovery_residual_scale <= 1.0:
            raise ValueError("recovery_residual_scale must be finite and in (0, 1]")
        self.recovery_residual_scale = float(recovery_residual_scale)
        self.recovery_adapter = nn.Sequential(
            nn.Linear(RECOVERY_V5_DIM, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, self.output_dim),
        )
        final = cast(nn.Linear, self.recovery_adapter[-1])
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        recovery = observation["recovery"].float()
        if recovery.ndim != 2 or recovery.shape[1] != RECOVERY_V5_DIM:
            raise ValueError(f"recovery observation must have shape (batch, {RECOVERY_V5_DIM})")
        if any(
            observation[name].shape[0] != recovery.shape[0]
            for name in ("track", "physics", "context")
        ):
            raise ValueError("V5 observation batch dimensions must match")
        baseline = super().forward(observation)
        correction = self.recovery_residual_scale * torch.tanh(self.recovery_adapter(recovery))
        return baseline + correction


IncidentGateThresholds = tuple[float, float, float, float]
DEFAULT_INCIDENT_GATE_THRESHOLDS: IncidentGateThresholds = (0.12, 0.25, 0.08, 0.40)


def _ramp(value: torch.Tensor, onset: float, full: float) -> torch.Tensor:
    return torch.clamp((value - onset) / (full - onset), min=0.0, max=1.0)


class IncidentGatedTrackGnnSimbaEncoderV6(TrackGnnSimbaEncoderV5):
    """Apply the recovery residual only after a sustained detected incident."""

    fingerprint_parameters: tuple[str, ...] = (
        *TrackGnnSimbaEncoderV5.fingerprint_parameters,
        "incident_memory_onset",
        "incident_memory_full",
        "retained_deficit_onset",
        "retained_deficit_full",
    )

    def __init__(
        self,
        recovery_residual_scale: float = 0.01,
        incident_gate_thresholds: IncidentGateThresholds = DEFAULT_INCIDENT_GATE_THRESHOLDS,
        **encoder_kwargs: float,
    ) -> None:
        super().__init__(recovery_residual_scale=recovery_residual_scale, **encoder_kwargs)
        self._set_incident_gate_thresholds(incident_gate_thresholds)

    def _set_incident_gate_thresholds(self, thresholds: IncidentGateThresholds) -> None:
        self._validate_thresholds(*thresholds)
        (
            incident_memory_onset,
            incident_memory_full,
            retained_deficit_onset,
            retained_deficit_full,
        ) = thresholds
        self.incident_memory_onset = float(incident_memory_onset)
        self.incident_memory_full = float(incident_memory_full)
        self.retained_deficit_onset = float(retained_deficit_onset)
        self.retained_deficit_full = float(retained_deficit_full)

    @staticmethod
    def _validate_thresholds(*values: float) -> None:
        memory_onset, memory_full, deficit_onset, deficit_full = values
        if not all(isfinite(value) for value in values):
            raise ValueError("incident gate thresholds must be finite")
        if not 0.0 <= memory_onset < memory_full <= 4.0:
            raise ValueError("incident memory thresholds must satisfy 0 <= onset < full <= 4")
        if not 0.0 <= deficit_onset < deficit_full <= 4.0:
            raise ValueError("retained deficit thresholds must satisfy 0 <= onset < full <= 4")

    def incident_gate(self, recovery: torch.Tensor) -> torch.Tensor:
        """Return a conservative agreement gate with shape ``(batch, 1)``."""
        if recovery.ndim != 2 or recovery.shape[1] != RECOVERY_V5_DIM:
            raise ValueError(f"recovery observation must have shape (batch, {RECOVERY_V5_DIM})")
        memory = _ramp(recovery[:, 7], self.incident_memory_onset, self.incident_memory_full)
        retained = _ramp(recovery[:, 6], self.retained_deficit_onset, self.retained_deficit_full)
        return torch.minimum(memory, retained).unsqueeze(-1)

    def forward(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        recovery = observation["recovery"].float()
        gate = self.incident_gate(recovery)
        baseline = TrackGnnSimbaEncoderV4.forward(self, observation)
        correction = self.recovery_residual_scale * torch.tanh(self.recovery_adapter(recovery))
        return baseline + gate * correction


class BatchedIncidentEncoder(IncidentGatedTrackGnnSimbaEncoderV6):
    """Keep V6 computation and parameters, accepting arbitrary leading axes."""

    def forward(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if observation.keys() != GRAPH_V5_SHAPES.keys():
            raise ValueError("V6 requires physics, track, context and recovery")
        leading = observation["physics"].shape[:-1]
        # A [time, batch] leaf among [batch, time] leaves would silently pair
        # observations from different transitions after flattening.
        for key, shape in GRAPH_V5_SHAPES.items():
            if observation[key].shape != (*leading, *shape):
                raise ValueError(f"{key} must have shape {(*leading, *shape)}")
        if len(leading) == 1:
            return super().forward(observation)
        flattened = {
            key: observation[key].reshape(-1, *shape) for key, shape in GRAPH_V5_SHAPES.items()
        }
        return super().forward(flattened).reshape(*leading, self.output_dim)
