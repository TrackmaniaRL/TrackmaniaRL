"""Encode road geometry and physics for graph value models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

from trackmaniarl.models.backbones import SimbaV2Backbone
from trackmaniarl.models.contracts import ValueRepresentation, ValueSupport
from trackmaniarl.models.track_graphs import (
    ArcLengthTrackNeighborGraph,
    DirectionalTrackNeighborGraph,
    TrackGraphTransformer,
    TrackNeighborGraph,
)
from trackmaniarl.trackmania.features.graph.boundary import mask_control_labels
from trackmaniarl.trackmania.features.graph.kinematics import TRACK_SCALE_M


def _graph_observation(
    observation: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    track = observation["track"].float()
    physics = observation["physics"].float()
    if track.ndim != 3 or track.shape[1:] != (3, 88):
        raise ValueError("track observation must have shape (batch, 3, 88)")
    if physics.shape != (track.shape[0], 60):
        raise ValueError("physics observation must have shape (batch, 60)")
    return track, mask_control_labels(physics)


class TrackGnnSimbaEncoder(nn.Module):
    """Neighbor GNN and physics encoder followed by a SimbaV2 backbone."""

    output_dim = 192

    def __init__(self) -> None:
        super().__init__()
        self.track_conv = nn.Sequential(
            TrackNeighborGraph(), nn.Linear(128, 192), nn.LayerNorm(192), nn.SiLU()
        )
        self.physics_proj = nn.Sequential(nn.Linear(60, 192), nn.LayerNorm(192), nn.SiLU())
        self.layernorm_joint = nn.LayerNorm(384)
        self.backbone = SimbaV2Backbone(384, 192, block_count=4, expansion=4)

    def forward(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        track, physics = _graph_observation(observation)
        joint = torch.cat((self.track_conv(track), self.physics_proj(physics)), dim=-1)
        return cast(torch.Tensor, self.backbone(self.layernorm_joint(joint)))


class TrackArcLengthGnnSimbaEncoder(nn.Module):
    """Order-aware neighbor GNN and physics encoder with a SimbaV2 backbone."""

    output_dim = 192

    def __init__(self) -> None:
        super().__init__()
        self.track_encoder = nn.Sequential(
            ArcLengthTrackNeighborGraph(),
            nn.Linear(128, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.physics_projection = nn.Sequential(nn.Linear(60, 192), nn.LayerNorm(192), nn.SiLU())
        self.joint_norm = nn.LayerNorm(384)
        self.backbone = SimbaV2Backbone(384, 192, block_count=4, expansion=4)

    def forward(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        track, physics = _graph_observation(observation)
        joint = torch.cat((self.track_encoder(track), self.physics_projection(physics)), dim=-1)
        return cast(torch.Tensor, self.backbone(self.joint_norm(joint)))


class TrackDirectionalGnnSimbaEncoder(nn.Module):
    """Directional neighbor GNN and physics encoder with a SimbaV2 backbone."""

    output_dim = 192

    def __init__(self) -> None:
        super().__init__()
        self.track_encoder = nn.Sequential(
            DirectionalTrackNeighborGraph(),
            nn.Linear(128, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.physics_projection = nn.Sequential(nn.Linear(60, 192), nn.LayerNorm(192), nn.SiLU())
        self.joint_norm = nn.LayerNorm(384)
        self.backbone = SimbaV2Backbone(384, 192, block_count=4, expansion=4)

    def forward(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        track, physics = _graph_observation(observation)
        joint = torch.cat((self.track_encoder(track), self.physics_projection(physics)), dim=-1)
        return cast(torch.Tensor, self.backbone(self.joint_norm(joint)))


class TrackGtnSimbaEncoder(nn.Module):
    """Graph-transformer and physics encoder followed by a SimbaV2 backbone."""

    output_dim = 192

    def __init__(self) -> None:
        super().__init__()
        self.track_encoder = nn.Sequential(
            TrackGraphTransformer(), nn.Linear(128, 192), nn.LayerNorm(192), nn.SiLU()
        )
        self.physics_projection = nn.Sequential(nn.Linear(60, 192), nn.LayerNorm(192), nn.SiLU())
        self.joint_norm = nn.LayerNorm(384)
        self.backbone = SimbaV2Backbone(384, 192, block_count=4, expansion=4)

    def forward(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        track, physics = _graph_observation(observation)
        joint = torch.cat((self.track_encoder(track), self.physics_projection(physics)), dim=-1)
        return cast(torch.Tensor, self.backbone(self.joint_norm(joint)))


class DuelingImplicitQuantileHead(nn.Module):
    representation = ValueRepresentation.IMPLICIT_QUANTILE
    feature_dim = 192
    action_count = 78

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("i_pi", torch.arange(1, 65, dtype=torch.float32) * torch.pi)
        self.quantile_linear = nn.Linear(64, 192)
        self.value_stream = nn.Sequential(nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 1))
        self.advantage_stream = nn.Sequential(nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 78))

    def evaluate_all(self, features: torch.Tensor, support: ValueSupport) -> torch.Tensor:
        combined = self._combined(features, support.points)
        value = self.value_stream(combined)
        advantage = self.advantage_stream(combined)
        return cast(torch.Tensor, value + advantage - advantage.mean(dim=-1, keepdim=True))

    def evaluate_actions(
        self, features: torch.Tensor, support: ValueSupport, actions: torch.Tensor
    ) -> torch.Tensor:
        combined = self._combined(features, support.points)
        value = self.value_stream(combined).squeeze(-1)
        selected, mean_advantage = self._advantage_statistics(combined, actions)
        return cast(torch.Tensor, value + selected - mean_advantage)

    def _advantage_statistics(
        self, combined: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = cast(nn.SiLU, self.advantage_stream[1])(
            cast(nn.Linear, self.advantage_stream[0])(combined)
        )
        output_layer = cast(nn.Linear, self.advantage_stream[2])
        selected_weight = output_layer.weight[actions].unsqueeze(-2)
        if output_layer.bias is None:
            raise RuntimeError("dueling advantage output requires a bias")
        selected_bias = output_layer.bias[actions].unsqueeze(-1)
        selected = (hidden * selected_weight).sum(dim=-1) + selected_bias
        mean_advantage = F.linear(
            hidden,
            output_layer.weight.mean(dim=0).unsqueeze(0),
            output_layer.bias.mean().reshape(1),
        )
        return selected, mean_advantage.squeeze(-1)

    def _combined(self, features: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        if points.shape[:-1] != features.shape[:-1]:
            raise ValueError("quantile support must share feature leading dimensions")
        cosine = torch.cos(points.unsqueeze(-1) * cast(torch.Tensor, self.i_pi))
        return features.unsqueeze(-2) * F.relu(self.quantile_linear(cosine))


class TrackGnnSimbaEncoderV2(nn.Module):
    """Neighbour GNN + physics MLP -> SimbaV2, without control masking or joint LayerNorm."""

    output_dim = 192

    def __init__(self) -> None:
        super().__init__()
        self.track_conv = nn.Sequential(
            TrackNeighborGraph(), nn.Linear(128, 192), nn.LayerNorm(192), nn.SiLU()
        )
        self.physics_proj = nn.Sequential(nn.Linear(60, 192), nn.LayerNorm(192), nn.SiLU())
        self.backbone = SimbaV2Backbone(384, 192, block_count=4, expansion=4)

    def forward(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        track = observation["track"].float()
        physics = observation["physics"].float()
        if track.ndim != 3 or track.shape[1:] != (3, 88):
            raise ValueError("track observation must have shape (batch, 3, 88)")
        if physics.shape != (track.shape[0], 60):
            raise ValueError("physics observation must have shape (batch, 60)")
        joint = torch.cat(
            (self.track_conv(track / TRACK_SCALE_M), self.physics_proj(physics)), dim=-1
        )
        return cast(torch.Tensor, self.backbone(joint))
