"""State-conditioned action support from complete online reference episodes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from benchmarks.tmrl_test_track.policy import (
    TrackBenchmarkPolicy,
    reference_episodes,
    replay_columns,
)
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.policies import (
    ActionFilterDecision,
    ActionFilterRequest,
    NearestNeighborActionFilter,
    NeighborFilterConfig,
)
from trackmaniarl.trackmania.actions import build_brake_tap_action_table

_, _ACTION_TABLE = build_brake_tap_action_table()


def neighbor_config(*, majority_only: bool = False) -> NeighborFilterConfig:
    """Find nearby replay states using the feature scales for the TMRL test track."""
    return NeighborFilterConfig(
        action_count=len(_ACTION_TABLE),
        neighbors=15,
        max_squared_distance=9.0,
        majority_only=majority_only,
    )


def reference_features(observation: Mapping[str, Any]) -> torch.Tensor:
    physics = torch.as_tensor(observation["physics"])
    context = torch.as_tensor(observation["context"])
    values = torch.cat((physics[..., [3, 0, 1, 2, 4, 6, 7]], context[..., [0, 4, 5]]), dim=-1)
    scales = values.new_tensor([400, 10, 10, 2, 3, 3, 3, 4, 1, 3])
    return values * scales


def reference_bank(replay: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    episodes = reference_episodes(replay)
    if not episodes:
        raise ValueError("neighbors requires complete online reference laps in checkpoint replay")
    rows = np.concatenate(episodes)
    columns = replay_columns(replay)
    rows = rows[(columns["physics"][rows, 3] >= 0.54) & (columns["physics"][rows, 3] < 0.90)]
    observations = {key: value[rows] for key, value in columns.items()}
    actions = np.asarray(replay["actions"]["arrays"][0][rows]).reshape(-1)
    return reference_features(observations), torch.as_tensor(actions, dtype=torch.long)


def neighbor_mask(
    bank: tuple[torch.Tensor, torch.Tensor], query: torch.Tensor
) -> torch.Tensor | None:
    votes = neighbor_votes(bank, query)
    return None if votes is None else votes > 0


def neighbor_votes(
    bank: tuple[torch.Tensor, torch.Tensor], query: torch.Tensor
) -> torch.Tensor | None:
    features, actions = bank
    return NearestNeighborActionFilter(features, actions, config=neighbor_config()).votes(query)


class NeighborPolicy(TrackBenchmarkPolicy):
    def configure_references(self, replay: Mapping[str, Any]) -> None:
        features, actions = reference_bank(replay)
        self.action_filter = NearestNeighborActionFilter(
            features.to(self.base.device),
            actions.to(self.base.device),
            config=neighbor_config(majority_only=self.experiment.neighbor_vote),
        )

    def act(self, observation: Any, mode: PolicyMode = PolicyMode.EVALUATION) -> int:
        self.query = reference_features(observation).to(self.base.device)
        self.speed = float(observation["physics"][0])
        return super().act(observation, mode)

    def _values(self, features: torch.Tensor, progress: float) -> torch.Tensor:
        values = super()._values(features, progress)
        start = 0.63 if self.experiment.drive_exit else 0.54
        active = start <= progress < 0.90 and self.speed >= 0.15
        decision = self.action_filter.apply(
            values, self.query, request=ActionFilterRequest(enabled=active)
        )
        self._record_decision(decision)
        if not active:
            return decision.values
        changes = self.current.get("neighbor_changes", 0)
        self.current["neighbor_changes"] = changes + int(
            decision.selected_action != decision.proposed_action
        )
        self._record_choice(progress, values, decision.values)
        return decision.values

    def _record_decision(self, decision: ActionFilterDecision) -> None:
        proposed = _ACTION_TABLE[decision.proposed_action]
        selected = _ACTION_TABLE[decision.selected_action]
        record = {
            **decision.log_record(),
            "throttle_delta": float(selected[0] - proposed[0]),
            "brake_mode_changed": bool(selected[1] != proposed[1]),
            "steering_delta": float(selected[2] - proposed[2]),
        }
        self.current.setdefault("action_filter_trace", []).append(record)

    def _record_choice(
        self, progress: float, original: torch.Tensor, selected: torch.Tensor
    ) -> None:
        rows = self.current.setdefault("neighbor_trace", [])
        rows.append(
            [
                progress,
                *self.query.detach().cpu().tolist(),
                int(original.argmax()),
                int(selected.argmax()),
            ]
        )
