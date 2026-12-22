"""Inference policy for composed discrete value models."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import Any, cast

import torch

from trackmaniarl.core.contracts import ActionSelectionRequest, PolicyMode
from trackmaniarl.core.pytree import PyTree, sanitize_finite, tree_map, tree_to_device
from trackmaniarl.models.composite import CompositeValueModel
from trackmaniarl.models.contracts import RiskSpec, ValuePhase


@dataclass(frozen=True, slots=True)
class DiscreteValuePolicyConfig:
    exploration_epsilon: float
    policy_action_ids: tuple[int, ...] | None
    online_risk: RiskSpec
    evaluation_risk: RiskSpec
    action_selector: Any | None = None


class DiscreteValuePolicy:
    last_exploration_kind: str | None

    def __init__(
        self, model: CompositeValueModel, device: torch.device, config: DiscreteValuePolicyConfig
    ) -> None:
        self.model = deepcopy(model).to(device).eval()
        self.device = device
        self.exploration_epsilon = config.exploration_epsilon
        self.policy_action_ids = config.policy_action_ids
        self.online_risk = config.online_risk
        self.evaluation_risk = config.evaluation_risk
        # A selector may hold an exploratory choice across steps. Each snapshot
        # owns its episode state, even if the user passed a live selector.
        self.action_selector = deepcopy(config.action_selector)
        self._state: PyTree
        self.reset_episode()
        self.last_q_margin: float | None = None
        self.last_q_max: float | None = None

    def act(self, observation: Any, mode: PolicyMode = PolicyMode.ONLINE) -> int:
        batched = self._prepare_observation(observation)
        with torch.no_grad():
            features, self._state = self.model.policy_step(batched, self._state)
            q_values = self._q_values(features, mode)
            action = self._select_action(q_values, mode)
        return int(action.item())

    def _prepare_observation(self, observation: Any) -> PyTree:
        prepared = tree_to_device(sanitize_finite(observation), self.device)
        return cast(
            PyTree,
            tree_map(
                lambda leaf: leaf.unsqueeze(0) if isinstance(leaf, torch.Tensor) else leaf,
                prepared,
            ),
        )

    def _q_values(self, features: torch.Tensor, mode: PolicyMode) -> torch.Tensor:
        support = self.model.support(features, ValuePhase.EVALUATE)
        risk = self.evaluation_risk if mode is PolicyMode.EVALUATION else self.online_risk
        return self._mask(self.model.expected_all_actions(features, support, risk))

    def _select_action(self, q_values: torch.Tensor, mode: PolicyMode) -> torch.Tensor:
        action = q_values.argmax(dim=-1)
        self._record_gap(q_values)
        if self.action_selector is not None:
            selected = cast(
                torch.Tensor,
                self.action_selector.select(
                    q_values,
                    action,
                    ActionSelectionRequest(mode, self.exploration_epsilon),
                ),
            )
            self.last_exploration_kind = getattr(
                self.action_selector, "last_exploration_kind", None
            )
            return selected
        if mode is PolicyMode.ONLINE and self._explores():
            self.last_exploration_kind = "global"
            return self._random_action()
        self.last_exploration_kind = "greedy"
        return action

    def _explores(self) -> bool:
        return bool(
            self.exploration_epsilon
            and torch.rand((), device=self.device) < self.exploration_epsilon
        )

    def export_state(self) -> Mapping[str, Any]:
        return dict(self.model.state_dict())

    def load_state(self, state: Mapping[str, Any]) -> None:
        self.model.load_state_dict(state, strict=True)

    def set_exploration_epsilon(self, epsilon: float) -> None:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("exploration epsilon must be between zero and one")
        self.exploration_epsilon = epsilon

    def reset_episode(self) -> None:
        self.last_exploration_kind = None
        self._state = self.model.initial_policy_state(1, self.device)
        reset_selector = getattr(self.action_selector, "reset_episode", None)
        if callable(reset_selector):
            reset_selector()

    def _mask(self, values: torch.Tensor) -> torch.Tensor:
        return masked_action_values(values, self.policy_action_ids)

    def _random_action(self) -> torch.Tensor:
        if self.policy_action_ids is None:
            return torch.randint(self.model.action_count, (1,), device=self.device)
        choices = torch.tensor(self.policy_action_ids, device=self.device)
        index = torch.randint(len(choices), (1,), device=self.device)
        return choices[index]

    def _record_gap(self, values: torch.Tensor) -> None:
        ranked = values[0].topk(min(2, values.shape[-1])).values.tolist()
        best = float(ranked[0])
        self.last_q_max = best if isfinite(best) else None
        # Masked actions have value -inf; a single available action has no
        # runner-up, so its margin is undefined rather than infinite.
        if len(ranked) < 2 or not all(isfinite(float(value)) for value in ranked):
            self.last_q_margin = None
        else:
            self.last_q_margin = best - float(ranked[1])


def action_mask(values: torch.Tensor, action_ids: tuple[int, ...] | None) -> torch.Tensor | None:
    if action_ids is None:
        return None
    mask = torch.zeros(values.shape[-1], dtype=torch.bool, device=values.device)
    mask[list(action_ids)] = True
    return mask


def masked_action_values(values: torch.Tensor, action_ids: tuple[int, ...] | None) -> torch.Tensor:
    mask = action_mask(values, action_ids)
    return values if mask is None else values.masked_fill(~mask, -torch.inf)
