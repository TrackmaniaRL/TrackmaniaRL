"""One discrete control decision from a frozen actor snapshot."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any, cast

import torch
from torch import nn

from trackmaniarl.algorithms.discrete_sac.objectives import categorical_statistics
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.pytree import sanitize_finite, tree_collate, tree_to_device


class DiscretePolicy:
    def __init__(self, actor: nn.Module, device: torch.device) -> None:
        self.actor = deepcopy(actor).to(device).eval()
        self.device = device

    def act(self, observation: Any, mode: PolicyMode = PolicyMode.ONLINE) -> Any:
        action, _ = self.act_with_info(observation, mode)
        return action

    def act_with_info(
        self, observation: Any, mode: PolicyMode = PolicyMode.ONLINE
    ) -> tuple[int, Mapping[str, Any]]:
        observation = tree_to_device(tree_collate([sanitize_finite(observation)]), self.device)
        with torch.no_grad():
            actor = cast(Any, self.actor)
            probabilities, log_probabilities = categorical_statistics(actor, observation)
            distribution: Any = torch.distributions.Categorical(probs=probabilities)
            action = (
                probabilities.argmax(dim=-1)
                if mode is PolicyMode.EVALUATION
                else distribution.sample()
            )
            entropy = -(probabilities * log_probabilities).sum(-1).detach().cpu().reshape(-1)
        values = action.detach().cpu().reshape(-1)
        if values.numel() != 1:
            raise ValueError("Discrete policy must produce exactly one action per observation")
        return int(values.item()), {"_trackmaniarl_behavior_entropy": float(entropy.item())}

    def export_state(self) -> Mapping[str, Any]:
        return dict(self.actor.state_dict())

    def load_state(self, state: Mapping[str, Any]) -> None:
        self.actor.load_state_dict(state)
