"""Target transforms shared by discrete value representations."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from trackmaniarl.algorithms.common.torch import masked_bootstrap_target
from trackmaniarl.models.strategies._common import inverse_rescale_value, rescale_value

__all__ = ["BootstrapInputs", "bootstrap_target", "inverse_rescale_value", "rescale_value"]


@dataclass(frozen=True, slots=True)
class BootstrapInputs:
    rewards: torch.Tensor
    discounts: torch.Tensor
    target_values: torch.Tensor
    rescale: bool


def bootstrap_target(inputs: BootstrapInputs) -> torch.Tensor:
    values = inputs.target_values
    # PriorityUpdate already rejects non-finite targets before backward.
    # Avoid a second device synchronization for every value update.
    target = masked_bootstrap_target(
        inputs.rewards.unsqueeze(-1),
        inputs.discounts.unsqueeze(-1),
        inverse_rescale_value(values) if inputs.rescale else values,
    )
    return rescale_value(target) if inputs.rescale else target
