"""Target transforms shared by discrete value representations."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from trackmaniarl.algorithms._torch import masked_bootstrap_target

_VALUE_RESCALING_EPSILON = 1e-3


@dataclass(frozen=True, slots=True)
class BootstrapInputs:
    rewards: torch.Tensor
    discounts: torch.Tensor
    target_values: torch.Tensor
    rescale: bool


def rescale_value(value: torch.Tensor) -> torch.Tensor:
    # Rationalize both roots so tiny TD signals retain their sign in float32.
    return value / ((1.0 + value.abs()).sqrt() + 1.0) + _VALUE_RESCALING_EPSILON * value


def inverse_rescale_value(value: torch.Tensor) -> torch.Tensor:
    epsilon = _VALUE_RESCALING_EPSILON
    base = 1.0 + 2.0 * epsilon
    root = (base**2 + 4.0 * epsilon * value.abs()).sqrt()
    signed = 2.0 * value / (base + root)
    return signed * (signed.abs() + 2.0)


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
