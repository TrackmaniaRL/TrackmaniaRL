"""Discrete transition layout and tensor validation across device transfer."""

from dataclasses import replace
from typing import Any

import torch

from trackmaniarl.algorithms.common.batch_validation import (
    checked_observations,
    validate_ids,
    validate_samples,
    validate_weights,
)
from trackmaniarl.algorithms.sac.support import SACBatch, discrete_batch
from trackmaniarl.core.data import TrainingBatch


def flatten_scalars(batch: TrainingBatch) -> TrainingBatch:
    """Check shapes and dtypes without reading values from a pending transfer."""
    size = len(batch.transition_ids)
    if size == 0:
        raise ValueError("SD-SAC batch must contain transitions")
    values = {
        name: _batch_vector(getattr(batch, name), name, size)
        for name in ("actions", "rewards", "bootstrap_discounts", "terminated", "truncated")
    }
    if values["actions"].dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise TypeError("SD-SAC actions must use an integer dtype, excluding bool")
    return replace(
        batch,
        actions=values["actions"],
        rewards=values["rewards"],
        bootstrap_discounts=values["bootstrap_discounts"],
        terminated=values["terminated"],
        truncated=values["truncated"],
    )


def checked_batch(batch: TrainingBatch) -> SACBatch:
    """Check tensor values after the consumer stream has waited for the transfer."""
    size = len(batch.transition_ids)
    validate_ids(batch.transition_ids, size)
    validate_samples(batch)
    weights = validate_weights(batch, size)
    if weights is not None:
        weights = weights / weights.sum()
    if bool((batch.actions < 0).any()):
        raise ValueError("SD-SAC actions must be non-negative")
    checked = checked_observations(batch, batch.bootstrap_discounts)
    return replace(discrete_batch(checked), weights=weights)


def _batch_vector(value: Any, name: str, size: int) -> torch.Tensor:
    """Accept scalar transition fields as (B,) or an explicit (B, 1) column."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"SD-SAC {name} must be a tensor")
    if value.shape not in ((size,), (size, 1)):
        raise ValueError(f"SD-SAC {name} must have shape ({size},) or ({size}, 1)")
    return value.reshape(size)


def action_values(value: Any, shape: tuple[int, int], name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.shape != shape:
        raise ValueError(f"SD-SAC {name} must have shape {shape}")
    return value


def policy_shape(policy: tuple[torch.Tensor, torch.Tensor], size: int) -> tuple[int, int]:
    probabilities, logs = policy
    if probabilities.ndim != 2 or probabilities.shape[0] != size or probabilities.shape[1] < 2:
        raise ValueError("SD-SAC actor must produce [batch, actions] with at least two actions")
    shape = (size, int(probabilities.shape[1]))
    action_values(logs, shape, "actor log probabilities")
    return shape
