"""Validation at the learner boundary after device transfer and before model forward."""

from __future__ import annotations

from dataclasses import replace
from numbers import Integral
from typing import Any

import torch

from trackmaniarl.core.data import TrainingBatch
from trackmaniarl.core.pytree import tree_map


def validate_ids(ids: Any, *counts: int) -> None:
    if len(ids) not in counts:
        raise ValueError(
            f"transition_ids and sample rows must have equal length (expected {counts})"
        )
    if any(not isinstance(value, Integral) or isinstance(value, bool) for value in ids):
        raise ValueError("transition_ids must contain integer IDs")


def real_tensor(value: Any, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.is_complex() or value.dtype == torch.bool:
        raise TypeError(f"{name} must be a real numeric tensor")
    return value.float()


def validate_weights(batch: TrainingBatch, size: int) -> torch.Tensor | None:
    if batch.importance_weights is None:
        return None
    weights = real_tensor(batch.importance_weights, "importance_weights")
    if weights.shape not in ((size,), (size, 1)):
        raise ValueError("importance_weights must have one weight per batch row")
    total = weights.sum()
    if not bool((weights >= 0).all() & torch.isfinite(total) & (total > 0)):
        raise ValueError("importance_weights must be non-negative with positive finite sum")
    return weights.reshape(-1)


def validate_samples(batch: TrainingBatch, *, padded: bool = False) -> None:
    rewards = real_tensor(batch.rewards, "rewards")
    discounts = real_tensor(batch.bootstrap_discounts, "bootstrap_discounts")
    if rewards.ndim not in (1, 2) or not rewards.numel() or rewards.shape != discounts.shape:
        raise ValueError("rewards and bootstrap_discounts need matching, non-empty sample axes")
    for name in ("terminated", "truncated"):
        flags = getattr(batch, name)
        if not isinstance(flags, torch.Tensor) or flags.dtype != torch.bool:
            raise TypeError(f"{name} must be a boolean tensor")
        if flags.shape != rewards.shape:
            raise ValueError(f"{name} must have one flag per reward")
    valid = torch.isfinite(rewards).all() & ((discounts >= 0) & (discounts <= 1)).all()
    if not bool(valid):
        raise ValueError("requires finite rewards and bootstrap_discounts in [0, 1]")
    masks = batch.masks
    if masks is not None:
        if (
            not isinstance(masks, torch.Tensor)
            or masks.dtype != torch.bool
            or masks.shape != rewards.shape
        ):
            raise ValueError("masks must have one boolean per reward")
        if not padded and not bool(masks.all()):
            raise ValueError("padded or masked samples are not supported")


def continuous_actions(batch: TrainingBatch) -> torch.Tensor:
    actions = real_tensor(batch.actions, "actions")
    if (
        not actions.numel()
        or actions.shape[:-1] != batch.rewards.shape
        or not torch.isfinite(actions).all()
    ):
        raise ValueError("actions must have one finite continuous vector per reward")
    return actions


def checked_observations(
    batch: TrainingBatch, discounts: torch.Tensor, *, ragged_rows: int | None = None
) -> TrainingBatch:
    """Reject invalid inputs, except unavailable successors with zero effective discount.

    For recurrent value learners the successor is a whole history for the final
    anchor. For PPO each timestep has its own successor and discount.
    A ragged adapter supplies its validated count of actual NEXT rows. Those
    observations are all required, including any time-limit truncations.
    """
    checks: list[torch.Tensor] = []
    axes = tuple(batch.rewards.shape)

    def check(value: Any) -> Any:
        if not isinstance(value, torch.Tensor) or value.is_complex():
            raise TypeError("observation leaves must be real tensors")
        if value.shape[: len(axes)] != axes:
            raise ValueError(f"observation sample axes must match the expected shape {axes}")
        if value.is_floating_point():
            checks.append(torch.isfinite(value.float()).all())
        return value

    tree_map(check, batch.observations)
    current = len(checks)
    if ragged_rows is not None:
        axes = (ragged_rows,)
    tree_map(check, batch.next_observations)
    if not checks or bool(torch.stack(checks).all()):
        return batch
    if current and not bool(torch.stack(checks[:current]).all()):
        raise FloatingPointError("non-finite current observations")
    if ragged_rows is not None:
        raise FloatingPointError("non-finite ragged bootstrap observation")

    def repair(value: torch.Tensor) -> torch.Tensor:
        if not value.is_floating_point():
            return value
        invalid = ~torch.isfinite(value.float())
        inactive = discounts.eq(0).reshape(*discounts.shape, *([1] * (value.ndim - discounts.ndim)))
        if bool((invalid & ~inactive).any()):
            raise FloatingPointError("non-finite observation for active bootstrap target")
        return value.masked_fill(invalid, 0.0)

    return replace(batch, next_observations=tree_map(repair, batch.next_observations))
