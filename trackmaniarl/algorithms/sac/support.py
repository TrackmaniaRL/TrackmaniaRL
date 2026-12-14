from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch

from trackmaniarl.algorithms.common.batch_validation import (
    checked_observations,
    continuous_actions,
    validate_ids,
    validate_samples,
    validate_weights,
)
from trackmaniarl.core.data import TrainingBatch
from trackmaniarl.core.pytree import PyTree
from trackmaniarl.models.actors import GaussianActor


@dataclass(frozen=True, slots=True)
class SACBatch:
    source: TrainingBatch
    observations: PyTree
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: PyTree
    discounts: torch.Tensor
    weights: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class EntropyConfig:
    initial_coefficient: float
    learning_rate: float
    mode: str


@dataclass(frozen=True, slots=True)
class EntropyRestoreTarget:
    log_alpha: torch.Tensor | None
    optimizer: torch.optim.Optimizer | None
    device: torch.device


def continuous_batch(batch: TrainingBatch, *, actor: Any = None) -> SACBatch:
    validate_samples(batch)
    size = batch.rewards.shape[0]
    validate_ids(batch.transition_ids, size)
    weights = validate_weights(batch, size)
    actions = continuous_actions(batch)
    if isinstance(actor, GaussianActor) and actions.shape[-1] != actor.mean.out_features:
        raise ValueError("action width must match the GaussianActor distribution")
    checked = checked_observations(batch, batch.bootstrap_discounts)
    return _sac_batch(checked, actions, weights)


def discrete_batch(batch: TrainingBatch) -> SACBatch:
    return _sac_batch(
        batch, tensor(batch.actions, "actions").long().reshape(-1), batch.importance_weights
    )


def _sac_batch(
    batch: TrainingBatch, actions: torch.Tensor, weights: torch.Tensor | None
) -> SACBatch:
    if batch.metadata.get("n_step", 1) != 1:
        raise ValueError("SAC targets require n_step=1 to include entropy at every decision")
    return SACBatch(
        batch,
        batch.observations,
        actions,
        tensor(batch.rewards, "rewards").float().reshape(-1),
        batch.next_observations,
        tensor(batch.bootstrap_discounts, "bootstrap_discounts").float().reshape(-1),
        weights,
    )


def tensor(value: Any, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor after feature collation")
    return value


def scalar_batch_output(value: Any, name: str, batch_size: int) -> torch.Tensor:
    output = tensor(value, name)
    if output.shape == (batch_size,):
        return output
    if output.shape == (batch_size, 1):
        return output.squeeze(-1)
    raise ValueError(
        f"{name} must have shape ({batch_size},) or ({batch_size}, 1), got {tuple(output.shape)}"
    )


def quantile_batch_output(value: Any, name: str, batch_size: int) -> torch.Tensor:
    output = tensor(value, name)
    if output.ndim == 2 and output.shape[0] == batch_size and output.shape[1] > 0:
        return output
    raise ValueError(f"{name} must have shape ({batch_size}, quantiles), got {tuple(output.shape)}")


def entropy_state(
    config: EntropyConfig, device: torch.device
) -> tuple[torch.Tensor | None, torch.optim.Optimizer | None]:
    if config.mode == "fixed":
        return None, None
    log_alpha = torch.tensor(config.initial_coefficient, device=device).log().requires_grad_()
    return log_alpha, torch.optim.Adam([log_alpha], lr=config.learning_rate)


def alpha_value(
    log_alpha: torch.Tensor | None, initial: float, device: torch.device
) -> torch.Tensor:
    if log_alpha is not None:
        return log_alpha.detach().exp()
    return torch.tensor(initial, device=device)


def restore_entropy_state(target: EntropyRestoreTarget, state: Mapping[str, Any]) -> None:
    saved_alpha = state["log_alpha"]
    saved_optimizer = state["alpha_optimizer"]
    if target.log_alpha is None:
        if saved_alpha is not None or saved_optimizer is not None:
            raise ValueError("checkpoint entropy mode does not match the learner")
        return
    if not isinstance(saved_alpha, torch.Tensor) or not isinstance(saved_optimizer, Mapping):
        raise ValueError("checkpoint is missing learned entropy state")
    if target.optimizer is None:
        raise RuntimeError("learned entropy requires an optimizer")
    target.log_alpha.data.copy_(saved_alpha.to(target.device))
    target.optimizer.load_state_dict(deepcopy(dict(saved_optimizer)))


@contextmanager
def frozen_modules(modules: Any) -> Iterator[None]:
    """Temporarily freeze critics while preserving each parameter's trainability."""
    parameters = {parameter for module in modules for parameter in module.parameters()}
    states = [(parameter, parameter.requires_grad) for parameter in parameters]
    try:
        for parameter, _ in states:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in states:
            parameter.requires_grad_(requires_grad)
