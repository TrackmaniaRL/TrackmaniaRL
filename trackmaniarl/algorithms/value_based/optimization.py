"""Coordinate the value and optional FQF fraction optimizers."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch

from trackmaniarl.algorithms.common.optimization import AdaptiveGradientClipper, GradientClipStats
from trackmaniarl.algorithms.common.torch import GradScaler, backward_checked
from trackmaniarl.models.contracts import AuxiliaryLoss


@dataclass(frozen=True, slots=True)
class GradientStep:
    main: torch.Tensor
    fraction: torch.Tensor
    adaptive: GradientClipStats | None


@dataclass(frozen=True, slots=True)
class ValueOptimizers:
    main: torch.optim.Optimizer
    fraction: torch.optim.Optimizer | None
    clip_norm: float
    fraction_clip_norm: float
    adaptive: AdaptiveGradientClipper | None

    def backward(
        self, scaler: GradScaler, loss: torch.Tensor, fraction: AuxiliaryLoss | None
    ) -> GradientStep:
        valid = torch.isfinite(loss)
        if fraction is not None:
            valid = valid & torch.isfinite(fraction.loss)
        if not bool(valid):
            raise FloatingPointError("non-finite value or fraction loss before optimizer step")
        if fraction is None:
            backward_checked(scaler, (loss, self.main))
        else:
            assert self.fraction is not None
            backward_checked(scaler, (loss, self.main), (fraction.loss, self.fraction))
        fraction_norm = self._fraction_gradient_norm(loss.device)
        main_norm, adaptive = self._main_gradient_norm()
        return GradientStep(main_norm, fraction_norm, adaptive)

    def _main_gradient_norm(self) -> tuple[torch.Tensor, GradientClipStats | None]:
        parameters = _parameters(self.main)
        stats = self.adaptive(parameters) if self.adaptive is not None else None
        norm = torch.nn.utils.clip_grad_norm_(parameters, self.clip_norm, error_if_nonfinite=True)
        return norm if stats is None else norm.new_tensor(stats.norm), stats

    def _fraction_gradient_norm(self, device: torch.device) -> torch.Tensor:
        if self.fraction is None:
            return torch.zeros((), device=device)
        return torch.nn.utils.clip_grad_norm_(
            _parameters(self.fraction), self.fraction_clip_norm, error_if_nonfinite=True
        )

    def state_dict(self) -> Mapping[str, Any]:
        strategy = self.fraction.state_dict() if self.fraction is not None else None
        return {"main": self.main.state_dict(), "strategy": strategy}

    def load_state_dict(self, optimizers: Mapping[str, Any]) -> None:
        # PyTorch can retain tensor storage from the supplied state on the same
        # device. Take ownership so subsequent updates do not mutate the checkpoint.
        self.main.load_state_dict(deepcopy(optimizers["main"]))
        strategy_state = optimizers["strategy"]
        if self.fraction is None and strategy_state is not None:
            raise ValueError("checkpoint has a strategy optimizer but model does not")
        if self.fraction is not None:
            if strategy_state is None:
                raise ValueError("checkpoint is missing strategy optimizer state")
            self.fraction.load_state_dict(deepcopy(strategy_state))


def _parameters(optimizer: torch.optim.Optimizer) -> list[torch.nn.Parameter]:
    return [parameter for group in optimizer.param_groups for parameter in group["params"]]
