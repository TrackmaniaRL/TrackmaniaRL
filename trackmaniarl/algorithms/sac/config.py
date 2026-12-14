from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from trackmaniarl.algorithms.common.execution import TorchExecutionConfig
from trackmaniarl.algorithms.common.initialization import (
    ActorInitialization,
    ActorInitializationOptions,
)
from trackmaniarl.algorithms.common.optimization import is_positive_float32


def validate_float32_temperature(name: str, value: float, *, learned: bool) -> None:
    coefficient = torch.tensor(value, dtype=torch.float32)
    if not bool(torch.isfinite(coefficient) & (coefficient > 0)):
        raise ValueError(f"{name} must remain finite and positive in float32")
    if learned:
        # Initialization logs a float32 coefficient; bounds cast math.log(value).
        logs = torch.stack((coefficient.log(), torch.tensor(math.log(value), dtype=torch.float32)))
        restored = logs.exp()
        if not bool((torch.isfinite(restored) & (restored > 0)).all()):
            raise ValueError(f"{name} must remain finite and positive after float32 log/exp")


class SACOptions(ActorInitializationOptions, total=False):
    model_factory: Any | None
    target_tau: float
    learning_rate: float
    entropy_coefficient: float
    target_entropy: float | None
    learn_entropy_coefficient: bool
    execution: TorchExecutionConfig | Mapping[str, Any] | None
    seed: int


@dataclass(frozen=True, slots=True)
class SACConfig(ActorInitialization):
    model_factory: Any | None = None
    target_tau: float = 0.005
    learning_rate: float = 3e-4
    entropy_coefficient: float = 0.2
    target_entropy: float | None = None
    learn_entropy_coefficient: bool = True
    execution: TorchExecutionConfig | Mapping[str, Any] | None = None
    seed: int = 0

    def validate(self) -> None:
        values = (self.target_tau, self.learning_rate, self.entropy_coefficient)
        if not all(is_positive_float32(v) for v in values) or self.target_tau > 1.0:
            raise ValueError(
                "target_tau, learning_rate, and entropy_coefficient must be finite and positive "
                "in float32, with target_tau at most one"
            )
        if self.target_entropy is not None and (
            type(self.target_entropy) not in (int, float)
            or not math.isfinite(self.target_entropy)
            or abs(self.target_entropy) > torch.finfo(torch.float32).max
        ):
            raise ValueError("target_entropy must be finite in float32")
        validate_float32_temperature(
            "entropy_coefficient", self.entropy_coefficient, learned=self.learn_entropy_coefficient
        )


type REDQTemperature = float | list[float] | tuple[float, ...]


def redq_temperature(value: REDQTemperature) -> float | tuple[float, ...]:
    """Normalize scalar or ordered action temperatures without retaining mutable inputs."""
    values = value if isinstance(value, (list, tuple)) else (value,)
    if not values or not all(
        type(item) in (float, int) and 0 < item <= torch.finfo(torch.float32).max for item in values
    ):
        raise ValueError("REDQ entropy_coefficient requires finite positive numbers")
    coefficients = tuple(float(item) for item in values)
    if not torch.tensor(coefficients, dtype=torch.float32).gt(0).all():
        raise ValueError("REDQ entropy_coefficient must stay positive in float32")
    return coefficients if isinstance(value, (list, tuple)) else coefficients[0]


class REDQOptions(ActorInitializationOptions, total=False):
    model_factory: Any | None
    target_tau: float
    learning_rate: float
    entropy_coefficient: REDQTemperature
    target_subset_size: int
    policy_update_interval: int
    execution: TorchExecutionConfig | Mapping[str, Any] | None
    seed: int


@dataclass(frozen=True, slots=True)
class REDQConfig(ActorInitialization):
    model_factory: Any | None = None
    target_tau: float = 0.005
    learning_rate: float = 3e-4
    entropy_coefficient: REDQTemperature = 0.2
    target_subset_size: int = 2
    policy_update_interval: int = 20
    execution: TorchExecutionConfig | Mapping[str, Any] | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "entropy_coefficient", redq_temperature(self.entropy_coefficient))

    def validate(self) -> None:
        if not (
            is_positive_float32(self.target_tau)
            and self.target_tau <= 1
            and is_positive_float32(self.learning_rate)
        ):
            raise ValueError(
                "REDQ requires a finite positive learning rate and target_tau in (0, 1]"
            )
        for name in ("target_subset_size", "policy_update_interval"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


class TQCOptions(SACOptions, total=False):
    top_quantiles_to_drop_per_critic: int


@dataclass(frozen=True, slots=True)
class TQCConfig(SACConfig):
    top_quantiles_to_drop_per_critic: int = 2

    def validate(self) -> None:
        SACConfig.validate(self)
        count = self.top_quantiles_to_drop_per_critic
        if type(count) is not int or count < 0:
            raise ValueError("top_quantiles_to_drop_per_critic must be a non-negative integer")
