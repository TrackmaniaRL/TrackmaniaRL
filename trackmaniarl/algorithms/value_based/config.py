from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from trackmaniarl.algorithms.common.execution import TorchExecutionConfig
from trackmaniarl.algorithms.common.optimization import is_positive_float32
from trackmaniarl.algorithms.value_based.objectives import ValueObjective
from trackmaniarl.core.runtime.resolution import import_symbol


class DiscreteValueOptions(TypedDict, total=False):
    model_factory: Any | None
    learning_rate: float
    fraction_learning_rate: float
    target_update_interval: int
    target_tau: float
    gradient_clip_norm: float
    fraction_gradient_clip_norm: float
    burn_in: int
    exploration_epsilon: float
    policy_action_ids: tuple[int, ...] | None
    online_quantile_distortion: str
    evaluation_quantile_distortion: str
    upper_cvar_alpha: float
    value_rescaling: bool
    adaptive_gradient_clipper: Any | None
    diagnostics_interval_updates: int
    objectives: Sequence[ValueObjective]
    action_selector: Any | None
    model_initialization_checkpoint: str | Path | None
    warm_start_submodules: tuple[str, ...]
    warm_start_required_tensors: tuple[str, ...]
    warm_start_action_prior: bool
    freeze_warm_start_during_offline_pretraining: bool
    base_dir: str | Path
    execution: TorchExecutionConfig | Mapping[str, Any] | None
    seed: int


@dataclass(frozen=True, slots=True)
class DiscreteValueConfig:
    model_factory: Any | None = None
    learning_rate: float = 1e-4
    fraction_learning_rate: float = 1e-7
    target_update_interval: int = 1_000
    target_tau: float = 0.0
    gradient_clip_norm: float = 10.0
    fraction_gradient_clip_norm: float = 10.0
    burn_in: int = 0
    exploration_epsilon: float = 0.1
    policy_action_ids: tuple[int, ...] | None = None
    online_quantile_distortion: str = "neutral"
    evaluation_quantile_distortion: str = "neutral"
    upper_cvar_alpha: float = 0.25
    value_rescaling: bool = False
    adaptive_gradient_clipper: Any | None = None
    diagnostics_interval_updates: int = 100
    objectives: Sequence[ValueObjective] = ()
    action_selector: Any | None = None
    model_initialization_checkpoint: str | Path | None = None
    warm_start_submodules: tuple[str, ...] = ("encoder", "temporal")
    warm_start_required_tensors: tuple[str, ...] = ()
    warm_start_action_prior: bool = False
    freeze_warm_start_during_offline_pretraining: bool = False
    base_dir: str | Path = "."
    execution: TorchExecutionConfig | Mapping[str, Any] | None = None
    seed: int = 0

    def validate(self) -> None:
        for name in (
            "learning_rate",
            "fraction_learning_rate",
            "gradient_clip_norm",
            "fraction_gradient_clip_norm",
        ):
            if not is_positive_float32(getattr(self, name)):
                raise ValueError(f"{name} must be finite and positive in float32")
        for name in ("target_update_interval", "diagnostics_interval_updates"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.burn_in) is not int or self.burn_in < 0:
            raise ValueError("burn_in must be a non-negative integer")
        for name in ("target_tau", "exploration_epsilon"):
            value = getattr(self, name)
            if type(value) not in (int, float) or (
                value != 0 and not (is_positive_float32(value) and value <= 1.0)
            ):
                raise ValueError(f"{name} must be zero or a positive float32 at most one")
        if type(self.value_rescaling) is not bool:
            raise ValueError("value_rescaling must be a boolean")
        self._validate_actions()

    def _validate_actions(self) -> None:
        action_ids = self.policy_action_ids
        if action_ids is None:
            return
        if not action_ids or len(set(action_ids)) != len(action_ids) or min(action_ids) < 0:
            raise ValueError("policy_action_ids must contain unique non-negative actions")


def configured(value: Any) -> Any:
    if value is None or not isinstance(value, Mapping):
        return value
    class_path = value.get("class_path")
    kwargs = value.get("kwargs", {})
    if not isinstance(class_path, str) or not isinstance(kwargs, Mapping):
        raise TypeError("nested components require class_path and kwargs")
    return import_symbol(class_path)(**dict(kwargs))
