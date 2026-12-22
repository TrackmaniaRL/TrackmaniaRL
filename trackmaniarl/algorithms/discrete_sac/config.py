"""Configuration and validation for the discrete SAC objectives."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from trackmaniarl.algorithms.common.optimization import is_positive_float32
from trackmaniarl.algorithms.sac.config import SACConfig, SACOptions, validate_float32_temperature


class SDSACOptions(SACOptions, total=False):
    actor_learning_rate: float | None
    entropy_learning_rate: float | None
    entropy_coefficient_min: float | None
    entropy_coefficient_max: float | None
    actor_objective: Literal["sac", "soft_q_forward_kl"]
    q_clip_epsilon: float
    terminal_value_loss_coefficient: float
    entropy_penalty_coefficient: float
    entropy_penalty_reference: Literal["target_policy", "behavior"]
    actor_temperature: Literal["learned", "entropy_matched"]
    backup_entropy_coefficient: float | None


@dataclass(frozen=True, slots=True)
class SDSACConfig(SACConfig):
    actor_learning_rate: float | None = None
    entropy_learning_rate: float | None = None
    entropy_coefficient_min: float | None = None
    entropy_coefficient_max: float | None = None
    actor_objective: Literal["sac", "soft_q_forward_kl"] = "sac"
    q_clip_epsilon: float = 0.5
    terminal_value_loss_coefficient: float = 0.0
    entropy_penalty_coefficient: float = 0.5
    entropy_penalty_reference: Literal["target_policy", "behavior"] = "target_policy"
    actor_temperature: Literal["learned", "entropy_matched"] = "learned"
    backup_entropy_coefficient: float | None = None

    def validate(self) -> None:
        SACConfig.validate(self)
        positive = {
            "learning_rate": self.learning_rate,
            "target_tau": self.target_tau,
            "entropy_coefficient": self.entropy_coefficient,
            "actor_learning_rate": self.actor_learning_rate,
            "entropy_learning_rate": self.entropy_learning_rate,
            "entropy_coefficient_min": self.entropy_coefficient_min,
            "entropy_coefficient_max": self.entropy_coefficient_max,
        }
        for name, value in positive.items():
            if value is not None and not is_positive_float32(value):
                raise ValueError(f"SD-SAC {name} must be finite and positive in float32")
        for name in ("entropy_coefficient_min", "entropy_coefficient_max"):
            value = positive[name]
            if value is not None:
                validate_float32_temperature(name, value, learned=self.learn_entropy_coefficient)
        if self.target_entropy is not None and (
            not math.isfinite(self.target_entropy) or self.target_entropy < 0
        ):
            raise ValueError("SD-SAC target_entropy must be finite and non-negative")
        lower, upper = self.entropy_coefficient_min, self.entropy_coefficient_max
        if lower is not None and self.entropy_coefficient < lower:
            raise ValueError("entropy_coefficient must be at least entropy_coefficient_min")
        if upper is not None and self.entropy_coefficient > upper:
            raise ValueError("entropy_coefficient must not exceed entropy_coefficient_max")
        if self.actor_objective not in {"sac", "soft_q_forward_kl"}:
            raise ValueError("actor_objective must be 'sac' or 'soft_q_forward_kl'")
        if not math.isfinite(self.q_clip_epsilon) or self.q_clip_epsilon <= 0:
            raise ValueError("SD-SAC q_clip_epsilon must be finite and positive")
        if any(
            not math.isfinite(value) or value < 0
            for value in (
                self.entropy_penalty_coefficient,
                self.terminal_value_loss_coefficient,
            )
        ):
            raise ValueError(
                "SD-SAC entropy and terminal penalty coefficients must be finite and non-negative"
            )
        if self.entropy_penalty_reference not in {"target_policy", "behavior"}:
            raise ValueError("entropy_penalty_reference must be 'target_policy' or 'behavior'")
        if self.actor_temperature not in {"learned", "entropy_matched"}:
            raise ValueError("actor_temperature must be 'learned' or 'entropy_matched'")
        backup = self.backup_entropy_coefficient
        if backup is not None and (
            isinstance(backup, bool) or (backup != 0 and not is_positive_float32(backup))
        ):
            raise ValueError("SD-SAC backup_entropy_coefficient must be finite and non-negative")
        if self.actor_temperature == "entropy_matched":
            self._validate_entropy_matched()

    def _validate_entropy_matched(self) -> None:
        # Per-state temperatures replace alpha in the actor target. Nothing may keep
        # learning the scalar alpha or silently use it in the critic backup instead.
        if self.actor_objective != "soft_q_forward_kl":
            raise ValueError("entropy_matched requires actor_objective 'soft_q_forward_kl'")
        if self.target_entropy is None or self.target_entropy <= 0:
            raise ValueError("entropy_matched requires a positive target_entropy")
        if self.learn_entropy_coefficient:
            raise ValueError("entropy_matched requires learn_entropy_coefficient=False")
        if self.backup_entropy_coefficient is None:
            raise ValueError("entropy_matched requires an explicit backup_entropy_coefficient")
