"""Compatibility with the experimental three-control REDQ configuration."""

from __future__ import annotations

from typing import Unpack

import torch
from torch import nn

from trackmaniarl.algorithms.randomized_ensemble_sac import RandomizedEnsembleSAC
from trackmaniarl.algorithms.sac_config import REDQOptions


class PedalEntropyREDQ(RandomizedEnsembleSAC):
    """Use one pedal temperature and a separate steering temperature."""

    _entropy_marker = "pedal_entropy_v1"

    def __init__(
        self, model: nn.Module | None = None, *, pedal_alpha: float, **options: Unpack[REDQOptions]
    ) -> None:
        steering = options.get("entropy_coefficient", 0.2)
        if not isinstance(steering, (int, float)):
            raise ValueError("PedalEntropyREDQ requires a scalar steering entropy_coefficient")
        options["entropy_coefficient"] = (pedal_alpha, pedal_alpha, steering)
        super().__init__(model, **options)

    def _setup_entropy(self) -> None:
        super()._setup_entropy()
        actor = self.model.actor
        for actual, expected in (
            (actor.action_scale, [0.5, 0.5, 1.0]),
            (actor.action_bias, [0.5, 0.5, 0.0]),
        ):
            if not torch.equal(actual, actual.new_tensor(expected)):
                raise ValueError("PedalEntropyREDQ requires gas, brake, steering bounds")
