"""Historical V6 shape adapter, preserved for the full QR preset."""

from collections.abc import Mapping

import torch

from trackmaniarl.experiments.graph_iqn_v5 import GRAPH_V5_SHAPES
from trackmaniarl.experiments.graph_iqn_v6 import IncidentGatedTrackGnnSimbaEncoderV6


class BatchedIncidentEncoder(IncidentGatedTrackGnnSimbaEncoderV6):
    """Keep V6 computation and parameters, accepting arbitrary leading axes."""

    def forward(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if observation.keys() != GRAPH_V5_SHAPES.keys():
            raise ValueError("V6 requires physics, track, context and recovery")
        leading = observation["physics"].shape[:-1]
        # A [time, batch] leaf among [batch, time] leaves would silently pair
        # observations from different transitions after flattening.
        for key, shape in GRAPH_V5_SHAPES.items():
            if observation[key].shape != (*leading, *shape):
                raise ValueError(f"{key} must have shape {(*leading, *shape)}")
        if len(leading) == 1:
            return super().forward(observation)
        flattened = {
            key: observation[key].reshape(-1, *shape) for key, shape in GRAPH_V5_SHAPES.items()
        }
        return super().forward(flattened).reshape(*leading, self.output_dim)
