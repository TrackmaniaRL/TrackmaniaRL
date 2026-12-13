"""Compare one decision with the nearest-neighbor filter off and on."""

from __future__ import annotations

import json
from dataclasses import asdict

import torch

from trackmaniarl.policies import (
    ActionFilterRequest,
    NearestNeighborActionFilter,
    NeighborFilterConfig,
)


def main() -> None:
    # Synthetic training references, fixed before evaluating the query.
    bank = torch.tensor([[0.0, 0.0], [0.1, 0.0], [4.0, 4.0]])
    support = NearestNeighborActionFilter(
        bank,
        torch.tensor([0, 1, 2]),
        config=NeighborFilterConfig(action_count=3, neighbors=2, max_squared_distance=1.0),
    )
    # The closest point gates the query. Once admitted, both neighbors vote.
    query = torch.tensor([0.05, 0.0])
    values = torch.tensor([1.0, 2.0, 3.0])
    for enabled in (False, True):
        decision = support.apply(values, query, request=ActionFilterRequest(enabled=enabled))
        record = {"enabled": enabled, "settings": asdict(support.config), **decision.log_record()}
        print(json.dumps(record))


if __name__ == "__main__":
    main()
