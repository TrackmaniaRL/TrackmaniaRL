"""Run a game-free on/off reference-support ablation with complete decision logs."""

from __future__ import annotations

import json

import torch

from trackmaniarl.policies import (
    ReferenceActionSupport,
    ReferenceSupportConfig,
    ReferenceSupportRequest,
)


def main() -> None:
    # Synthetic training references, fixed before evaluating the query.
    bank = torch.tensor([[0.0, 0.0], [0.1, 0.0], [4.0, 4.0]])
    support = ReferenceActionSupport(
        bank,
        torch.tensor([0, 1, 2]),
        config=ReferenceSupportConfig(action_count=3, neighbors=2, max_squared_distance=1.0),
    )
    query = torch.tensor([0.05, 0.0])
    values = torch.tensor([1.0, 2.0, 3.0])
    for enabled in (False, True):
        decision = support.apply(values, query, request=ReferenceSupportRequest(enabled=enabled))
        print(json.dumps({"enabled": enabled, **decision.log_record()}))


if __name__ == "__main__":
    main()
