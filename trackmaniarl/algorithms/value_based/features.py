"""Encode current and bootstrap positions of a replay sequence."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from trackmaniarl.algorithms.value_based.batches import FeatureInputs, ValueBatchView
from trackmaniarl.models.composite import BatchLayout, CompositeValueModel


@dataclass(frozen=True, slots=True)
class _EncodedFeatures:
    online: torch.Tensor
    target: torch.Tensor | None
    final_online: torch.Tensor
    final_target: torch.Tensor


@dataclass(frozen=True, slots=True)
class SequenceEncoder:
    online: CompositeValueModel
    target: CompositeValueModel
    burn_in: int

    def encode(self, inputs: FeatureInputs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        encoded = self._encoded_features(inputs.view)
        indices = torch.tensor(
            [position - self.burn_in for position in inputs.positions], device=encoded.online.device
        )
        current = encoded.online[:, indices]
        online_next, target_next = self._next_features(inputs, encoded)
        return current, torch.stack(online_next, dim=1), torch.stack(target_next, dim=1)

    def _encoded_features(self, view: ValueBatchView) -> _EncodedFeatures:
        layout = BatchLayout.SEQUENCE if view.sequence else BatchLayout.FRAMES
        next_masks = view.batch.metadata.get("next_observation_masks")
        if next_masks is not None:
            next_masks = torch.as_tensor(next_masks, device=view.actions.device, dtype=torch.bool)
        online = self.online.encode_masked_sequence(
            view.batch.observations, layout, self.burn_in, masks=view.masks
        )
        # Only sequences with interior bootstrap positions need target(current).
        # Bootstrap features never participate in the online loss gradient.
        with torch.no_grad():
            target = (
                self.target.encode_masked_sequence(
                    view.batch.observations, layout, self.burn_in, masks=view.masks
                )
                if view.sequence and view.time_steps > 1
                else None
            )
            final_online = self.online.encode_masked_sequence(
                view.batch.next_observations, layout, self.burn_in, masks=next_masks
            )[:, -1]
            final_target = self.target.encode_masked_sequence(
                view.batch.next_observations, layout, self.burn_in, masks=next_masks
            )[:, -1]
        return _EncodedFeatures(online, target, final_online, final_target)

    def _next_features(
        self, inputs: FeatureInputs, encoded: _EncodedFeatures
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        online_next: list[torch.Tensor] = []
        target_next: list[torch.Tensor] = []
        view = inputs.view
        for position in inputs.positions:
            if position == view.time_steps - 1 or not view.sequence:
                online_next.append(encoded.final_online)
                target_next.append(encoded.final_target)
            else:
                index = position + view.n_step - self.burn_in
                online_next.append(encoded.online[:, index].detach())
                assert encoded.target is not None
                target_next.append(encoded.target[:, index])
        return online_next, target_next
