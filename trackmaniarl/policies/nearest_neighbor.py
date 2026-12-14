"""Filter actions using nearby examples during policy evaluation.

The caller chooses and scales the reference features. Evaluation observations
never update the examples. The filter preserves the policy's existing mask.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from math import isfinite

import torch

from trackmaniarl.core.contracts import PolicyMode


@dataclass(frozen=True, slots=True)
class NeighborFilterConfig:
    """Distances use the caller's fixed feature scaling and squared Euclidean norm.

    The distance limit gates the whole query. If the nearest point is within
    the limit, all top-k points vote, including points beyond that radius.
    """

    action_count: int
    neighbors: int
    max_squared_distance: float
    majority_only: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.action_count, bool) or not isinstance(self.action_count, int):
            raise ValueError("action_count must be a positive integer")
        if isinstance(self.neighbors, bool) or not isinstance(self.neighbors, int):
            raise ValueError("neighbors must be a positive integer")
        if self.action_count < 1 or self.neighbors < 1:
            raise ValueError("action_count and neighbors must be positive")
        if not isinstance(self.majority_only, bool):
            raise ValueError("majority_only must be a boolean")
        if (
            isinstance(self.max_squared_distance, bool)
            or not isinstance(self.max_squared_distance, (float, int))
            or not isfinite(self.max_squared_distance)
            or self.max_squared_distance < 0
        ):
            raise ValueError("max_squared_distance must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class ActionFilterRequest:
    """Choose whether to filter this evaluation step."""

    mode: PolicyMode = PolicyMode.EVALUATION
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class ActionFilterDecision:
    """Record what the policy proposed and what the filter selected.

    ``q_gap`` is the drop in Q value between these actions. It measures neither
    steering distance nor confidence. ``values`` keeps the input shape.
    """

    values: torch.Tensor
    proposed_action: int
    selected_action: int
    q_gap: float
    supported_action_count: int
    nearest_squared_distance: float | None
    reason: str
    filter_version: str | None = None
    reference_sha256: str | None = None

    def log_record(self) -> dict[str, str | int | float | bool | None]:
        """Return a JSON-compatible record for every decision, including bypasses."""
        return {
            "proposed_action": self.proposed_action,
            "selected_action": self.selected_action,
            "intervened": self.proposed_action != self.selected_action,
            "q_gap": self.q_gap,
            "supported_action_count": self.supported_action_count,
            "nearest_squared_distance": self.nearest_squared_distance,
            "reason": self.reason,
            "filter_version": self.filter_version,
            "reference_sha256": self.reference_sha256,
        }


def _reference_sha256(features: torch.Tensor, actions: torch.Tensor) -> str:
    """Hash ordered, scaled feature rows and their effective integer labels once."""
    digest = hashlib.sha256()
    for tensor in (features, actions):
        digest.update(f"{tensor.dtype}:{tuple(tensor.shape)}:".encode("ascii"))
        # A byte view also supports feature types without a NumPy equivalent.
        digest.update(memoryview(tensor.view(torch.uint8).cpu().numpy()))
    return digest.hexdigest()


class NearestNeighborActionFilter:
    """Restrict evaluation choices using a copied, immutable reference bank.

    Inputs are reference features ``[N, D]`` and integer action IDs ``[N]``.
    Queries are ``[D]`` and Q values are ``[A]`` or ``[1, A]`` on the same
    device. Set the bank, scaling and activation rule before evaluation.
    The filter needs no reset between episodes and rejects training requests.
    """

    version = "nearest-neighbor-v1"

    def __init__(
        self,
        features: torch.Tensor,
        actions: torch.Tensor,
        *,
        config: NeighborFilterConfig,
    ) -> None:
        self.config = config
        self._validate_bank(features, actions)
        self._features = features.detach().clone(memory_format=torch.contiguous_format)
        self._actions = actions.detach().to(
            dtype=torch.long, copy=True, memory_format=torch.contiguous_format
        )
        self._reference_sha256 = _reference_sha256(self._features, self._actions)

    @property
    def reference_sha256(self) -> str:
        """Identify the reference snapshot independently of filter settings."""
        return self._reference_sha256

    def _validate_bank(self, features: torch.Tensor, actions: torch.Tensor) -> None:
        if features.ndim != 2 or min(features.shape) < 1:
            raise ValueError("reference features must have nonempty shape [N, D]")
        if not features.is_floating_point() or not bool(torch.isfinite(features).all()):
            raise ValueError("reference features must be finite floating-point values")
        if actions.shape != (features.shape[0],) or actions.device != features.device:
            raise ValueError("reference actions must have shape [N] and match feature device")
        if actions.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError("reference actions must have integer dtype")
        # Comparing e.g. a uint8 tensor with 256 casts the bound to zero.
        ids = actions.long()
        if bool(((ids < 0) | (ids >= self.config.action_count)).any()):
            raise ValueError("reference action outside the configured action space")

    def _neighbors(self, query: torch.Tensor) -> tuple[torch.Tensor | None, float]:
        if query.shape != self._features.shape[1:] or query.device != self._features.device:
            raise ValueError("query must have shape [D] and match reference device")
        if query.dtype != self._features.dtype or not bool(torch.isfinite(query).all()):
            raise ValueError("query must be finite and match reference dtype")
        distances = (self._features - query).square().sum(dim=-1)
        nearest = distances.topk(min(self.config.neighbors, len(distances)), largest=False)
        distance = float(nearest.values[0])
        if not isfinite(distance):
            raise ValueError("reference distance overflowed; rescale the features")
        if distance > self.config.max_squared_distance:
            return None, distance
        votes = torch.bincount(self._actions[nearest.indices], minlength=self.config.action_count)
        return votes, distance

    @torch.no_grad()
    def votes(self, query: torch.Tensor) -> torch.Tensor | None:
        """Return nearest-reference vote counts, or None for a distant query."""
        return self._neighbors(query)[0]

    @torch.no_grad()
    def apply(
        self,
        q_values: torch.Tensor,
        query: torch.Tensor,
        *,
        request: ActionFilterRequest | None = None,
    ) -> ActionFilterDecision:
        """Choose the supported action with the highest Q value.

        ``enabled=False`` is the matched off condition. Distant states and an
        empty intersection with finite actions preserve the original values.
        NaN, positive infinity and an entirely excluded action space are errors.
        """
        request = request or ActionFilterRequest()
        if request.mode is not PolicyMode.EVALUATION:
            raise ValueError("reference support is evaluation-only; training is not supported")
        if not isinstance(request.enabled, bool):
            raise ValueError("enabled must be a boolean")
        self._validate_values(q_values)
        proposed = int(q_values.argmax())
        values, distance, reason = q_values, None, "disabled"
        if request.enabled:
            votes, distance = self._neighbors(query)
            reason = "distant"
            if votes is not None:
                support = votes == votes.max() if self.config.majority_only else votes > 0
                masked = q_values.masked_fill(~support, -torch.inf)
                values = masked if bool(torch.isfinite(masked).any()) else q_values
                reason = "supported" if values is masked else "empty_intersection"
        selected = int(values.argmax())
        flat = q_values.reshape(-1)
        # Half-precision values can have a difference larger than the dtype permits.
        gap = float(flat[proposed]) - float(flat[selected])
        if not isfinite(gap):
            raise ValueError("Q gap overflowed; rescale the values")
        return ActionFilterDecision(
            values=values,
            proposed_action=proposed,
            selected_action=selected,
            q_gap=gap,
            supported_action_count=int(torch.isfinite(values).sum()),
            nearest_squared_distance=distance,
            reason=reason,
            filter_version=self.version,
            reference_sha256=self.reference_sha256,
        )

    def _validate_values(self, values: torch.Tensor) -> None:
        if values.shape not in ((self.config.action_count,), (1, self.config.action_count)):
            raise ValueError("Q values must have shape [A] or [1, A]")
        if values.device != self._features.device or not values.is_floating_point():
            raise ValueError("Q values must be floating-point and match reference device")
        if bool((torch.isnan(values) | torch.isposinf(values)).any()):
            raise ValueError("Q values cannot contain NaN or positive infinity")
        if not bool(torch.isfinite(values).any()):
            raise ValueError("Q values require at least one finite action")
