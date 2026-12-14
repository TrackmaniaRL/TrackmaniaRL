"""Normalization and tensor helpers shared by PPO updates."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from trackmaniarl.algorithms.common.torch import finite_bootstrap_target
from trackmaniarl.core.pytree import tree_map


@dataclass(frozen=True, slots=True)
class NormalizerConfig:
    enabled: bool
    clip: float


@dataclass(frozen=True, slots=True)
class _RewardStep:
    rewards: torch.Tensor
    ends: torch.Tensor
    normalized: torch.Tensor
    index: int
    gamma: float


@dataclass(frozen=True, slots=True)
class AdvantageInputs:
    rewards: torch.Tensor
    values: torch.Tensor
    next_values: torch.Tensor
    bootstrap_discounts: torch.Tensor
    episode_ends: torch.Tensor
    gae_lambda: float


@dataclass(frozen=True, slots=True)
class _AdvantageRecurrence:
    discounts: torch.Tensor
    episode_ends: torch.Tensor
    gae_lambda: float


def _valid_mapping_key(key: Any) -> bool:
    match key:
        case ["tuple", list(items)]:
            return all(_valid_mapping_key(item) for item in items)
        case ["float", str(value)]:
            number = float.fromhex(value)
            return not math.isnan(number) and number.hex() == value
        case ["bytes", str(value)]:
            return bytes.fromhex(value).hex() == value
        case ["numpy", str(dtype), str(value)]:
            scalar = np.dtype(dtype)
            return not scalar.hasobject and len(bytes.fromhex(value)) == scalar.itemsize
        case [tag, value] if type(value) in (str, int, bool, type(None)):
            return bool(tag == type(value).__name__)
    return False


def _validate_path(path: str) -> None:
    try:
        parts = json.loads(path)
        if not isinstance(parts, list) or json.dumps(parts, separators=(",", ":")) != path:
            raise ValueError
        for kind, key in parts:
            if kind == "tuple" and type(key) is int and key >= 0:
                continue
            if kind != "mapping" or not _valid_mapping_key(key):
                raise ValueError
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("invalid PPO observation normalizer path") from error


class _ObservationNormalizer:
    def __init__(self, config: NormalizerConfig) -> None:
        self.enabled = config.enabled
        self.clip = config.clip
        self._moments: dict[str, _Moments] = {}

    def normalize(self, value: Any, sample_dimensions: int) -> Any:
        if not self.enabled:
            return value
        if not self._moments:
            return value
        seen: set[str] = set()

        def normalize_leaf(path: str, leaf: torch.Tensor) -> torch.Tensor:
            seen.add(path)
            moments = self._moments.get(path)
            if moments is None or moments.mean.shape != leaf.shape[sample_dimensions:]:
                raise ValueError(f"PPO observation statistics mismatch for {path}")
            mean = moments.mean.to(leaf.device)
            variance = moments.variance.to(leaf.device)
            return ((leaf - mean) / (variance + 1e-8).sqrt()).clamp(-self.clip, self.clip)

        result = _map_tensor_tree(value, normalize_leaf)
        if seen != self._moments.keys():
            raise ValueError("unexpected PPO observation statistics")
        return result

    def update(self, value: Any, sample_dimensions: int) -> None:
        if not self.enabled:
            return
        _map_tensor_tree(
            value,
            lambda path, leaf: self._update_leaf(path, leaf, sample_dimensions),
        )

    def _update_leaf(self, path: str, value: torch.Tensor, sample_dimensions: int) -> torch.Tensor:
        dimensions = tuple(range(sample_dimensions))
        mean = value.detach().mean(dim=dimensions).cpu()
        variance = value.detach().var(dim=dimensions, unbiased=False).cpu()
        count = int(np.prod(value.shape[:sample_dimensions]))
        moments = self._moments.setdefault(path, _Moments.zeros_like(mean))
        moments.update(mean, variance, count)
        return value

    def state_dict(self) -> Mapping[str, Any]:
        return {
            "enabled": self.enabled,
            "clip": self.clip,
            "path_format": 2,
            "shapes": {key: tuple(value.mean.shape) for key, value in self._moments.items()},
            "moments": {key: value.state_dict() for key, value in self._moments.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any], *, trained: bool = False) -> None:
        if bool(state["enabled"]) != self.enabled or float(state["clip"]) != self.clip:
            raise ValueError("PPO observation normalizer configuration does not match")
        path_format = state.get("path_format")
        if type(path_format) is not int or path_format != 2:
            raise ValueError("unsupported PPO observation normalizer path format")
        moments = {}
        for key, value in state["moments"].items():
            _validate_path(key)
            moments[key] = _Moments.from_state(value)
        if self.enabled and trained and not moments:
            raise ValueError("trained PPO checkpoint is missing observation statistics")
        # New snapshots retain the observation schema separately from mutable
        # moments. For legacy snapshots we can also check an initialized learner.
        shapes = {key: tuple(item.mean.shape) for key, item in moments.items()}
        if shapes != state.get("shapes", shapes):
            raise ValueError("inconsistent PPO observation statistics")
        if self._moments and moments:
            expected = {key: tuple(item.mean.shape) for key, item in self._moments.items()}
            if shapes != expected:
                raise ValueError("PPO observation statistics mismatch")
        self._moments = moments


class _RewardNormalizer:
    def __init__(self, config: NormalizerConfig) -> None:
        self.enabled = config.enabled
        self.clip = config.clip
        self.moments = _Moments.zeros_like(torch.zeros(()))
        self.discounted_returns: torch.Tensor | None = None

    def normalize(
        self,
        rewards: torch.Tensor,
        episode_ends: torch.Tensor,
        gamma: float,
    ) -> torch.Tensor:
        if not self.enabled:
            return rewards
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("PPO reward normalization requires gamma in [0, 1]")
        if rewards.ndim != 2 or episode_ends.shape != rewards.shape:
            raise ValueError("PPO reward sequences must have shape (batch, time)")
        sequence = rewards
        ends = episode_ends
        self._ensure_returns(sequence.shape[0], rewards.device, rewards.dtype)
        normalized = torch.empty_like(sequence)
        for step in range(sequence.shape[1]):
            self._normalize_step(_RewardStep(sequence, ends, normalized, step, gamma))
        return normalized

    def _normalize_step(self, step: _RewardStep) -> None:
        assert self.discounted_returns is not None
        self.discounted_returns.mul_(step.gamma).add_(step.rewards[:, step.index])
        values = self.discounted_returns.detach().cpu()
        self.moments.update(values.mean(), values.var(unbiased=False), values.numel())
        scale = float((self.moments.variance + 1e-8).sqrt().item())
        step.normalized[:, step.index] = (step.rewards[:, step.index] / scale).clamp(
            -self.clip, self.clip
        )
        self.discounted_returns.masked_fill_(step.ends[:, step.index], 0.0)

    def _ensure_returns(self, count: int, device: torch.device, dtype: torch.dtype) -> None:
        if self.discounted_returns is None or self.discounted_returns.shape != (count,):
            self.discounted_returns = torch.zeros(count, device=device, dtype=dtype)
        else:
            self.discounted_returns = self.discounted_returns.to(device=device, dtype=dtype)

    def state_dict(self) -> Mapping[str, Any]:
        return {
            "enabled": self.enabled,
            "clip": self.clip,
            "moments": self.moments.state_dict(),
            "discounted_returns": self.discounted_returns,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if bool(state["enabled"]) != self.enabled or float(state["clip"]) != self.clip:
            raise ValueError("PPO reward normalizer configuration does not match")
        moments = _Moments.from_state(state["moments"])
        if moments.mean.ndim != 0:
            raise ValueError("PPO reward statistics must be scalar")
        value = state["discounted_returns"]
        if value is not None and (
            not isinstance(value, torch.Tensor)
            or not value.is_floating_point()
            or value.ndim != 1
            or not value.numel()
            or not torch.isfinite(value).all()
        ):
            raise ValueError("invalid PPO discounted returns")
        self.discounted_returns = None if value is None else value.detach().clone()
        self.moments = moments


class _Moments:
    def __init__(self, mean: torch.Tensor, variance: torch.Tensor, count: float) -> None:
        self.mean = mean
        self.variance = variance
        self.count = count

    @classmethod
    def zeros_like(cls, value: torch.Tensor) -> _Moments:
        return cls(torch.zeros_like(value), torch.ones_like(value), 1e-4)

    def update(self, mean: torch.Tensor, variance: torch.Tensor, count: int) -> None:
        if count < 1:
            return
        delta = mean - self.mean
        total = self.count + count
        combined = self.variance * self.count + variance * count
        combined += delta.square() * self.count * count / total
        updated = self.mean + delta * count / total
        if not bool(torch.isfinite(updated).all() & torch.isfinite(combined).all()):
            raise FloatingPointError("non-finite PPO normalizer statistics")
        self.mean = updated
        self.variance = combined / total
        self.count = total

    def state_dict(self) -> Mapping[str, Any]:
        return {"mean": self.mean, "variance": self.variance, "count": self.count}

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> _Moments:
        mean = state["mean"]
        variance = state["variance"]
        count = float(state["count"])
        if (
            not math.isfinite(count)
            or count <= 0
            or not isinstance(mean, torch.Tensor)
            or not isinstance(variance, torch.Tensor)
            or not mean.is_floating_point()
            or not variance.is_floating_point()
            or mean.shape != variance.shape
            or not torch.isfinite(mean).all()
            or not torch.isfinite(variance).all()
            or (variance < 0).any()
        ):
            raise ValueError("invalid PPO normalizer statistics")
        return cls(mean.detach().cpu().clone(), variance.detach().cpu().clone(), count)


def _map_tensor_tree(
    value: Any,
    function: Any,
    path: tuple[tuple[Any, ...], ...] = (),
) -> Any:
    if isinstance(value, torch.Tensor):
        return function(json.dumps(path, ensure_ascii=True, separators=(",", ":")), value)
    if isinstance(value, Mapping):
        return {
            key: _map_tensor_tree(item, function, (*path, _mapping_segment(key)))
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return tuple(
            _map_tensor_tree(item, function, (*path, ("tuple", index)))
            for index, item in enumerate(value)
        )
    raise TypeError("PPO observation PyTrees must contain tensors, mappings, or tuples")


def _mapping_segment(key: Any) -> tuple[str, Any]:
    return ("mapping", _encode_mapping_key(key))


def _encode_mapping_key(key: Any) -> Any:
    if isinstance(key, tuple):
        return ["tuple", [_encode_mapping_key(item) for item in key]]
    if isinstance(key, np.generic):
        if key.dtype.hasobject:
            raise TypeError("PPO observation mapping keys must not contain objects")
        scalar = key.item()
        if type(scalar) in (str, int, bool, float, bytes, type(None)):
            return _encode_mapping_key(scalar)
        return ["numpy", key.dtype.str, key.tobytes().hex()]
    if type(key) is float:
        if math.isnan(key):
            raise ValueError("PPO observation mapping keys must not be NaN")
        return ["float", key.hex()]
    if type(key) is bytes:
        return ["bytes", key.hex()]
    if type(key) in (str, int, bool, type(None)):
        return [type(key).__name__, key]
    raise TypeError(f"unsupported PPO observation mapping key: {type(key).__name__}")


def generalized_advantage_estimate(inputs: AdvantageInputs) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute time-limit-aware GAE.

    Each row is an independent trajectory. Use (batch, time) for ordered
    transitions, including (1, time) for one trajectory. A flat (batch,)
    tensor denotes independent one-step samples.
    """

    shape = inputs.rewards.shape
    others = (inputs.values, inputs.next_values, inputs.bootstrap_discounts, inputs.episode_ends)
    if len(shape) not in (1, 2) or any(tensor.shape != shape for tensor in others):
        raise ValueError("GAE inputs must share shape (batch,) or (batch, time)")
    return _generalized_advantage(inputs)


def _generalized_advantage(inputs: AdvantageInputs) -> tuple[torch.Tensor, torch.Tensor]:
    sequence = inputs.rewards.ndim > 1
    rewards_2d = _as_sequence(inputs.rewards)
    values_2d = _as_sequence(inputs.values)
    next_values_2d = _as_sequence(inputs.next_values)
    discounts_2d = _as_sequence(inputs.bootstrap_discounts)
    ends_2d = _as_sequence(inputs.episode_ends)
    deltas = finite_bootstrap_target(rewards_2d, discounts_2d, next_values_2d) - values_2d
    recurrence = _AdvantageRecurrence(discounts_2d, ends_2d, inputs.gae_lambda)
    advantages = _backward_advantages(deltas, recurrence)
    returns = advantages + values_2d
    return (advantages, returns) if sequence else (advantages[:, 0], returns[:, 0])


def _backward_advantages(deltas: torch.Tensor, recurrence: _AdvantageRecurrence) -> torch.Tensor:
    advantages = torch.zeros_like(deltas)
    running = torch.zeros(deltas.shape[0], device=deltas.device, dtype=deltas.dtype)
    for step in range(deltas.shape[1] - 1, -1, -1):
        continuation = (~recurrence.episode_ends[:, step]).to(deltas.dtype)
        running = deltas[:, step] + (
            recurrence.discounts[:, step] * recurrence.gae_lambda * continuation * running
        )
        advantages[:, step] = running
    return advantages


def _as_sequence(value: torch.Tensor) -> torch.Tensor:
    return value if value.ndim > 1 else value[:, None]


def _flatten_samples(value: Any, reference: torch.Tensor) -> Any:
    sample_dimensions = reference.ndim
    if sample_dimensions == 1:
        return value

    def flatten(leaf: Any) -> torch.Tensor:
        if not isinstance(leaf, torch.Tensor):
            raise TypeError("PPO batch PyTrees must contain only tensor leaves")
        return leaf.reshape(-1, *leaf.shape[sample_dimensions:])

    return tree_map(flatten, value)


def _index_samples(value: Any, indices: torch.Tensor) -> Any:
    return tree_map(lambda leaf: leaf[indices], value)


def _float_tensor_tree(value: Any, name: str) -> Any:
    def convert(leaf: Any) -> torch.Tensor:
        if not isinstance(leaf, torch.Tensor):
            raise TypeError(f"{name} PyTrees must contain only tensor leaves")
        return leaf.float()

    return tree_map(convert, value)
