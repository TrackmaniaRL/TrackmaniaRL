"""Replay priorities and per-update diagnostics for discrete value models."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from trackmaniarl.algorithms.value_based.objectives import ValueObjectiveContext
from trackmaniarl.models.contracts import RiskSpec, ValueStrategy, ValueSupport

_SEQUENCE_PRIORITY_MAX_WEIGHT = 0.9


@dataclass(frozen=True, slots=True)
class PriorityInputs:
    predictions: torch.Tensor
    current_support: ValueSupport
    targets: torch.Tensor
    target_support: ValueSupport
    valid: torch.Tensor

    @torch.no_grad()
    def estimates(
        self, online: ValueStrategy, target: ValueStrategy, risk: RiskSpec
    ) -> ValueEstimates:
        predicted = online.expectation(
            self.predictions.float().unsqueeze(-1), self.current_support, risk
        ).squeeze(-1)
        bootstrap = target.expectation(
            self.targets.float().unsqueeze(-1), self.target_support, risk
        ).squeeze(-1)
        return ValueEstimates(predicted, bootstrap, self.valid)


@dataclass(frozen=True, slots=True)
class ValueEstimates:
    selected: torch.Tensor
    target: torch.Tensor
    valid: torch.Tensor

    def priorities(self) -> list[float]:
        errors = (self.selected - self.target).abs() * self.valid
        maximum = errors.max(dim=1).values
        mean = errors.sum(dim=1) / self.valid.sum(dim=1).clamp_min(1)
        priority = (
            _SEQUENCE_PRIORITY_MAX_WEIGHT * maximum + (1.0 - _SEQUENCE_PRIORITY_MAX_WEIGHT) * mean
        )
        return [float(value) for value in priority.cpu().tolist()]

    def metrics(self) -> dict[str, float]:
        return _q_diagnostics(self.selected[self.valid], self.target[self.valid])


def _q_diagnostics(selected: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    td_abs = (selected - target).abs()
    return {
        "debug/q_selected_mean": float(selected.mean().item()),
        "debug/q_selected_max": float(selected.max().item()),
        "debug/q_target_mean": float(target.mean().item()),
        "debug/q_target_max": float(target.max().item()),
        "debug/td_abs_mean": float(td_abs.mean().item()),
        "debug/td_abs_max": float(td_abs.max().item()),
    }


@dataclass(frozen=True, slots=True)
class BatchDiagnostics:
    rewards: torch.Tensor
    discounts: torch.Tensor
    actions: torch.Tensor

    def metrics(self, valid: torch.Tensor, action_count: int) -> dict[str, float]:
        valid_actions = self.actions[valid]
        counts = torch.bincount(valid_actions, minlength=action_count).float()
        entropy = _action_entropy(counts)
        return {
            "debug/n_step_return_mean": float(self.rewards[valid].mean().item()),
            "debug/bootstrap_discount_mean": float(self.discounts[valid].mean().item()),
            "debug/bootstrap_zero_fraction": float(
                (self.discounts[valid] == 0.0).float().mean().item()
            ),
            "debug/action_batch_unique_fraction": float((counts > 0.0).float().mean().item()),
            "debug/action_batch_entropy": float(entropy.item()),
        }


def _action_entropy(counts: torch.Tensor) -> torch.Tensor:
    probabilities = counts / counts.sum().clamp_min(1.0)
    positive = probabilities[probabilities > 0.0]
    entropy = -(positive * positive.log()).sum()
    if len(counts) > 1:
        entropy = entropy / entropy.new_tensor(float(len(counts))).log()
    return entropy


@torch.no_grad()
def demonstration_diagnostics(inputs: ValueObjectiveContext) -> dict[str, float]:
    flags = inputs.metadata.get("demo_flags")
    if flags is None:
        return {}
    valid_demo = inputs.valid & _diagnostic_mask(inputs, flags)
    values = inputs.expected_values.detach()
    if inputs.action_mask is not None:
        values = values.masked_fill(~inputs.action_mask, -torch.inf)
    predictions = values.argmax(dim=-1)
    correct = predictions == inputs.actions
    metrics = {
        "debug/demo_sample_fraction": _mask_fraction(valid_demo, inputs.valid),
        "debug/demo_accuracy": _masked_fraction(correct, valid_demo),
    }
    if valid_demo.any():
        expert = values.gather(-1, inputs.actions.unsqueeze(-1)).squeeze(-1)
        others = values.scatter(-1, inputs.actions.unsqueeze(-1), -torch.inf).amax(dim=-1)
        gaps = (expert - others)[valid_demo]
        finite = gaps[torch.isfinite(gaps)]
        if finite.numel():
            metrics["debug/demo_q_gap_mean"] = float(finite.mean())
            metrics["debug/demo_q_gap_negative_fraction"] = float((finite < 0).float().mean())
    switches = inputs.metadata.get("demonstration_steering_switches")
    if switches is None:
        return metrics
    switch_demo = valid_demo & _diagnostic_mask(inputs, switches)
    metrics.update(_demo_switch_diagnostics(correct, valid_demo, switch_demo))
    return metrics


def _demo_switch_diagnostics(
    correct: torch.Tensor, valid_demo: torch.Tensor, switch_demo: torch.Tensor
) -> dict[str, float]:
    return {
        "debug/demo_steering_switch_fraction": _mask_fraction(switch_demo, valid_demo),
        "debug/demo_steering_switch_accuracy": _masked_fraction(correct, switch_demo),
        "debug/demo_steady_accuracy": _masked_fraction(correct, valid_demo & ~switch_demo),
    }


def _diagnostic_mask(inputs: ValueObjectiveContext, values: object) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=torch.bool, device=inputs.actions.device)
    if tensor.shape == inputs.actions.shape:
        return tensor
    if tensor.shape == inputs.actions.shape[:1]:
        return tensor.unsqueeze(1).expand_as(inputs.actions)
    if tensor.numel() == inputs.actions.numel():
        return tensor.reshape_as(inputs.actions)
    raise ValueError("diagnostic metadata shape does not match actions")


def _mask_fraction(numerator: torch.Tensor, denominator: torch.Tensor) -> float:
    return float(numerator.sum().float().div(denominator.sum().clamp_min(1)).item())


def _masked_fraction(values: torch.Tensor, mask: torch.Tensor) -> float:
    return _mask_fraction(values & mask, mask)
