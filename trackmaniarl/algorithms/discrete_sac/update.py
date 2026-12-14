"""Per-update statistics and replay priorities for discrete SAC."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch

from trackmaniarl.core.data import PriorityUpdate, TransitionId


@dataclass(frozen=True, slots=True)
class CriticStep:
    loss: torch.Tensor
    q1: torch.Tensor
    q2: torch.Tensor
    targets: torch.Tensor
    diagnostics: Mapping[str, torch.Tensor] = field(default_factory=dict)
    action_count: int = 0


@dataclass(frozen=True, slots=True)
class ActorStep:
    loss: torch.Tensor
    entropy: torch.Tensor
    action_count: int
    diagnostics: Mapping[str, torch.Tensor] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DiscreteUpdate:
    critic: CriticStep
    actor: ActorStep
    alpha_loss: torch.Tensor
    alpha: torch.Tensor
    alpha_used: torch.Tensor

    def result(
        self, transition_ids: Sequence[TransitionId]
    ) -> tuple[Mapping[str, float], PriorityUpdate]:
        # Absolute residuals must be taken before averaging the twin critics.
        # Otherwise q1 = target + e, q2 = target - e gives priority zero even
        # though both regressions are wrong.
        q1, q2 = self.critic.q1.detach(), self.critic.q2.detach()
        targets = self.critic.targets.detach()
        residuals = torch.stack((q1 - targets, q2 - targets))
        mean_absolute = residuals.abs().mean(0)
        mean_residual = 0.5 * (q1 + q2) - targets
        metrics = {
            "loss/actor": float(self.actor.loss.item()),
            "loss/critic": float(self.critic.loss.item()),
            "loss/entropy": float(self.alpha_loss.item()),
            "state/alpha": float(self.alpha.item()),
            "state/alpha_used": float(self.alpha_used.item()),
            "policy/entropy": float(self.actor.entropy.detach().mean().item()),
            "critic/q1_mean": float(q1.mean().item()),
            "critic/q2_mean": float(q2.mean().item()),
            "critic/target_mean": float(targets.mean().item()),
            "critic/disagreement": float((q1 - q2).abs().mean().item()),
            "critic/td_rmse": float(mean_residual.square().mean().sqrt().item()),
            "critic/td_bias": float(mean_residual.mean().item()),
            "critic/twin_td_mae": float(mean_absolute.mean().item()),
            "critic/twin_td_rmse": float(residuals.square().mean().sqrt().item()),
            "critic/priority_cancellation_fraction": float(
                ((residuals[0] > 0) & (residuals[1] < 0) | (residuals[0] < 0) & (residuals[1] > 0))
                .float()
                .mean()
                .item()
            ),
            **{key: float(value.item()) for key, value in self.actor.diagnostics.items()},
            **{key: float(value.item()) for key, value in self.critic.diagnostics.items()},
        }
        return metrics, PriorityUpdate(transition_ids, mean_absolute.detach().cpu().tolist())
