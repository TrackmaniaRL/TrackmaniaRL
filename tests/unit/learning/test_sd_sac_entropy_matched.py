"""Check entropy targets, temperature updates and optimizer state."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from tests.unit.learning._algorithm_fixtures import DiscreteSacModel
from trackmaniarl.algorithms import StableDiscreteSoftActorCritic
from trackmaniarl.algorithms.sd_sac_objectives import entropy_matched_target
from trackmaniarl.algorithms.stable_discrete_soft_actor_critic import _DiscreteActorStep

MATCHED: dict[str, object] = {
    "actor_objective": "soft_q_forward_kl",
    "actor_temperature": "entropy_matched",
    "target_entropy": 0.8,
    "learn_entropy_coefficient": False,
    "backup_entropy_coefficient": 0.0,
    "entropy_penalty_coefficient": 0.0,
    "execution": {"device": "cpu", "torch_threads": 1},
}


def _learner(model: nn.Module, **overrides: object) -> StableDiscreteSoftActorCritic:
    learner = StableDiscreteSoftActorCritic(model, **{**MATCHED, **overrides})
    learner.setup({"seed": 17})
    return learner


def _entropy(logs: torch.Tensor) -> torch.Tensor:
    return -(logs.exp() * logs).sum(1)


def test_random_gap_structures_reach_the_requested_entropy() -> None:
    generator = torch.Generator().manual_seed(43)
    exponents = torch.empty(256, 78, dtype=torch.float64).uniform_(-12, 3, generator=generator)
    values = -(10.0**exponents)
    values[:, 0] = 0.0
    target = entropy_matched_target(values, 0.8)
    assert not bool(target.unreachable.any())
    assert float(target.entropy_error) < 1e-8
    assert float((_entropy(target.log_probabilities) - 0.8).abs().max()) < 1e-8


def test_sd_sac_checkpoint_keeps_temperature_and_optimizer_settings(
    subtests: pytest.Subtests,
) -> None:
    with subtests.test(checkpoint="training", settings="entropy and backup"):
        _check_entropy_and_backup_options()
    with subtests.test(checkpoint="evaluated policy", settings="optimizer rates"):
        _check_evaluated_optimizer_rates()


def _check_entropy_and_backup_options() -> None:
    state = _learner(DiscreteSacModel()).state_dict()
    _learner(DiscreteSacModel()).load_state_dict(state)
    learned = _learner(
        DiscreteSacModel(), actor_temperature="learned", backup_entropy_coefficient=None
    )
    with pytest.raises(ValueError, match="options do not match"):
        learned.load_state_dict(state)
    backup_only = StableDiscreteSoftActorCritic(
        DiscreteSacModel(),
        backup_entropy_coefficient=0.0,
        entropy_penalty_coefficient=0,
        execution={"device": "cpu", "torch_threads": 1},
    )
    backup_only.setup({"seed": 17})
    legacy = dict(backup_only.state_dict())
    del legacy["sd_sac_options"]
    with pytest.raises(ValueError, match="SD-SAC options"):
        backup_only.load_state_dict(legacy)


def _check_evaluated_optimizer_rates() -> None:
    options = {"actor_learning_rate": 9e-4, "entropy_learning_rate": 1e-4}
    learner = StableDiscreteSoftActorCritic(DiscreteSacModel(), **options)
    learner.setup({"seed": 17})
    state = learner.state_dict_for_policy(learner.policy().export_state())
    restored = StableDiscreteSoftActorCritic(DiscreteSacModel(), **options)
    restored.setup({"seed": 17})
    restored.load_state_dict(state)
    assert restored.actor_optimizer.param_groups[0]["lr"] == 9e-4
    assert restored.critic_optimizer.param_groups[0]["lr"] == 3e-4
    assert restored.alpha_optimizer.param_groups[0]["lr"] == 1e-4
    assert restored.state_dict()["sd_sac_options"] == state["sd_sac_options"]


def test_temperature_moves_toward_the_entropy_target(subtests: pytest.Subtests) -> None:
    for entropy in (0.0, 1.0):
        with subtests.test(observed_entropy=entropy):
            learner = StableDiscreteSoftActorCritic(DiscreteSacModel(), target_entropy=0.8)
            learner.setup({"seed": 17})
            initial = float(learner.log_alpha.detach())
            learner._entropy_loss(_DiscreteActorStep(torch.tensor(0.0), torch.tensor([entropy]), 3))
            difference = float(learner.log_alpha.detach()) - initial
            assert difference > 0 if entropy < 0.8 else difference < 0
