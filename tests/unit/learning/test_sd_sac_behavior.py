from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from tests.unit.learning._algorithm_fixtures import BatchKind, DiscreteSacModel, _batch
from trackmaniarl.algorithms import StableDiscreteSoftActorCritic
from trackmaniarl.algorithms.common.execution import TorchExecutionConfig
from trackmaniarl.algorithms.discrete_sac.config import SDSACOptions
from trackmaniarl.algorithms.sac.support import discrete_batch
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.data import TrainingBatch
from trackmaniarl.models.actors import CategoricalActor


def _learner() -> StableDiscreteSoftActorCritic:
    learner = StableDiscreteSoftActorCritic(
        DiscreteSacModel(), entropy_penalty_reference="behavior"
    )
    learner.setup({"seed": 17})
    return learner


def test_entropy_penalty_uses_stored_behavior_and_has_the_expected_gradient() -> None:
    learner = _learner()
    entropy = torch.tensor([0.25, 0.75], requires_grad=True)
    old = torch.tensor([0.5, 1.0], requires_grad=True)
    batch = replace(_batch(BatchKind.DISCRETE), metadata={"behavior_entropies": old})
    prepared = discrete_batch(learner._batch(batch))
    with patch.object(learner.target_model.actor, "probabilities", side_effect=AssertionError):
        penalty = learner._entropy_penalty(prepared, entropy)
        penalty.backward()

    assert float(penalty.detach()) == pytest.approx(0.0625)
    assert torch.allclose(entropy.grad, torch.tensor([-0.25, -0.25]))
    assert old.grad is None


def test_behavior_entropy_survives_replay_checkpoint_and_matches_sample_ids() -> None:
    from trackmaniarl.core.data import BatchRequest, Transition
    from trackmaniarl.core.replay import InMemoryReplayStore, UniformSampler
    from trackmaniarl.core.runtime.components import IdentityFeaturePipeline
    from trackmaniarl.distributed.coordinator.ingestion.rollouts import replay_info_for_transition

    store = InMemoryReplayStore(capacity=8)
    for i in range(8):
        store.append(
            Transition(
                i,
                0,
                1.0,
                i + 1,
                True,
                False,
                info=replay_info_for_transition(
                    {"_trackmaniarl_behavior_entropy": i / 8, "unneeded_diagnostic": 123}
                ),
                episode_id=str(i),
                step=0,
            )
        )
    restored = InMemoryReplayStore(capacity=8)
    restored.load_state_dict(store.state_dict())
    batch = UniformSampler(IdentityFeaturePipeline(), seed=17).sample(restored, BatchRequest(4))

    assert torch.equal(batch.metadata["behavior_entropies"], torch.tensor(batch.transition_ids) / 8)


def _soft_values() -> torch.Tensor:
    # Two states: wait costs 0.1; advance reaches the next state then the goal.
    # Solve the optimal entropy-regularized Bellman equations independently.
    values = torch.zeros(2, dtype=torch.float64)
    for _ in range(300):
        q = torch.stack(
            [
                torch.tensor([-0.1, -0.1]) + 0.9 * values,
                torch.stack((-0.01 + 0.9 * values[1], values.new_tensor(1.0))),
            ],
            dim=1,
        )
        values = 0.05 * torch.logsumexp(q / 0.05, dim=1)
    return q.float()


def _goal_learner(options: SDSACOptions) -> StableDiscreteSoftActorCritic:
    model = nn.Module()
    model.actor = CategoricalActor(nn.Identity(), 2, 2)
    model.q1, model.q2 = nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False)
    for parameter in model.parameters():
        nn.init.zeros_(parameter)
    learner = StableDiscreteSoftActorCritic(
        model,
        execution=TorchExecutionConfig(device="cpu", torch_threads=1),
        learning_rate=0.03,
        target_tau=0.1,
        learn_entropy_coefficient=False,
        entropy_penalty_coefficient=0,
        **options,
    )
    learner.setup({"seed": 17})
    return learner


def _goal_transitions() -> TrainingBatch:
    return TrainingBatch(
        data={},
        observations=torch.eye(2).repeat_interleave(2, dim=0),
        actions=torch.tensor([0, 1, 0, 1]),
        rewards=torch.tensor([-0.1, -0.01, -0.1, 1.0]),
        next_observations=torch.eye(2)[torch.tensor([0, 1, 1, 0])],
        terminated=torch.tensor([False, False, False, True]),
        # A collection time limit must still bootstrap from the final observation.
        truncated=torch.tensor([True, False, False, False]),
        bootstrap_discounts=torch.tensor([0.9, 0.9, 0.9, 0.0]),
        transition_ids=list(range(4)),
    )


def test_sd_sac_learns_to_advance_to_a_delayed_goal(subtests: pytest.Subtests) -> None:
    cases = {
        "sac": SDSACOptions(actor_objective="sac", entropy_coefficient=0.05),
        "forward KL": SDSACOptions(actor_objective="soft_q_forward_kl", entropy_coefficient=0.05),
        "entropy matched": SDSACOptions(
            actor_objective="soft_q_forward_kl",
            actor_temperature="entropy_matched",
            target_entropy=0.1,
            backup_entropy_coefficient=0.0,
        ),
    }
    for objective, options in cases.items():
        with subtests.test(objective=objective):
            learner = _goal_learner(options)
            batch = _goal_transitions()
            for _ in range(256):
                learner.update(batch)
            policy = learner.policy()
            states = torch.eye(2)
            assert [policy.act(state, PolicyMode.EVALUATION) for state in states] == [1, 1]
            if options.get("actor_temperature") == "entropy_matched":
                _check_matched_backup_and_resume(learner, options, batch)
            else:
                _check_soft_values(learner, states)


def _check_soft_values(learner: StableDiscreteSoftActorCritic, states: torch.Tensor) -> None:
    oracle = _soft_values()
    for critic in (learner.model.q1, learner.model.q2):
        actual = critic(states).detach()
        torch.testing.assert_close(actual, oracle, atol=0.015, rtol=0)
        assert actual[0, 0].item() > 0.6
        assert actual[1, 1].item() == pytest.approx(1.0, abs=0.01)


def _check_matched_backup_and_resume(
    learner: StableDiscreteSoftActorCritic, options: SDSACOptions, batch: TrainingBatch
) -> None:
    model = learner.model
    next_states = batch.next_observations
    with torch.no_grad():
        logs = model.actor.log_probabilities(next_states)
        next_values = (
            logs.exp() * (0.5 * model.q1(next_states) + 0.5 * model.q2(next_states))
        ).sum(1)
        bellman = batch.rewards + batch.bootstrap_discounts * next_values
        for critic in (model.q1, model.q2):
            actual = critic(batch.observations).gather(1, batch.actions[:, None]).flatten()
            torch.testing.assert_close(actual, bellman, atol=0.025, rtol=0)
    restored = _goal_learner(options)
    restored.load_state_dict(deepcopy(learner.state_dict()))
    expected_metrics, expected_priorities = learner.update(batch)
    actual_metrics, actual_priorities = restored.update(batch)
    assert actual_metrics == pytest.approx(expected_metrics)
    assert actual_priorities.priorities == pytest.approx(expected_priorities.priorities)
    for name, value in learner.model.state_dict().items():
        torch.testing.assert_close(restored.model.state_dict()[name], value, rtol=0, atol=0)
