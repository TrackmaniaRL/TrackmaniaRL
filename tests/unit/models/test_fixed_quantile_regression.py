from __future__ import annotations

from pathlib import Path

import torch

from tests.unit._composite_value_fixtures import _assert_nested_state_equal, _value_model
from trackmaniarl.algorithms.value_based import DiscreteValueLearner
from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.contracts import PolicyMode
from trackmaniarl.core.data import TrainingBatch
from trackmaniarl.models.contracts import ValuePhase
from trackmaniarl.models.strategies import FixedQuantileStrategy


def test_qr_loss_matches_scalar_pairwise_reference_for_sequence_positions() -> None:
    strategy = FixedQuantileStrategy(4)
    support = strategy.support(torch.zeros(2, 3, 5), ValuePhase.TRAIN, None)
    predictions = torch.linspace(-2, 2, 24).reshape(2, 3, 4).requires_grad_()
    targets = torch.linspace(2, -1, 18).reshape(2, 3, 3)
    references = []
    for batch_index in range(2):
        positions = []
        for time_index in range(3):
            terms = []
            for quantile_index in range(4):
                for target_index in range(3):
                    delta = (
                        targets[batch_index, time_index, target_index]
                        - predictions[batch_index, time_index, quantile_index]
                    )
                    huber = 0.5 * delta.square() if abs(delta) <= 1 else abs(delta) - 0.5
                    tau = (quantile_index + 0.5) / 4
                    weight = abs(tau - float(delta.detach() < 0))
                    terms.append(weight * huber / 3)
            positions.append(torch.stack(terms).sum())
        references.append(torch.stack(positions))
    expected = torch.stack(references)
    actual = strategy.regression_loss(predictions, targets, support)
    torch.testing.assert_close(actual, expected)
    actual_gradient = torch.autograd.grad(actual.sum(), predictions, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected.sum(), predictions)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)


def test_qr_learns_terminal_bandit_and_resumes_after_zstd_roundtrip(tmp_path: Path) -> None:
    def learner() -> DiscreteValueLearner:
        result = DiscreteValueLearner(
            _value_model("qr"),
            learning_rate=0.02,
            target_update_interval=5,
            target_tau=0.0,
            diagnostics_interval_updates=1,
            execution={"device": "cpu", "torch_threads": 2},
        )
        result.setup({"seed": 17})
        return result

    batch = TrainingBatch(
        data={},
        observations=torch.zeros(3, 4),
        actions=torch.arange(3),
        rewards=torch.tensor([-1.0, 0.0, 1.0]),
        next_observations=torch.zeros(3, 4),
        terminated=torch.ones(3, dtype=torch.bool),
        truncated=torch.zeros(3, dtype=torch.bool),
        bootstrap_discounts=torch.zeros(3),
        transition_ids=[10, 11, 12],
    )
    source = learner()
    for _ in range(100):
        metrics, priorities = source.update(batch)
        assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
        assert priorities.transition_ids == batch.transition_ids
        assert metrics["debug/bootstrap_zero_fraction"] == 1.0
    assert source.policy().act(torch.zeros(4), PolicyMode.EVALUATION) == 2
    codec = TorchCheckpointCodec()
    checkpoint = tmp_path / "qr.pt"
    codec.save(source.state_dict(), checkpoint)
    assert checkpoint.read_bytes()[:4] == b"\x28\xb5\x2f\xfd"
    restored = learner()
    restored.load_state_dict(codec.load(checkpoint))
    _assert_nested_state_equal(restored.state_dict(), source.state_dict())
    source_metrics, source_priorities = source.update(batch)
    restored_metrics, restored_priorities = restored.update(batch)
    for name, value in source_metrics.items():
        if not name.startswith("timing/"):
            assert restored_metrics[name] == value
    assert restored_priorities == source_priorities
    _assert_nested_state_equal(restored.state_dict(), source.state_dict())
