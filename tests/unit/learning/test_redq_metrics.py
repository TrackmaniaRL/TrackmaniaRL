from statistics import mean

import pytest

from tests.unit.learning._algorithm_fixtures import BatchKind, RedqModel, _batch
from trackmaniarl.algorithms import RandomizedEnsembleSAC
from trackmaniarl.distributed.coordinator.support import _MetricAccumulator


def test_actor_loss_uses_only_completed_optimizer_steps() -> None:
    learner = RandomizedEnsembleSAC(RedqModel(), policy_update_interval=4)
    learner.setup({"seed": 17})
    batch = _batch(BatchKind.CONTINUOUS)
    log = _MetricAccumulator()
    steps = 0
    for window in (2, 5, 5):
        losses = []
        for _ in range(window):
            steps += 1
            metrics, _ = learner.update(batch)
            log.add(metrics)
            if steps % 4 == 0:
                losses.append(metrics["loss/actor"])
            else:
                assert "loss/actor" not in metrics
        summary = log.flush()
        assert summary["critic_updates"] == window
        assert summary["actor_updates"] == len(losses)
        if losses:
            assert summary["loss/actor"] == pytest.approx(mean(losses))
            assert summary["loss/actor_per_update"] == pytest.approx(mean(losses))
        else:
            assert "loss/actor" not in summary
            assert "loss/actor_per_update" not in summary
    assert next(iter(learner.actor_optimizer.state.values()))["step"] == 3
    assert next(iter(learner.critic_optimizer.state.values()))["step"] == 12
