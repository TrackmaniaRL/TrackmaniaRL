from __future__ import annotations

import argparse
from typing import Any, cast

import pytest
import torch

from trackmaniarl.commands import recovery_finetune_training as training
from trackmaniarl.commands.recovery_finetune import _settings
from trackmaniarl.commands.recovery_finetune_types import _FineTuneSettings, _RecoverySample


def _sample(
    identifier: int = 0,
    **values: float | int,
) -> _RecoverySample:
    return _RecoverySample(
        {"feature": torch.tensor([float(identifier)])},
        int(values.get("action", 0)),
        float(values.get("gate", 1.0)),
        int(values.get("source_action", 0)),
        float(values.get("elapsed_s", 0.0)),
    )


def _settings_namespace(**overrides: int | float) -> argparse.Namespace:
    values: dict[str, int | float] = {
        "updates": 300,
        "batch_size": 128,
        "validation_fraction": 0.25,
        "minimum_gate": 0.01,
        "log_interval": 25,
        "minimum_usable_episodes": 24,
        "minimum_validation_episodes": 6,
        "minimum_gated_samples": 500,
        "minimum_samples_per_episode": 15,
        "maximum_normalized_recovery_time": 80.0,
        "minimum_source_disagreement": 0.05,
        "maximum_source_disagreement": 0.20,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _default_settings(**overrides: int | float) -> _FineTuneSettings:
    return _settings(_settings_namespace(**overrides))


class _MetricLearner:
    def supervised_recovery_metrics(
        self, _observations: Any, actions: torch.Tensor
    ) -> dict[str, float]:
        value = float(actions.float().mean())
        return {"recovery/loss": value, "recovery/action_accuracy": value}

    def supervised_recovery_predictions(self, observations: Any) -> torch.Tensor:
        return torch.zeros(len(observations["feature"]), dtype=torch.int64)


def test_recovery_validation_averages_episodes_equally() -> None:
    failure = (_sample(action=0),)
    successes = tuple(_sample(index, action=1) for index in range(100))

    metrics = training._evaluate_episodes(
        cast(Any, _MetricLearner()), (failure, successes), batch_size=16
    )

    assert metrics is not None
    assert metrics["recovery/action_accuracy"] == pytest.approx(0.5)
    assert metrics["recovery/loss"] == pytest.approx(0.5)


def test_recovery_selection_requires_gain_within_drift_limits(subtests: pytest.Subtests) -> None:
    settings = _default_settings()
    for accuracy, disagreement, expected in (
        (0.80, 0.10, None),
        (0.81, 0.049, None),
        (0.81, 0.05, (0.81, -0.7)),
        (0.81, 0.20, (0.81, -0.7)),
        (0.81, 0.201, None),
    ):
        with subtests.test(accuracy=accuracy, disagreement=disagreement):
            metrics = {
                "recovery/action_accuracy": accuracy,
                "recovery/source_disagreement": disagreement,
                "recovery/loss": 0.7,
            }
            assert training._candidate_score(metrics, 0.80, settings) == expected
