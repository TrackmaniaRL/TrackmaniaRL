from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from trackmaniarl.commands import recovery_finetune_data as data_builder
from trackmaniarl.commands.recovery_finetune import (
    _model_actions,
    _RecoveryEpisode,
    _settings,
)
from trackmaniarl.commands.recovery_finetune_types import (
    _FineTuneSettings,
    _RecoverySample,
)
from trackmaniarl.trackmania.environment import TrackmaniaEnvironmentConfig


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


def _episode(
    path: str,
    sample_count: int = 0,
    **values: float | tuple[int, int, int],
) -> _RecoveryEpisode:
    samples = tuple(_sample(index) for index in range(sample_count))
    normalized_time_s = float(values.get("normalized_time_s", 0.0))
    stratum = cast(tuple[int, int, int], values.get("stratum", (0, 0, 0)))
    return _RecoveryEpisode(Path(path), samples, 40.0, normalized_time_s, stratum)


def _stratified_episodes(
    count: int, sample_count: int = 0, *, prefix: str = "episode"
) -> tuple[_RecoveryEpisode, ...]:
    cells = tuple(product(range(3), repeat=2))
    return tuple(
        _episode(
            f"{prefix}-{index}.npz",
            sample_count,
            stratum=(*cells[index % len(cells)], (index // len(cells)) % 2),
        )
        for index in range(count)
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


def test_recovery_actions_map_canonical_ids_into_compact_model_space(
    subtests: pytest.Subtests,
) -> None:
    with subtests.test(case="map compact indices"):
        config = TrackmaniaEnvironmentConfig(
            geometry_path=Path("geometry.npz"),
            expected_map_uid="map",
            compact_action_ids=(3, 39, 75),
        )
        actions = _model_actions(np.asarray([75, 3, 39]), config, action_count=3)
        np.testing.assert_array_equal(actions, np.asarray([2, 0, 1]))
    with subtests.test(case="reject excluded action"):
        config = TrackmaniaEnvironmentConfig(
            geometry_path=Path("geometry.npz"),
            expected_map_uid="map",
            compact_action_ids=(3, 75),
        )
        with pytest.raises(ValueError, match="excluded"):
            _model_actions(np.asarray([39]), config, action_count=2)


def test_recovery_build_splits_and_records_only_usable_episode_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episodes = _stratified_episodes(24, 21)
    supplied = (*tuple(episode.path for episode in episodes), Path("rejected.npz"))
    monkeypatch.setattr(data_builder, "_usable_episodes", lambda *_args: episodes)
    context = cast(Any, SimpleNamespace(learner=SimpleNamespace(seed=17)))

    data = data_builder._build_recovery_data(supplied, context, _default_settings())

    assert data.train_episodes == 18
    assert data.validation_episodes == 6
    assert len(data.train) + len(data.validation) == 504
    assert set(data.paths) == {episode.path for episode in episodes}
    assert Path("rejected.npz") not in data.paths
