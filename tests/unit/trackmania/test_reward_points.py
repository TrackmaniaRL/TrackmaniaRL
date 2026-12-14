from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trackmaniarl.commands.reward_points import _record_complete_run
from trackmaniarl.core.config.spec import EvaluationMapSpec
from trackmaniarl.trackmania.environment import OpenPlanetEnvironment
from trackmaniarl.trackmania.environment.config import TrackmaniaEnvironmentConfig
from trackmaniarl.trackmania.openplanet_client.telemetry import TelemetryFrame
from trackmaniarl.trackmania.reward.points import RewardPoints, save_reward_points


def test_reward_points_bind_to_local_map_or_live_uid(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    with subtests.test(binding="map checksum"):
        map_path = tmp_path / "campaign1.Map.Gbx"
        map_path.write_bytes(b"map fixture")
        path = tmp_path / "reward.npz"
        points = np.array([[0, 0, 0], [0, 10, 5], [0, 20, 0]], dtype=np.float32)
        save_reward_points(path, points, map_uid="campaign1", map_path=map_path)
        asset = RewardPoints(path, expected_map_uid="campaign1")
        asset.validate_map(map_path)
        assert not hasattr(asset, "left")
        np.testing.assert_allclose(asset.reward_center[[0, -1]], points[[0, -1]])
        config = TrackmaniaEnvironmentConfig(reward_points_path=path, expected_map_uid="campaign1")
        context = OpenPlanetEnvironment._map_context(config, None)
        reward = OpenPlanetEnvironment._create_reward(config, context.geometry)
        reward.reset(points[0], race_time_ms=0.0)
        assert len(context.geometry.reward_center) > 2
        EvaluationMapSpec(
            id="campaign1", map_path=map_path, reward_points_path=path, expected_map_uid="campaign1"
        )
        with pytest.raises(ValueError, match="UID"):
            RewardPoints(path, expected_map_uid="other")
        map_path.write_bytes(b"different map")
        with pytest.raises(ValueError, match="checksum"):
            asset.validate_map(map_path)
        with pytest.raises(FileExistsError):
            save_reward_points(path, points, map_uid="campaign1", map_path=map_path)

    with subtests.test(binding="live UID without map"):
        path = tmp_path / "live.npz"
        save_reward_points(path, np.array([[0, 0, 0], [0, 0, 100]]), map_uid="campaign-uid")
        config = TrackmaniaEnvironmentConfig(
            reward_points_path=path, expected_map_uid="campaign-uid"
        )
        context = OpenPlanetEnvironment._map_context(config, None)
        assert context.expected_map_uid == "campaign-uid"
        context.geometry.validate_map(None)
        EvaluationMapSpec(id="campaign1", reward_points_path=path, expected_map_uid="campaign-uid")
        with pytest.raises(ValueError, match="map_path"):
            EvaluationMapSpec(id="campaign1", geometry_path=path, expected_map_uid="campaign-uid")


class _Frames:
    def __init__(self, rows: list[tuple[float, float, bool]]) -> None:
        self.rows = iter(rows)

    def read_next(self) -> TelemetryFrame:
        time, position, finished = next(self.rows)
        values = np.zeros(33, dtype=np.float32)
        values[2], values[3], values[4] = float(finished), time, position
        return TelemetryFrame(values)


def test_recorder_waits_for_new_start_and_keeps_finish_point() -> None:
    client: Any = _Frames([(40000, 90, False), (0, 0, False), (50, 1, False), (100, 1.1, True)])
    points = _record_complete_run(client, 10)
    np.testing.assert_allclose(points[:, 0], [0, 1, 1.1])
