"""Release contracts for the offline boundary lidar geometry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tests.unit.trackmania._lidar_fixtures import _asset
from trackmaniarl.core.config.spec import EvaluationMapSpec
from trackmaniarl.trackmania.features import LidarFeaturePipeline
from trackmaniarl.trackmania.features.lidar_config import LidarFeatureConfig
from trackmaniarl.trackmania.geometry import BoundaryGeometry, build_geometry_asset
from trackmaniarl.trackmania.geometry.types import GeometryBuildRequest
from trackmaniarl.trackmania.reward.points import save_reward_points


def _raw_observation() -> np.ndarray:
    observation = np.zeros(33, dtype=np.float32)
    observation[4:7] = [0, 0, 0]
    observation[10:13] = [1, 0, 0]
    observation[7], observation[16], observation[17] = 20.0, 40.0, 5_000.0
    observation[30] = -0.5
    return observation


def _pace_reference(tmp_path: Path, geometry: BoundaryGeometry) -> tuple[np.ndarray, Path]:
    frames = np.zeros((geometry.recorded_count, 33), dtype=np.float32)
    frames[:, 3] = np.linspace(0.0, 5_000.0, geometry.recorded_count)
    frames[:, 4:7] = geometry.racing_line
    frames[:, 16] = np.linspace(20.0, 40.0, geometry.recorded_count)
    frames[-1, 2] = 1.0
    path = tmp_path / "pace.npz"
    np.savez_compressed(
        path,
        map_uid=np.asarray(geometry.map_uid),
        geometry_sha256=np.asarray(geometry.sha256),
        frames=frames,
        finish_time_s=np.asarray(5.0),
    )
    return frames, path


def _pace_pipeline(asset: Path, pace: Path) -> LidarFeaturePipeline:
    return LidarFeaturePipeline(
        LidarFeatureConfig(
            asset,
            expected_map_uid="trackmaniarl-test",
            include_track_relative=True,
            use_racing_line=True,
            pace_reference_path=pace,
            include_racing_line_channels=True,
            include_finish_channels=True,
            include_dynamics=True,
            include_goal_features=True,
        )
    )


def test_lidar_pipeline_validates_schema_and_builds_masked_local_observation(
    tmp_path: Path,
) -> None:
    pipeline = LidarFeaturePipeline(
        LidarFeatureConfig(_asset(tmp_path), expected_map_uid="trackmaniarl-test")
    )
    observation = _raw_observation()
    output = pipeline.transform_observation(observation)
    assert output["lidar"].shape == (4, 60)
    assert output["lidar_mask"].shape == (60,)
    assert output["telemetry"].shape == (20,)
    assert torch.allclose(output["telemetry"][[4, 7, 8, 17]], torch.tensor([0.25, 0.5, 0.5, -0.5]))
    assert bool(output["lidar_mask"].all())
    assert pipeline.transform_observation(output)["lidar"].shape == (4, 60)
    with pytest.raises(ValueError, match="33 fields"):
        pipeline.transform_observation(np.zeros(32, dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        pipeline.transform_observation(np.full(33, np.nan, dtype=np.float32))


def test_lidar_exposes_racing_line_pace_dynamics_and_finish_gate(tmp_path: Path) -> None:
    asset = _asset(tmp_path, lookahead_points=60)
    geometry = BoundaryGeometry(asset)
    frames, pace = _pace_reference(tmp_path, geometry)
    pipeline = _pace_pipeline(asset, pace)
    observation = frames[-1].copy()
    observation[10] = 1.0
    prepared = pipeline.transform_observation(observation)

    assert prepared["lidar"].shape == (8, 60)
    assert prepared["telemetry"].shape == (49,)
    assert prepared["lidar"][6].max() > 0.8
    assert prepared["lidar"][7].max() == pytest.approx(1.0)
    assert prepared["telemetry"][27:31].tolist() == pytest.approx([0.5] * 4, abs=0.03)
    assert prepared["telemetry"][-1] == pytest.approx(1.0)


def test_reward_points_follow_current_geometry_across_map_switches(tmp_path: Path) -> None:
    geometry_a = _asset(tmp_path)
    map_a = tmp_path / "trackmaniarl-test.Map.Gbx"
    map_b = tmp_path / "other.Map.Gbx"
    map_b.write_bytes(b"another-map")
    geometry_b = build_geometry_asset(
        GeometryBuildRequest(
            tmp_path / "other.npz",
            tmp_path / "left.npy",
            tmp_path / "right.npy",
            "other-map",
            map_b,
        )
    )
    points = np.asarray([[0, 0, 0], [10, 0, 0]], dtype=np.float32)
    rewards_a = save_reward_points(
        tmp_path / "a-rewards.npz", points, map_uid="trackmaniarl-test", map_path=map_a
    )
    rewards_b = save_reward_points(
        tmp_path / "b-rewards.npz", points, map_uid="other-map", map_path=map_b
    )
    spec_a = EvaluationMapSpec(
        id="a", map_path=map_a, reward_points_path=rewards_a, expected_map_uid="trackmaniarl-test"
    )
    spec_b = EvaluationMapSpec(
        id="b", map_path=map_b, reward_points_path=rewards_b, expected_map_uid="other-map"
    )
    spec_geometry_b = EvaluationMapSpec(
        id="b-geometry", map_path=map_b, geometry_path=geometry_b, expected_map_uid="other-map"
    )
    pipeline = LidarFeaturePipeline({"geometry_path": str(geometry_a)})
    pipeline.set_evaluation_map(spec_a)
    pipeline.set_evaluation_map(spec_geometry_b)
    with pytest.raises(ValueError, match="map UID"):
        pipeline.set_evaluation_map(spec_a)
    assert pipeline.geometry.path == geometry_b
    pipeline.set_evaluation_map(spec_b)
    assert pipeline.geometry.path == geometry_b


def test_bounded_lidar_retains_subsample_motion_without_banking_idle_time(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    asset = _asset(tmp_path)
    for interval_ms in (10, 20, 50):
        with subtests.test(interval_ms=interval_ms):
            _assert_bounded_progress(asset, interval_ms)


def _assert_bounded_progress(asset: Path, interval_ms: int) -> None:
    pipeline = LidarFeaturePipeline(LidarFeatureConfig(asset, limit_progress_by_kinematics=True))
    raw = _raw_observation()
    for time_ms in range(0, 401, interval_ms):
        raw[3], raw[4] = time_ms, time_ms * 0.02
        pipeline.transform_observation(raw)
        assert pipeline._progress_index == time_ms // 100
    pipeline.reset_episode()
    for time_ms in range(0, 1001, interval_ms):
        raw[3], raw[4] = time_ms, 0
        pipeline.transform_observation(raw)
        assert pipeline._progress_index == 0
    for time_ms in range(1010, 1210, 10):
        raw[3], raw[4] = time_ms, 8
        pipeline.transform_observation(raw)
        assert pipeline._progress_index == 0
    for step in range(1, 7):
        raw[3], raw[4] = 1200 + step * 10, 8 - step
        pipeline.transform_observation(raw)
        assert pipeline._progress_index == 0
