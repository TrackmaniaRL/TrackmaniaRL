from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.unit.trackmania._lidar_fixtures import _asset
from trackmaniarl.core.config.spec import EvaluationMapSpec, RunSpec
from trackmaniarl.core.runtime.resolution import ResolvedRun
from trackmaniarl.distributed.coordinator.service import Coordinator
from trackmaniarl.distributed.coordinator.types import CoordinatorConfig
from trackmaniarl.distributed.evaluation_contract import validate_scheduled_evaluation
from trackmaniarl.trackmania.environment import OpenPlanetEnvironmentFactory
from trackmaniarl.trackmania.features import LidarFeaturePipeline, TelemetryFeaturePipeline
from trackmaniarl.trackmania.geometry import BoundaryGeometry
from trackmaniarl.trackmania.vision import VisionFeaturePipeline
from trackmaniarl.trackmania.vision.driving import DrivingVisionFeaturePipeline
from trackmaniarl.trackmania.vision.environment import VisionEnvironmentFactory
from trackmaniarl.trackmania.vision.multimodal import LidarVisionFeaturePipeline


def _spec(maps: tuple[EvaluationMapSpec, ...]) -> RunSpec:
    return Mock(
        spec=RunSpec,
        training=SimpleNamespace(evaluate_every_episodes=1),
        evaluation=SimpleNamespace(maps=maps),
    )


def test_coordinator_rejects_multi_map_before_creating_journal(tmp_path: Path) -> None:
    path = _asset(tmp_path)
    item = EvaluationMapSpec(
        id="a",
        geometry_path=path,
        map_path=tmp_path / "trackmaniarl-test.Map.Gbx",
        expected_map_uid="trackmaniarl-test",
    )
    run = Mock(
        spec=ResolvedRun,
        learner=object(),
        environment_factory=object(),
        feature_pipeline=object(),
        base_dir=tmp_path,
        run_dir=tmp_path / "run",
    )
    run.spec = _spec((item, item))
    config = CoordinatorConfig("127.0.0.1:0", "x" * 32, "fingerprint")
    with pytest.raises(ValueError, match="does not support multiple maps"):
        Coordinator(run, config)
    assert not run.run_dir.exists()


def test_scheduled_evaluation_binds_exact_map_before_opening_game_or_camera(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    geometry = _asset(tmp_path)
    map_path = tmp_path / "trackmaniarl-test.Map.Gbx"
    item = EvaluationMapSpec(
        id="a", geometry_path=geometry, map_path=map_path, expected_map_uid="trackmaniarl-test"
    )
    with subtests.test(factory="OpenPlanet"):
        factory = OpenPlanetEnvironmentFactory(
            {"geometry_path": geometry, "expected_map_uid": "trackmaniarl-test"}
        )
        factory.validate_scheduled_evaluation_map(item, TelemetryFeaturePipeline())
        lidar = object.__new__(LidarFeaturePipeline)
        lidar.geometry = BoundaryGeometry(geometry)
        factory.validate_scheduled_evaluation_map(item, lidar)
        lidar.geometry = Mock(spec=BoundaryGeometry, map_uid="other", sha256=lidar.geometry.sha256)
        with pytest.raises(ValueError, match="pipeline geometry differs"):
            factory.validate_scheduled_evaluation_map(item, lidar)
        with pytest.raises(ValueError, match="UID differs"):
            factory.validate_scheduled_evaluation_map(
                item.model_copy(update={"expected_map_uid": "other"}), TelemetryFeaturePipeline()
            )
        wrong_map = tmp_path / "wrong.gbx"
        wrong_map.write_bytes(b"different map")
        with pytest.raises(ValueError, match="checksum"):
            factory.validate_scheduled_evaluation_map(
                item.model_copy(update={"map_path": wrong_map}), TelemetryFeaturePipeline()
            )

    with subtests.test(factory="vision"):
        vision_factory = VisionEnvironmentFactory(
            {"geometry_path": geometry, "expected_map_uid": "trackmaniarl-test"},
            include_telemetry=True,
        )
        pipeline = LidarVisionFeaturePipeline({"geometry_path": geometry})
        validate_scheduled_evaluation(_spec((item,)), vision_factory, pipeline, tmp_path)
        validate_scheduled_evaluation(
            _spec((item,)), vision_factory, VisionFeaturePipeline(), tmp_path
        )
        validate_scheduled_evaluation(
            _spec((item,)), vision_factory, DrivingVisionFeaturePipeline(), tmp_path
        )
        wrong_dir = tmp_path / "wrong"
        wrong_dir.mkdir()
        wrong_geometry = _asset(wrong_dir, lookahead_points=3)
        pipeline.lidar.geometry = BoundaryGeometry(wrong_geometry)
        with pytest.raises(ValueError, match="pipeline geometry differs"):
            validate_scheduled_evaluation(_spec((item,)), vision_factory, pipeline, tmp_path)
        with pytest.raises(ValueError, match="UID differs"):
            validate_scheduled_evaluation(
                _spec((item.model_copy(update={"expected_map_uid": "wrong"}),)),
                vision_factory,
                VisionFeaturePipeline(),
                tmp_path,
            )
