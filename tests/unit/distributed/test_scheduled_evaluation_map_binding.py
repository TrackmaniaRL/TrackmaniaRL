from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit.trackmania._lidar_fixtures import _asset
from trackmaniarl.core.spec import EvaluationMapSpec
from trackmaniarl.distributed.coordinator import Coordinator
from trackmaniarl.distributed.coordinator_types import CoordinatorConfig
from trackmaniarl.distributed.evaluation_contract import validate_scheduled_evaluation
from trackmaniarl.trackmania.driving_vision import DrivingVisionFeaturePipeline
from trackmaniarl.trackmania.environment import OpenPlanetEnvironmentFactory
from trackmaniarl.trackmania.features import LidarFeaturePipeline, TelemetryFeaturePipeline
from trackmaniarl.trackmania.geometry import BoundaryGeometry
from trackmaniarl.trackmania.multimodal import LidarVisionFeaturePipeline
from trackmaniarl.trackmania.vision import VisionFeaturePipeline
from trackmaniarl.trackmania.vision_environment import VisionEnvironmentFactory


def _spec(maps: tuple[EvaluationMapSpec, ...], *, scheduled: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        training=SimpleNamespace(evaluate_every_episodes=1 if scheduled else None),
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
    run = SimpleNamespace(
        spec=_spec((item, item)),
        learner=object(),
        environment_factory=object(),
        feature_pipeline=object(),
        base_dir=tmp_path,
        run_dir=tmp_path / "run",
    )
    config = CoordinatorConfig("127.0.0.1:0", "x" * 32, "fingerprint")
    with pytest.raises(ValueError, match="does not support multiple maps"):
        Coordinator(run, config)
    assert not run.run_dir.exists()


def test_openplanet_attests_exact_map_and_rejects_different_identity(tmp_path: Path) -> None:
    geometry = _asset(tmp_path)
    map_path = tmp_path / "trackmaniarl-test.Map.Gbx"
    item = EvaluationMapSpec(
        id="a", geometry_path=geometry, map_path=map_path, expected_map_uid="trackmaniarl-test"
    )
    factory = OpenPlanetEnvironmentFactory(
        {"geometry_path": geometry, "expected_map_uid": "trackmaniarl-test"}
    )
    factory.validate_scheduled_evaluation_map(item, TelemetryFeaturePipeline())
    lidar = object.__new__(LidarFeaturePipeline)
    lidar.geometry = BoundaryGeometry(geometry)
    factory.validate_scheduled_evaluation_map(item, lidar)
    lidar.geometry = SimpleNamespace(map_uid="other", sha256=lidar.geometry.sha256)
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


def test_vision_factory_checks_map_and_lidar_branch_without_opening_capture(tmp_path: Path) -> None:
    geometry = _asset(tmp_path)
    item = EvaluationMapSpec(
        id="a",
        geometry_path=geometry,
        map_path=tmp_path / "trackmaniarl-test.Map.Gbx",
        expected_map_uid="trackmaniarl-test",
    )
    factory = VisionEnvironmentFactory(
        {"geometry_path": geometry, "expected_map_uid": "trackmaniarl-test"},
        include_telemetry=True,
    )
    pipeline = LidarVisionFeaturePipeline({"geometry_path": geometry})
    validate_scheduled_evaluation(_spec((item,)), factory, pipeline, tmp_path)
    validate_scheduled_evaluation(_spec((item,)), factory, VisionFeaturePipeline(), tmp_path)
    validate_scheduled_evaluation(_spec((item,)), factory, DrivingVisionFeaturePipeline(), tmp_path)
    wrong_dir = tmp_path / "wrong"
    wrong_dir.mkdir()
    wrong_geometry = _asset(wrong_dir, lookahead_points=3)
    pipeline.lidar.geometry = BoundaryGeometry(wrong_geometry)
    with pytest.raises(ValueError, match="pipeline geometry differs"):
        validate_scheduled_evaluation(_spec((item,)), factory, pipeline, tmp_path)
    with pytest.raises(ValueError, match="UID differs"):
        validate_scheduled_evaluation(
            _spec((item.model_copy(update={"expected_map_uid": "wrong"}),)),
            factory,
            VisionFeaturePipeline(),
            tmp_path,
        )
