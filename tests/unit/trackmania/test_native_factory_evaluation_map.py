"""Native map binding is checked before a provider is created, without starting it."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.unit.trackmania._lidar_fixtures import _asset
from trackmaniarl.core.spec import EvaluationMapSpec
from trackmaniarl.trackmania.native_headless.full_qr import factory as factory_module
from trackmaniarl.trackmania.reward_config import RewardConfig


@pytest.fixture
def factory_and_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[factory_module.FullQrEnvironmentFactory, EvaluationMapSpec]:
    geometry = _asset(tmp_path)
    map_path = tmp_path / "trackmaniarl-test.Map.Gbx"
    instance = object.__new__(factory_module.FullQrEnvironmentFactory)
    instance._geometry_path = geometry
    instance._map_uid = "trackmaniarl-test"
    instance._runtime = Mock(trace_dir=tmp_path / "trace", work_dir=tmp_path / "work")
    instance._manifest_sha = "ignored"
    instance._reward_reference = None
    instance._archive_root = tmp_path / "archives"
    instance._keep_archives = 1
    instance._driver_episode_limit = 1
    instance._episode_reserve = 1
    instance._reward = RewardConfig(maximum_race_time_s=150)
    instance._source_class = Mock(return_value=object())
    instance._source_kwargs = {}
    instance._pipeline_spec = None
    monkeypatch.setattr(instance, "_create_provider", Mock(return_value=object()))
    monkeypatch.setattr(instance, "_create_environment", Mock(return_value="environment"))
    monkeypatch.setattr(
        factory_module, "verify_bound_assets", lambda *_: SimpleNamespace(paths={"map": map_path})
    )
    spec = EvaluationMapSpec(
        id="map", map_path=map_path, geometry_path=geometry, expected_map_uid="trackmaniarl-test"
    )
    return instance, spec


def test_rejects_wrong_map_binding_before_provider(
    factory_and_map: tuple[factory_module.FullQrEnvironmentFactory, EvaluationMapSpec],
    tmp_path: Path,
    subtests: pytest.Subtests,
) -> None:
    factory, spec = factory_and_map
    assert isinstance(factory._create_provider, Mock)
    other = tmp_path / "other"
    other.write_bytes(b"different map or geometry")
    for field, value in (("expected_map_uid", "other-map"), ("geometry_path", other)):
        with subtests.test(field=field):
            wrong = spec.model_copy(update={field: value})
            with pytest.raises(ValueError, match=r"pinned map and geometry|checksum"):
                factory.create(seed=17, evaluation_map=wrong)
            factory._create_provider.assert_not_called()
            factory._source_class.assert_not_called()
