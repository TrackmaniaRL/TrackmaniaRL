"""Exercise native map and storage checks without starting a provider."""

import errno
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.unit.trackmania._lidar_fixtures import _asset
from trackmaniarl.core.config.spec import EvaluationMapSpec
from trackmaniarl.experiments.full_qr import campaign_launcher
from trackmaniarl.trackmania.native_headless.config import NativeRuntimeConfig
from trackmaniarl.trackmania.native_headless.full_qr import factory as factory_module
from trackmaniarl.trackmania.native_headless.training.storage import TrainingStorageError
from trackmaniarl.trackmania.reward.config import RewardConfig


@pytest.fixture
def factory_and_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[factory_module.FullQrEnvironmentFactory, EvaluationMapSpec]:
    geometry = _asset(tmp_path)
    map_path = tmp_path / "trackmaniarl-test.Map.Gbx"
    instance = object.__new__(factory_module.FullQrEnvironmentFactory)
    instance._geometry_path = geometry
    instance._map_uid = "trackmaniarl-test"
    instance._runtime = NativeRuntimeConfig(
        runtime_root=tmp_path / "runtime",
        trace_dir=tmp_path / "trace",
        work_dir=tmp_path / "work",
        asset_manifest=tmp_path / "manifest",
    )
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


def test_native_preflight_before_provider(
    factory_and_map: tuple[factory_module.FullQrEnvironmentFactory, EvaluationMapSpec],
    subtests: pytest.Subtests,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory, spec = factory_and_map
    tmp_path = factory._archive_root.parent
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

    before = set(tmp_path.iterdir())
    for root in (factory._runtime.trace_dir, factory._archive_root):
        with subtests.test(unsupported=root.name), monkeypatch.context() as patch:
            _reject_links_under(patch, root)
            with pytest.raises(TrainingStorageError, match="hard links") as failure:
                factory.create(seed=17, evaluation_map=spec)
            assert str(root) in str(failure.value)
            factory._create_provider.assert_not_called()
            factory._source_class.assert_not_called()
            assert set(tmp_path.iterdir()) == before

    assert factory.create(seed=17, evaluation_map=spec) == "environment"
    factory._source_class.assert_called_once()
    factory._create_provider.assert_called_once()
    assert set(tmp_path.iterdir()) == before
    _check_campaign_publication(tmp_path, monkeypatch, subtests)


def _reject_links_under(patch: pytest.MonkeyPatch, root: Path) -> None:
    link = os.link

    def unsupported(stage: Path, target: Path) -> None:
        assert stage.is_file()
        assert stage.parent == target.parent
        if target.is_relative_to(root):
            raise OSError(errno.EOPNOTSUPP, "hard links unsupported")
        link(stage, target)

    patch.setattr(os, "link", unsupported)


def _check_campaign_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    campaign, trace, archives = (tmp_path / name for name in ("pilot", "trace", "archives"))
    campaign.mkdir()
    archives.mkdir()
    evidence = archives / "previous"
    evidence.write_bytes(b"untouched")
    worker = Mock(
        worker_name="learner",
        endpoint="127.0.0.1:0",
        directory=campaign,
        artifact_root=tmp_path / "artifacts",
    )
    worker.token_path.stat.return_value.st_mode = 0o600
    spec = worker.validate.return_value
    spec.run_id = "fresh"
    spec.components.environment.kwargs = {
        "config": {"runtime": {"trace_dir": str(trace)}, "trace_archive_root": str(archives)}
    }
    executable = Path(sys.executable)
    settings = campaign_launcher.LaunchSettings(worker, executable, executable, 1)
    monkeypatch.setattr(campaign_launcher, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(campaign_launcher, "_storage", Mock())
    for root in (campaign, trace, archives):
        with subtests.test(campaign_volume=root.name), monkeypatch.context() as patch:
            _reject_links_under(patch, root)
            with pytest.raises(TrainingStorageError, match="hard links") as failure:
                settings.preflight()
            assert str(root) in str(failure.value)
            assert list(campaign.iterdir()) == []
            assert list(archives.iterdir()) == [evidence]
            assert evidence.read_bytes() == b"untouched"
            assert not trace.exists()
