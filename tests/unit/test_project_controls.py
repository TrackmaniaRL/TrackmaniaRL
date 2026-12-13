"""Verify generated projects before dependency installation or live input."""

import tomllib
from pathlib import Path

import pytest

from trackmaniarl.commands.parser import entrypoint
from trackmaniarl.core.spec import RunSpec
from trackmaniarl.project.scaffold import create_project
from trackmaniarl.trackmania.environment_config import TrackmaniaEnvironmentConfig


def _check_driver_free(project: Path) -> None:
    metadata = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    assert not any("vgamepad" in item.lower() for item in metadata["project"]["dependencies"])
    sources = metadata["tool"]["uv"]["sources"]
    assert "vgamepad" not in sources
    assert sources["torch"] == {"index": "pytorch-cpu"}


def test_keyboard_project_uses_digital_controls_for_every_profile(tmp_path: Path) -> None:
    project = tmp_path / "my-agent"
    entrypoint(
        [
            "init",
            str(project),
            "--template",
            "trackmania",
            "--control",
            "keyboard",
            "--device",
            "cpu",
        ]
    )
    _check_driver_free(project)
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert "analog" in readme
    assert "rumble" in readme
    assert readme.index("ViGEmBus") < readme.index("uv sync")
    profiles = list(project.glob("run*.yaml"))
    assert {
        "run.yaml",
        "run-graph-qr-v1.yaml",
        "run-graph-iqn-v1.yaml",
        "run-bc-vision.yaml",
        "run-bc-lidar.yaml",
        "run-q.yaml",
        "run-qr.yaml",
        "run-iqn.yaml",
        "run-fqf.yaml",
        "run-ppo-lidar-vision.yaml",
    } <= {path.name for path in profiles}
    for path in profiles:
        components = RunSpec.from_yaml(path).components
        assert components.environment is not None
        config = TrackmaniaEnvironmentConfig.model_validate(components.environment.kwargs["config"])
        assert config.control_backend == config.restart_input == "keyboard", path.name
        assert not config.demonstration_control_aggregation
        assert config.steering_curve_path is None
        assert components.learner.kwargs["execution"]["device"] == "cpu"


def test_trackmania_default_preserves_pinned_gamepad_and_warns_before_sync(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = tmp_path / "my-agent"
    entrypoint(["init", str(project), "--template", "trackmania", "--device", "cpu"])
    output = capsys.readouterr().out
    assert output.index("ViGEmBus") < output.index("uv sync")
    metadata = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    assert any(item.startswith("vgamepad") for item in metadata["project"]["dependencies"])
    assert len(metadata["tool"]["uv"]["sources"]["vgamepad"]["rev"]) == 40
    readme = (project / "README.md").read_text(encoding="utf-8")
    assert readme.index("ViGEmBus") < readme.index("uv sync")
    assert "--control keyboard" in readme
    environment = RunSpec.from_yaml(project / "run.yaml").components.environment
    assert environment is not None
    config = TrackmaniaEnvironmentConfig.model_validate(environment.kwargs["config"])
    assert config.control_backend == config.restart_input == "gamepad"
    assert config.demonstration_control_aggregation


def test_default_starter_has_no_virtual_controller(tmp_path: Path) -> None:
    project = create_project(tmp_path / "demo", "demo")
    _check_driver_free(project)
    assert "ViGEmBus" not in (project / "README.md").read_text(encoding="utf-8")


def test_invalid_control_fails_before_writing(tmp_path: Path) -> None:
    target = tmp_path / "oops"
    with pytest.raises(ValueError, match="control"):
        create_project(target, "oops", template="trackmania", control="typo")
    assert not target.exists()
