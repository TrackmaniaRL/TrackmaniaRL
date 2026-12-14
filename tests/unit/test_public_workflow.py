"""Public project and benchmark contracts that must work without local game assets."""

from __future__ import annotations

from pathlib import Path

import pytest

import trackmaniarl
from trackmaniarl.commands.evaluation import _benchmark_spec
from trackmaniarl.commands.parser import build_parser
from trackmaniarl.core.checkpoints.schema import training_learner_state
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.project.scaffold import create_project


def test_generated_own_map_project_and_recording_cli(tmp_path: Path) -> None:
    project = create_project(tmp_path / "agent", "agent", template="trackmania")
    config = project / "run.yaml"
    spec = RunSpec.from_yaml(config)
    assert trackmaniarl.RunSpec is RunSpec
    assert spec.evaluation is not None
    assert spec.evaluation.target_median_s is None
    assert "REPLACE_WITH_YOUR_MAP_UID" in config.read_text()
    args = build_parser().parse_args(
        [
            "benchmark",
            str(config),
            "policy.pt",
            "--record",
            "all.mkv",
            "--trials",
            "30",
        ]
    )
    first, suite = _benchmark_spec(args)
    second, _ = _benchmark_spec(args)
    assert first.run_id != second.run_id != spec.run_id
    assert suite.trials_per_map == 30
    assert args.record == Path("all.mkv")


def test_training_checkpoint_does_not_accept_legacy_schema() -> None:
    with pytest.raises(ValueError, match="unsupported training checkpoint schema"):
        training_learner_state({"schema_version": "1.0", "learner": {}})
    assert training_learner_state({"schema_version": "2.0", "learner": {}}) == {}


def test_project_rejects_directory_escape_before_writing(tmp_path: Path) -> None:
    target = tmp_path / "project"
    with pytest.raises(ValueError, match="Project package"):
        create_project(target, "../escape")
    assert not target.exists()
    assert not list(tmp_path.iterdir())
