"""A single-map benchmark should produce all evidence needed for a report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tests.integration.runtime.core_runtime_support import runtime_spec
from tests.integration.trackmania.test_evaluation_provenance import _ScenarioEnvironment
from trackmaniarl.commands.evaluation import _evaluate_checkpoint
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.evaluation.artifacts import BenchmarkRun, load_benchmark_trials
from trackmaniarl.trackmania.geometry import file_sha256
from trackmaniarl.trackmania.reward.points import save_reward_points


class BenchmarkFactory:
    def __init__(self, config: dict[str, float]) -> None:
        self.config = config

    def create(self, *, seed: int, evaluation_map: object) -> _ScenarioEnvironment:
        return _ScenarioEnvironment("finished")


def test_benchmark_files_can_be_verified_without_editing_them(tmp_path: Path) -> None:
    reward = save_reward_points(
        tmp_path / "reward.npz", np.array([[0, 0, 0], [10, 0, 0]]), map_uid="uid"
    )
    config = runtime_spec(tmp_path).model_dump(mode="json")
    config["components"]["environment"] = {
        "class_path": f"{__name__}:BenchmarkFactory",
        "kwargs": {"config": {"maximum_race_time_s": 40}},
    }
    config["components"]["evaluator"] = {
        "class_path": "trackmaniarl.trackmania.evaluation:TrackmaniaEvaluator"
    }
    config["evaluation"] = {
        "name": "single",
        "version": "1",
        "maps": [{"id": "test", "expected_map_uid": "uid", "reward_points_path": reward}],
        "trials_per_map": 1,
    }
    run = resolve_run(RunSpec.model_validate(config), base_dir=tmp_path)
    checkpoint = tmp_path / "example.pt"
    try:
        run.checkpoint_codec.save(
            {
                "schema_version": "2.0",
                "learner": run.learner.state_dict(),
                "training_run_id": "a" * 32,
                "training_seed": 71,
                "counters": {"updates": 17, "transitions": 64},
                "run_fingerprint": "training",
            },
            checkpoint,
        )
        _evaluate_checkpoint(run, checkpoint)
    finally:
        run.logger.close()

    def artifact(path: Path) -> dict[str, str]:
        return {"path": str(path), "sha256": file_sha256(path)}

    attempts = run.run_dir / "manifest-attempts.jsonl"
    snapshot = json.loads(attempts.read_text(encoding="utf-8"))["source_provenance"]
    row = {
        "run_id": run.spec.run_id,
        "map_id": "test",
        "map_uid": "uid",
        "training_seed": 71,
        "training_run_id": "a" * 32,
        "timeout_s": 40,
        "expected_trials": 1,
        "evaluation": artifact(run.run_dir / "evaluation.json"),
        "checkpoint": artifact(checkpoint),
        "map_asset": artifact(reward),
        "attempts": artifact(attempts),
        "source_snapshot": artifact(Path(snapshot["archive_path"]).with_name("manifest.json")),
        "config": artifact(run.run_dir / "manifest.json"),
    }
    trials, gaps = load_benchmark_trials(BenchmarkRun.model_validate(row), tmp_path)
    assert gaps == []
    assert len(trials) == 1
    assert trials[0].collision_signal_observed_steps == 0
    assert trials[0].finish_time_s == 12.345
