from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.integration.trackmania.workflow_fixtures import (
    ReplayEnvironment,
    base_config,
    bc_config,
    demonstration,
    save_config,
)
from trackmaniarl.cli import entrypoint
from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import resolve_run
from trackmaniarl.trackmania.demonstrations import load_demonstration, save_demonstration
from trackmaniarl.trackmania.environment import OpenPlanetEnvironmentFactory
from trackmaniarl.trackmania.imitation_learning import RecoveryProvenance
from trackmaniarl.trackmania.trajectory.optimization import TrajectorySchedule


def test_dagger_routes_actions_resets_episodes_and_trains_bc(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for driver, probability in (("student", 0), ("teacher", 1)):
        with subtests.test(driver=driver), pytest.MonkeyPatch.context() as patch:
            root = tmp_path / driver
            root.mkdir()
            _assert_dagger_training(root, patch, probability)


def _assert_dagger_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, teacher_probability: int
) -> None:
    config = bc_config(base_config(tmp_path))
    # No scheduled validation before the last update.
    config["components"]["learner"]["kwargs"].update(
        validation_interval=3, execution={"device": "cpu"}
    )
    config_path = save_config(tmp_path, config)
    demo = demonstration(config)
    demos = tmp_path / "demonstrations"
    paths = []
    for index in range(3):
        frames = demo.frames.copy()
        frames[:, 7] += index
        paths.append(save_demonstration(demos / f"lap-{index}.npz", replace(demo, frames=frames)))
    source = tmp_path / "student.pt"
    run = resolve_run(RunSpec.from_yaml(config_path))
    try:
        run.learner.setup({"seed": 0, "model_factory": run.model_factory})
        run.checkpoint_codec.save(
            {
                **run.feature_pipeline.warm_start_metadata(run.spec),
                "schema_version": "trackmaniarl-bc-policy-v2",
                "learner": run.learner.state_dict(),
            },
            source,
        )
    finally:
        run.logger.close()
    environment = ReplayEnvironment(demo)
    monkeypatch.setattr(OpenPlanetEnvironmentFactory, "create", lambda *a, **kw: environment)
    output = tmp_path / "dagger.npz"
    entrypoint(
        [
            "dagger-collect",
            str(config_path),
            str(source),
            str(paths[0]),
            str(output),
            "--episodes",
            "3",
            "--teacher-probability",
            str(teacher_probability),
            "--intervention-error",
            "1000000",
        ]
    )
    assert environment.closed
    with np.load(output, allow_pickle=False) as archive:
        assert len(archive["frames"]) == 450
        assert np.flatnonzero(archive["episode_starts"]).tolist() == [0, 150, 300]
        assert np.all(archive["intervention"] == bool(teacher_probability))
        if teacher_probability == 0:
            np.testing.assert_array_equal(environment.actions, archive["student_action"])
        else:
            assert all(np.asarray(action).shape == (3,) for action in environment.actions)
        for start in (150, 300):
            np.testing.assert_array_equal(archive["frames"][0], archive["frames"][start])
    entrypoint(["bc-train", str(config_path), "--demo", str(demos), "--recovery", str(output)])
    latest = list((tmp_path / "artifacts").rglob("bc-latest.pt"))
    assert len(latest) == 1
    state = TorchCheckpointCodec().load(latest[0])
    assert state["training"]["step"] == state["training"]["best_step"] == 2
    assert latest[0].with_name("bc-best-validation.pt").is_file()
    manifest = json.loads((latest[0].parent.parent / "bc-dataset-manifest.json").read_text())
    assert str(output.resolve()) in {item["path"] for item in manifest["files"]}
    assert set(manifest["training_sources"]).isdisjoint(manifest["validation_sources"])
    assert manifest["label_contract"]["demonstration_action_lead_ms"] == 0
    assert len(manifest["validation_sources"]) == 1
    assert str(paths[0].resolve()) in manifest["training_sources"]
    held_out = Path(manifest["validation_sources"][0])
    assert held_out in paths
    if teacher_probability:
        _assert_held_out_teacher_rejected(config_path, output, held_out)
    else:
        _assert_external_resume_contract(config_path, output, latest[0])


def _assert_held_out_teacher_rejected(config: Path, recovery: Path, held_out: Path) -> None:
    with np.load(recovery, allow_pickle=False) as archive:
        values = dict(archive)
    teacher = RecoveryProvenance.from_demonstration(load_demonstration(held_out))
    values["source_demonstration_sha256"] = np.asarray(teacher.source_demonstration_sha256)
    other = recovery.with_name("leaked.npz")
    np.savez(other, **values)
    with pytest.raises(ValueError, match="recovery source demonstration"):
        entrypoint(
            ["bc-train", str(config), "--demo", str(held_out.parent), "--recovery", str(other)]
        )


def _assert_external_resume_contract(config: Path, recovery: Path, latest: Path) -> None:
    external = config.parent / "external.pt"
    external.write_bytes(latest.read_bytes())
    original = RunSpec.from_yaml(config)
    settings = original.model_dump(mode="json")
    args = [
        "bc-train",
        str(config),
        "--demo",
        str(config.parent / "demonstrations"),
        "--recovery",
        str(recovery),
        "--resume",
        str(external),
    ]
    settings["run_id"] = "resume-copy"
    config.write_text(RunSpec.model_validate(settings).to_yaml(), encoding="utf-8")
    entrypoint(args)
    best = (
        config.parent
        / original.artifacts_dir
        / "resume-copy"
        / "checkpoints"
        / "bc-best-validation.pt"
    )
    assert TorchCheckpointCodec().load(best)["schema_version"] == "trackmaniarl-bc-policy-v2"
    settings["run_id"] = "different-labels"
    settings["components"]["environment"]["kwargs"]["config"]["demonstration_action_lead_ms"] = 10
    config.write_text(RunSpec.model_validate(settings).to_yaml(), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset fingerprint"):
        entrypoint(args)


def test_trajectory_command_persists_resumes_and_reports_unmet_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = base_config(tmp_path)
    config_path = save_config(tmp_path, config)
    demo = demonstration(config)
    source = save_demonstration(tmp_path / "demo.npz", demo)
    environments: list[ReplayEnvironment] = []

    def create(*args: Any, **kwargs: Any) -> ReplayEnvironment:
        environment = ReplayEnvironment(demo)
        environments.append(environment)
        return environment

    monkeypatch.setattr(OpenPlanetEnvironmentFactory, "create", create)
    output = tmp_path / "schedule.npz"
    arguments = [
        "trajectory-optimize",
        str(config_path),
        str(source),
        str(output),
        "--max-trials",
        "3",
        "--baseline-trials",
        "1",
        "--confirmation-trials",
        "1",
    ]
    entrypoint([*arguments, "--target-time", "2"])
    initial = TrajectorySchedule.load(output)
    with pytest.raises(RuntimeError, match="target not reached"):
        entrypoint([*arguments, "--target-time", "1"])
    restored = TrajectorySchedule.load(output)
    np.testing.assert_array_equal(initial.materialize(), restored.materialize())
    assert len(environments) == 2
    assert all(environment.closed for environment in environments)
    assert len(environments[1].actions) > len(demo.actions)


def test_dagger_rejects_mismatched_policy_before_environment_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subtests: pytest.Subtests
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("invalid BC policy reached the environment factory")

    monkeypatch.setattr(OpenPlanetEnvironmentFactory, "create", forbidden)
    for changed, expected in (("actions", "ordered action IDs"), ("interval", "sensor contract")):
        with subtests.test(changed=changed):
            root = tmp_path / changed
            root.mkdir()
            _assert_policy_rejected(root, changed, expected)


def _assert_policy_rejected(tmp_path: Path, changed: str, expected: str) -> None:
    config = bc_config(base_config(tmp_path))
    config["components"]["learner"]["kwargs"]["execution"] = {"device": "cpu"}
    path = save_config(tmp_path, config)
    demo = save_demonstration(tmp_path / "demo.npz", demonstration(config))
    policy = tmp_path / "bc.pt"
    run = resolve_run(RunSpec.from_yaml(path), base_dir=tmp_path)
    try:
        run.learner.setup(run.learner_context())
        metadata = run.feature_pipeline.warm_start_metadata(run.spec)
        if changed == "actions":
            ids = config["components"]["environment"]["kwargs"]["config"]["compact_action_ids"]
            ids[2], ids[-1] = ids[-1], ids[2]
            save_config(tmp_path, config)
        else:
            metadata["sensor_contract"]["decision_interval_ms"] = 130
        run.checkpoint_codec.save(
            {
                **metadata,
                "schema_version": "trackmaniarl-bc-policy-v2",
                "learner": run.learner.state_dict(),
            },
            policy,
        )
    finally:
        run.logger.close()

    with pytest.raises(ValueError, match=expected):
        entrypoint(["dagger-collect", str(path), str(policy), str(demo), str(tmp_path / "out.npz")])
