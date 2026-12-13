"""The benchmark workflow rejects data leakage, missing evidence, and silent failures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from trackmaniarl.core.spec import RunSpec
from trackmaniarl.experiments.benchmarks import (
    aggregate_registry,
    load_manifest,
    plan_runs,
    preflight,
)
from trackmaniarl.experiments.benchmarks.__main__ import main
from trackmaniarl.experiments.benchmarks.manifest import sha256


def _json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _manifest(tmp_path: Path, *, length: int = 10) -> Path:
    asset = tmp_path / "reward.npz"
    np.savez(
        asset,
        asset_version="reward-points-1",
        points=np.array([[0, 0, 0], [length, 0, 0]]),
        map_uid="actual-uid",
        map_sha256="",
        map_binding="uid",
    )
    entry = {
        "id": "map-a",
        "uid": "actual-uid",
        "family": "family-a",
        "split": "train",
        "reward_kind": "reward_points",
        "reward_path": "reward.npz",
        "reward_sha256": sha256(asset),
        "binding": "uid",
        "car": "Stadium",
        "physics": "test",
        "camera": "test",
        "features": [],
        "rights": "fixture",
        "preparation": "fixture",
    }
    return _json(tmp_path / "maps.json", {"schema_version": "1", "maps": [entry]})


def test_preflight_cli_matches_the_library(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _manifest(tmp_path)
    assert main(["preflight", str(path), "--map-id", "map-a"]) == 0
    assert json.loads(capsys.readouterr().out) == preflight(path, "map-a")


def test_preflight_rejects_missing_asset_and_wrong_uid(tmp_path: Path) -> None:
    path = _manifest(tmp_path)
    assert preflight(path)["live_game_verified"] is False
    with pytest.raises(ValueError, match="UID mismatch"):
        preflight(path, "map-a", "other-uid")
    (tmp_path / "reward.npz").unlink()
    with pytest.raises(ValueError, match="missing reward asset"):
        preflight(path)


def test_map_family_cannot_cross_split(tmp_path: Path) -> None:
    path = _manifest(tmp_path)
    data = json.loads(path.read_text())
    data["maps"].append({**data["maps"][0], "id": "variant", "uid": "variant-uid", "split": "test"})
    _json(path, data)
    with pytest.raises(ValueError, match="leaks across splits"):
        load_manifest(path)


def _registry(tmp_path: Path) -> Path:
    trials = [
        {
            "map_id": "a",
            "map_uid": "uid",
            "trial_index": 0,
            "finished": True,
            "finish_time_s": 20,
            "progress_pct": 100,
        },
        {
            "map_id": "a",
            "map_uid": "uid",
            "trial_index": 1,
            "finished": False,
            "finish_time_s": None,
            "progress_pct": 25,
            "telemetry_error": "lost",
        },
    ]
    evaluation = _json(tmp_path / "evaluation.json", {"trials": trials})
    run = {
        "run_id": "run-1",
        "condition": "baseline",
        "scenario": "historical",
        "map_id": "a",
        "map_uid": "uid",
        "split": "development",
        "training_seed": None,
        "timeout_s": 40,
        "expected_trials": 2,
        "evaluation": {"path": evaluation.name, "sha256": sha256(evaluation)},
    }
    return _json(
        tmp_path / "registry.json",
        {"schema_version": "1", "evidence": "exploratory", "runs": [run]},
    )


def test_failures_retained_and_trials_do_not_become_seeds(tmp_path: Path) -> None:
    result = aggregate_registry(_registry(tmp_path))
    row = result["runs"][0]
    assert row["finish_rate"] == 0.5
    assert row["normalized_cost"] == 0.75
    assert row["median_finish_s"] == 20
    assert row["outcomes"] == {"finished": 1, "telemetry_error": 1}
    assert row["runtime_errors"] == 1
    assert len(result["trials"]) == 2
    assert result["groups"][0]["independent_training_seeds"] is None
    assert result["groups"][0]["normalized_cost_seed_bootstrap95"] is None
    assert "evaluation_checkpoint_binding" in row["provenance_gaps"]
    assert "evaluation_completion_status" in row["provenance_gaps"]
    assert "evaluation_trial_budget" in row["provenance_gaps"]
    assert row["map_uid"] == "uid"


def test_confirmatory_requires_snapshot_not_commit_only(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    data = json.loads(path.read_text())
    data["evidence"] = "confirmatory"
    _json(path, data)
    with pytest.raises(ValueError, match="provenance gaps"):
        aggregate_registry(path)


def test_result_tampering_and_omitted_trials_fail_closed(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    evaluation = tmp_path / "evaluation.json"
    data = json.loads(evaluation.read_text())
    data["trials"].pop()
    _json(evaluation, data)
    with pytest.raises(ValueError, match="checksum mismatch"):
        aggregate_registry(path)
    registry = json.loads(path.read_text())
    registry["runs"][0]["evaluation"]["sha256"] = sha256(evaluation)
    _json(path, registry)
    with pytest.raises(ValueError, match="trial count mismatch"):
        aggregate_registry(path)


def test_a_second_evaluation_is_not_an_independent_seed(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    registry = json.loads(path.read_text())
    registry["runs"][0]["training_seed"] = 42
    extra = tmp_path / "evaluation-extra.json"
    data = json.loads((tmp_path / "evaluation.json").read_text())
    data["trials"][0]["finish_time_s"] = 21
    _json(extra, data)
    registry["runs"].append(
        {
            **registry["runs"][0],
            "run_id": "run-2",
            "evaluation": {"path": extra.name, "sha256": sha256(extra)},
        }
    )
    _json(path, registry)
    with pytest.raises(ValueError, match="cannot count as independent"):
        aggregate_registry(path)


def test_trial_indices_must_cover_registered_attempts(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    registry = json.loads(path.read_text())
    evaluation = tmp_path / "evaluation.json"
    data = json.loads(evaluation.read_text())
    for trial in data["trials"]:
        trial["trial_index"] += 8
    _json(evaluation, data)
    registry["runs"][0]["evaluation"]["sha256"] = sha256(evaluation)
    _json(path, registry)
    with pytest.raises(ValueError, match="indices must cover"):
        aggregate_registry(path)


def test_same_checkpoint_cannot_be_relabelled_as_fresh_seeds(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    registry = json.loads(path.read_text())
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"same checkpoint identity, not deserialized")
    first = registry["runs"][0]
    first["training_seed"] = 101
    first["checkpoint"] = {"path": checkpoint.name, "sha256": sha256(checkpoint)}
    extra = tmp_path / "evaluation-extra.json"
    data = json.loads((tmp_path / "evaluation.json").read_text())
    data["trials"][0]["finish_time_s"] = 21
    _json(extra, data)
    registry["runs"].append(
        {
            **first,
            "run_id": "run-2",
            "training_seed": 202,
            "evaluation": {"path": extra.name, "sha256": sha256(extra)},
        }
    )
    _json(path, registry)
    with pytest.raises(ValueError, match="same checkpoint cannot represent"):
        aggregate_registry(path)


def test_declared_seed_must_match_hashed_config(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    registry = json.loads(path.read_text())
    config = _json(tmp_path / "config.json", {"seed": 42})
    registry["runs"][0].update(
        training_seed=101, config={"path": config.name, "sha256": sha256(config)}
    )
    _json(path, registry)
    with pytest.raises(ValueError, match="seed differs"):
        aggregate_registry(path)


def test_source_snapshot_requires_real_verified_archive(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    registry = json.loads(path.read_text())
    archive = tmp_path / "not-source.zip"
    archive.write_bytes(b"This is not a source archive")
    snapshot = _json(
        tmp_path / "snapshot.json",
        {
            "status": "captured",
            "snapshot_id": "arbitrary text",
            "archive_path": archive.name,
            "archive_sha256": sha256(archive),
        },
    )
    registry["runs"][0]["source_snapshot"] = {"path": snapshot.name, "sha256": sha256(snapshot)}
    _json(path, registry)
    with pytest.raises(ValueError, match=r"snapshot|source"):
        aggregate_registry(path)


@pytest.mark.parametrize("split", ["validation", "test"])
def test_planner_cannot_turn_held_out_maps_into_training(tmp_path: Path, split: str) -> None:
    manifest = _manifest(tmp_path)
    maps = json.loads(manifest.read_text())
    maps["maps"][0]["split"] = split
    _json(manifest, maps)
    protocol = _json(
        tmp_path / "protocol.json",
        {
            "schema_version": "1",
            "scenario": "per-map",
            "training_seeds": [101],
            "evaluation_trials_per_checkpoint": 3,
            "steps_per_training_run": 10000,
            "timeout_s": 60,
            "checkpoint_rule": "final",
            "variants": [{"id": "a", "config": "a.yaml"}],
            "required_splits": {split: 1},
            "runtime_gate": "",
        },
    )
    with pytest.raises(ValueError, match="cannot use validation or test"):
        plan_runs(manifest, protocol, tmp_path / "planned")
    assert not (tmp_path / "planned").exists()


def _second_run(path: Path) -> dict[str, object]:
    registry = json.loads(path.read_text())
    first = registry["runs"][0]
    first["training_seed"] = 101
    extra = path.parent / "evaluation-extra.json"
    data = json.loads((path.parent / "evaluation.json").read_text())
    data["trials"][0]["finish_time_s"] = 21
    _json(extra, data)
    registry["runs"].append(
        {
            **first,
            "run_id": "run-2",
            "training_seed": 202,
            "evaluation": {"path": extra.name, "sha256": sha256(extra)},
        }
    )
    return registry


@pytest.mark.parametrize("changed", ["map_uid", "map_id", "split"])
def test_map_identity_and_split_cannot_drift_between_runs(tmp_path: Path, changed: str) -> None:
    path = _registry(tmp_path)
    registry = _second_run(path)
    second = registry["runs"][1]
    second[changed] = "test" if changed == "split" else "other"
    _json(path, registry)
    with pytest.raises(ValueError, match=r"map.*(UID|IDs)"):
        aggregate_registry(path)


def test_different_timeouts_cannot_count_as_comparable_seeds(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    registry = _second_run(path)
    registry["runs"][1]["timeout_s"] = 80
    _json(path, registry)
    with pytest.raises(ValueError, match="different evaluation timeouts"):
        aggregate_registry(path)


def _update_evaluation(path: Path, payload: dict[str, object]) -> None:
    evaluation = path.parent / "evaluation.json"
    _json(evaluation, payload)
    registry = json.loads(path.read_text())
    registry["runs"][0]["evaluation"]["sha256"] = sha256(evaluation)
    _json(path, registry)


@pytest.mark.parametrize("status", ["cancelled", "running", "failed"])
def test_incomplete_evaluation_is_rejected_even_if_trial_count_matches(
    tmp_path: Path, status: str
) -> None:
    path = _registry(tmp_path)
    payload = json.loads((tmp_path / "evaluation.json").read_text())
    payload["status"] = status
    _update_evaluation(path, payload)
    with pytest.raises(ValueError, match="incomplete evaluation"):
        aggregate_registry(path)


def test_recorded_checkpoint_hash_cannot_be_replaced_by_registry(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    registry = json.loads(path.read_text())
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"registered checkpoint, never deserialized by aggregation")
    registry["runs"][0]["checkpoint"] = {
        "path": checkpoint.name,
        "sha256": sha256(checkpoint),
    }
    _json(path, registry)
    payload = json.loads((tmp_path / "evaluation.json").read_text())
    payload["checkpoint_sha256"] = "0" * 64
    _update_evaluation(path, payload)
    with pytest.raises(ValueError, match="evaluated checkpoint checksum differs"):
        aggregate_registry(path)


def test_registered_trial_count_cannot_replace_recorded_budget(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    payload = json.loads((tmp_path / "evaluation.json").read_text())
    payload["expected_trials"] = 30
    _update_evaluation(path, payload)
    with pytest.raises(ValueError, match="trial budget differs"):
        aggregate_registry(path)


@pytest.mark.parametrize("field", ["termination_reason", "controller_error"])
def test_finished_trial_cannot_contradict_failure_evidence(tmp_path: Path, field: str) -> None:
    path = _registry(tmp_path)
    payload = json.loads((tmp_path / "evaluation.json").read_text())
    payload["trials"][0][field] = "no_progress" if field == "termination_reason" else "lost"
    _update_evaluation(path, payload)
    with pytest.raises(ValueError, match=r"contradicts|runtime error"):
        aggregate_registry(path)


def _protocol(root: Path, **options: Any) -> Path:
    return _json(
        root / "protocol.json",
        {
            "schema_version": "1",
            "scenario": "per-map",
            "training_seeds": [101],
            "evaluation_trials_per_checkpoint": 2,
            "steps_per_training_run": 10_000,
            "timeout_s": 40,
            "checkpoint_rule": "final",
            "variants": [{"id": "test", "config": "template.json"}],
            "required_splits": {"train": 1},
            "runtime_gate": "",
            **options,
        },
    )


def _template(root: Path) -> dict[str, Any]:
    fixture = Path(__file__).parents[2] / "fixtures" / "driving-vision.yaml"
    template = RunSpec.from_yaml(fixture).model_dump(mode="json")
    _json(root / "template.json", template)
    return template


def test_planner_rebinds_map_budget_and_uid_without_running_game(tmp_path: Path) -> None:
    template = _template(tmp_path)
    output = tmp_path / "planned"
    manifest, protocol = _manifest(tmp_path), _protocol(tmp_path)
    plan = plan_runs(manifest, protocol, output)
    assert plan["executed"] is False
    assert plan["status"] == "prepared"
    assert len(plan["runs"]) == 1
    run = plan["runs"][0]
    spec = RunSpec.from_yaml(run["config"])
    assert spec.evaluation is not None
    assert spec.components.environment is not None
    env = spec.components.environment.kwargs["config"]
    item = spec.evaluation.maps[0]
    assert item.reward_points_path == tmp_path.resolve() / "reward.npz"
    assert env["reward_points_path"] == str(item.reward_points_path)
    assert env["expected_map_uid"] == item.expected_map_uid == "actual-uid"
    assert env["maximum_race_time_s"] == 40
    assert spec.seed == 101
    assert spec.training.total_transitions == 10_000
    assert spec.evaluation.trials_per_map == 2
    assert spec.evaluation.name == item.id == "map-a"
    assert json.loads((tmp_path / "template.json").read_text()) == template
    with pytest.raises(ValueError, match="fresh directory"):
        plan_runs(manifest, protocol, output)


@pytest.mark.parametrize("scenario", ["multi-map", "zero-shot", "fine-tune"])
def test_unimplemented_plans_cannot_be_enabled_by_an_empty_gate(
    tmp_path: Path, scenario: str
) -> None:
    output = tmp_path / "planned"
    plan = plan_runs(_manifest(tmp_path), _protocol(tmp_path, scenario=scenario), output)
    assert plan["status"] == "blocked"
    assert plan["blockers"][0]
    assert not plan["runs"]
    assert not list(output.glob("*.yaml"))


def test_planner_requires_relocatable_warm_start(tmp_path: Path) -> None:
    template = _template(tmp_path)
    learner = template["components"]["learner"]["kwargs"]
    learner["model_initialization_checkpoint"] = "policy.pt"
    _json(tmp_path / "template.json", template)
    manifest, protocol = _manifest(tmp_path), _protocol(tmp_path)
    output = tmp_path / "planned"
    with pytest.raises(ValueError, match="model_initialization_checkpoint must be absolute"):
        plan_runs(manifest, protocol, output)
    assert not output.exists()

    checkpoint = str(tmp_path.resolve() / "policy.pt")
    learner["model_initialization_checkpoint"] = checkpoint
    _json(tmp_path / "template.json", template)
    plan = plan_runs(manifest, protocol, output)
    spec = RunSpec.from_yaml(plan["runs"][0]["config"])
    assert spec.components.learner.kwargs["model_initialization_checkpoint"] == checkpoint


@pytest.mark.parametrize("path", ["geometry_path", "pace_reference_path"])
def test_reject_feature_assets_that_cannot_be_rebound(tmp_path: Path, path: str) -> None:
    template = _template(tmp_path)
    template["components"]["feature_pipeline"]["kwargs"]["config"][path] = "stale.npz"
    _json(tmp_path / "template.json", template)
    with pytest.raises(ValueError, match=r"geometry asset|pace_reference_path"):
        plan_runs(_manifest(tmp_path), _protocol(tmp_path), tmp_path / "planned")
    assert not (tmp_path / "planned").exists()


def test_mixed_map_artifacts_must_not_be_pooled(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    payload = json.loads((tmp_path / "evaluation.json").read_text())
    payload["trials"][1].update(map_id="second", map_uid="other-uid", trial_index=0)
    _update_evaluation(path, payload)
    with pytest.raises(ValueError, match="mixed-map"):
        aggregate_registry(path)


def test_collision_diagnostics_survive_finishes_and_missing_coverage(tmp_path: Path) -> None:
    path = _registry(tmp_path)
    payload = json.loads((tmp_path / "evaluation.json").read_text())
    trial = payload["trials"][0]
    trial.update(
        steps=10,
        crashed=True,
        collision_signal_positive_steps=1,
        collision_signal_observed_steps=9,
        collision_signal_first_step=3,
        collision_signal_first_progress_pct=30,
        collision_signal_first_race_time_s=6,
        collision_signal_fields=["collision_detected"],
    )
    _update_evaluation(path, payload)
    first, historical = aggregate_registry(path)["trials"]
    assert first["finished"]
    assert first["crashed"]
    assert first["collision_signal_positive_steps"] == 1
    assert first["collision_signal_first_step"] == 3
    assert historical["collision_signal_observed_steps"] is None
    for observed in (0, 11):
        trial["collision_signal_observed_steps"] = observed
        _update_evaluation(path, payload)
        with pytest.raises(ValueError, match="collision counts"):
            aggregate_registry(path)


def _confirmatory_registry(tmp_path: Path, *, seed: int = 101, difference: str = "") -> Path:
    from trackmaniarl.observability.provenance import capture_source_snapshot
    from trackmaniarl.trackmania.session import PLUGIN_PROTOCOL_VERSION

    path = _registry(tmp_path)
    registry = json.loads(path.read_text())
    source = tmp_path / "source"
    source.mkdir()
    (source / "policy.py").write_text("pass\n")
    bundle = capture_source_snapshot(tmp_path / "snapshots", root=source)
    snapshot = Path(bundle["archive_path"]).with_name("manifest.json")
    attempts = _json(tmp_path / "manifest-attempts.jsonl", {"source_provenance": bundle})
    _template(tmp_path)
    trials = 1 if difference == "budget" else 2
    manifest = _manifest(tmp_path, length=20 if difference == "asset" else 10)
    protocol = _protocol(tmp_path, training_seeds=[seed], evaluation_trials_per_checkpoint=trials)
    plan = plan_runs(manifest, protocol, tmp_path / "planned")
    spec = RunSpec.from_yaml(plan["runs"][0]["config"])
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(f"synthetic checkpoint for seed {seed}".encode())
    map_asset = tmp_path / "reward.npz"
    run = registry["runs"][0]
    run.update(
        run_id=spec.run_id,
        training_seed=seed,
        map_id="map-a",
        map_uid="actual-uid",
        split="train",
        expected_trials=trials,
    )
    config = _json(
        tmp_path / "manifest.json",
        {
            "run_id": spec.run_id,
            "config": spec.model_dump(mode="json"),
            "evaluation_assets": [
                {
                    "map_id": run["map_id"],
                    "map_uid": run["map_uid"],
                    "reward_points_sha256": sha256(map_asset),
                    "plugin_protocol_version": PLUGIN_PROTOCOL_VERSION,
                }
            ],
        },
    )
    for name, artifact in (
        ("config", config),
        ("attempts", attempts),
        ("checkpoint", checkpoint),
        ("source_snapshot", snapshot),
        ("map_asset", map_asset),
    ):
        run[name] = {
            "path": artifact.name if name != "source_snapshot" else str(artifact),
            "sha256": sha256(artifact),
        }
    registry["evidence"] = "confirmatory"
    _json(path, registry)
    payload = json.loads((tmp_path / "evaluation.json").read_text())
    payload["trials"] = payload["trials"][:trials]
    for trial in payload["trials"]:
        trial["map_id"], trial["map_uid"] = run["map_id"], run["map_uid"]
        trial["termination_reason"] = "finished" if trial["finished"] else "telemetry_error"
        trial["finish_time_source"] = "race_clock" if trial["finished"] else None
        trial.setdefault("telemetry_error", None)
        trial.setdefault("controller_error", None)
    payload.update(
        schema_version="1",
        status="complete",
        expected_trials=trials,
        checkpoint_sha256=sha256(checkpoint),
        benchmark_manifest_sha256=sha256(config),
        benchmark_attempts_sha256=sha256(attempts),
        suite={"name": spec.evaluation.name, "version": spec.evaluation.version},
        plugin_protocol_version=PLUGIN_PROTOCOL_VERSION,
    )
    _update_evaluation(path, payload)
    return path


def test_confirmatory_requires_evaluation_binding_and_runtime_status(tmp_path: Path) -> None:
    path = _confirmatory_registry(tmp_path)
    result = aggregate_registry(path)
    assert result["evidence"] == "confirmatory"
    assert result["runs"][0]["provenance_gaps"] == []
    assert "finish_time_source" not in result["runs"][0]["missing_trial_metrics"]
    assert result["groups"][0]["independent_training_seeds"] == 1
    payload = json.loads((tmp_path / "evaluation.json").read_text())
    del payload["trials"][0]["controller_error"]
    _update_evaluation(path, payload)
    with pytest.raises(ValueError, match="runtime error status"):
        aggregate_registry(path)
    del payload["checkpoint_sha256"]
    _update_evaluation(path, payload)
    with pytest.raises(ValueError, match="evaluation has provenance gaps"):
        aggregate_registry(path)


@pytest.mark.parametrize("field", ["attempts", "config"])
def test_rehashing_unrelated_evidence_does_not_bind_it_to_benchmark(
    tmp_path: Path, field: str
) -> None:
    path = _confirmatory_registry(tmp_path)
    registry = json.loads(path.read_text())
    artifact = registry["runs"][0][field]
    location = tmp_path / artifact["path"]
    document = json.loads(location.read_text())
    if field == "attempts":
        document["source_provenance"]["snapshot_id"] = "0" * 64
    else:
        document["evaluation_assets"][0]["reward_points_sha256"] = "0" * 64
    _json(location, document)
    artifact["sha256"] = sha256(location)
    _json(path, registry)
    payload = json.loads((tmp_path / "evaluation.json").read_text())
    name = "benchmark_attempts_sha256" if field == "attempts" else "benchmark_manifest_sha256"
    payload[name] = artifact["sha256"]
    _update_evaluation(path, payload)
    with pytest.raises(ValueError, match=r"benchmark (source|evaluation asset)"):
        aggregate_registry(path)


@pytest.mark.parametrize("field", ["benchmark_manifest_sha256", "benchmark_attempts_sha256"])
def test_benchmark_record_bindings_are_required_for_confirmatory_evidence(
    tmp_path: Path, field: str
) -> None:
    path = _confirmatory_registry(tmp_path)
    payload = json.loads((tmp_path / "evaluation.json").read_text())
    del payload[field]
    _update_evaluation(path, payload)
    with pytest.raises(ValueError, match="provenance gaps"):
        aggregate_registry(path)

    registry = json.loads(path.read_text())
    registry["evidence"] = "exploratory"
    _json(path, registry)
    result = aggregate_registry(path)
    assert field in result["runs"][0]["provenance_gaps"]
    assert result["groups"][0]["independent_training_seeds"] is None


@pytest.mark.parametrize("name", ["config", "attempts"])
def test_another_valid_benchmark_record_cannot_replace_the_original(
    tmp_path: Path, name: str
) -> None:
    path = _confirmatory_registry(tmp_path)
    registry = json.loads(path.read_text())
    run = registry["runs"][0]
    artifact = run[name]
    location = tmp_path / artifact["path"]
    document = json.loads(location.read_text())
    if name == "config":
        run["training_seed"] = document["config"]["seed"] = 202
    else:
        document["timestamp_utc"] = "2026-01-02T03:04:05+00:00"
    _json(location, document)
    artifact["sha256"] = sha256(location)
    for evidence in ("confirmatory", "exploratory"):
        registry["evidence"] = evidence
        _json(path, registry)
        with pytest.raises(ValueError, match=r"benchmark.*checksum differs"):
            aggregate_registry(path)


@pytest.mark.parametrize("difference", ["asset", "budget", ""])
def test_confirmatory_seeds_require_the_same_map_asset_and_trial_budget(
    tmp_path: Path, difference: str
) -> None:
    path = _confirmatory_registry(tmp_path)
    registry = json.loads(path.read_text())
    other = tmp_path / "other"
    other.mkdir()
    extra = _confirmatory_registry(other, seed=202, difference=difference)
    second = json.loads(extra.read_text())["runs"][0]
    for name in ("evaluation", "checkpoint", "config", "attempts", "map_asset"):
        second[name]["path"] = str(other / second[name]["path"])
    registry["runs"].append(second)
    _json(path, registry)
    if difference:
        with pytest.raises(ValueError, match="map asset or trial budget"):
            aggregate_registry(path)
    else:
        result = aggregate_registry(path)
        assert result["groups"][0]["independent_training_seeds"] == 2
