"""Check map splits, trial counts and evidence for single-map benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.study import (
    aggregate_registry,
    load_manifest,
    plan_runs,
    preflight,
)
from scripts.study.__main__ import main
from scripts.study.manifest import sha256
from trackmaniarl.core.config.spec import RunSpec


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
            "finish_time_source": "race_clock",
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

    path = tmp_path / "registry.json"
    registry = json.loads(path.read_text())
    artifact = tmp_path / "evaluation.json"
    data = json.loads(artifact.read_text())
    data["trials"][0]["finish_time_source"] = "elapsed_fallback"
    registry["runs"][0]["evaluation"]["sha256"] = sha256(_json(artifact, data))
    diagnostic = aggregate_registry(_json(path, registry))
    run = diagnostic["runs"][0]
    assert run["finish_rate"] == 0.5
    assert run["normalized_cost"] is None
    assert run["best_finish_s"] is None
    assert diagnostic["groups"][0]["normalized_cost_seed_mean"] is None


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


def test_planner_cannot_turn_held_out_maps_into_training(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    manifest = _manifest(tmp_path)
    maps = json.loads(manifest.read_text())
    for split in ("validation", "test"):
        with subtests.test(split=split):
            maps["maps"][0]["split"] = split
            _json(manifest, maps)
            protocol = _protocol(tmp_path, required_splits={split: 1})
            output = tmp_path / f"planned-{split}"
            with pytest.raises(ValueError, match="cannot use validation or test"):
                plan_runs(manifest, protocol, output)
            assert not output.exists()


def _update_evaluation(path: Path, payload: dict[str, object]) -> None:
    evaluation = path.parent / "evaluation.json"
    _json(evaluation, payload)
    registry = json.loads(path.read_text())
    registry["runs"][0]["evaluation"]["sha256"] = sha256(evaluation)
    _json(path, registry)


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
    fixture = Path(__file__).resolve().parents[2] / "examples" / "camera-gru-iqn.yaml"
    template = RunSpec.from_yaml(fixture).model_dump(mode="json")
    _json(root / "template.json", template)
    return template


def test_planner_rebinds_map_budget_and_uid_without_running_game(tmp_path: Path) -> None:
    template = _template(tmp_path)
    for name in ("learner", "sampler"):
        template["components"][name]["kwargs"]["seed"] = 0
    _json(tmp_path / "template.json", template)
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
    assert spec.seed == spec.training_seed == spec.components.sampler.kwargs["seed"] == 101
    assert spec.training.total_transitions == 10_000
    assert spec.evaluation.trials_per_map == 2
    assert spec.evaluation.name == item.id == "map-a"
    assert json.loads((tmp_path / "template.json").read_text()) == template
    with pytest.raises(ValueError, match="fresh directory"):
        plan_runs(manifest, protocol, output)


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
    from trackmaniarl.trackmania.openplanet_client.session import PLUGIN_PROTOCOL_VERSION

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
        training_run_id=f"{seed:032x}",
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
        training={
            "training_seed": seed,
            "training_run_id": run["training_run_id"],
            "transitions": 10_000,
            "updates": 10,
            "run_fingerprint": plan["runs"][0]["training_fingerprint"],
            "training_completed": True,
        },
        benchmark_manifest_sha256=sha256(config),
        benchmark_attempts_sha256=sha256(attempts),
        suite={"name": spec.evaluation.name, "version": spec.evaluation.version},
        plugin_protocol_version=PLUGIN_PROTOCOL_VERSION,
    )
    _update_evaluation(path, payload)
    return path


def test_confirmatory_seeds_require_the_same_map_asset_and_trial_budget(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    path = _confirmatory_registry(tmp_path)
    original = path.read_text()
    for difference in ("asset", "budget", ""):
        with subtests.test(difference=difference):
            registry = json.loads(original)
            other = tmp_path / f"other-{difference}"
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
                registry["runs"][0]["run_id"] = "unrelated-run"
                _json(path, registry)
                with pytest.raises(ValueError, match="manifest"):
                    aggregate_registry(path)


def test_training_identity_is_independent_of_evaluation_seed(tmp_path: Path) -> None:
    path = _confirmatory_registry(tmp_path)
    registry = json.loads(path.read_text())
    row = registry["runs"][0]
    row["training_seed"] = 57
    _json(path, registry)
    with pytest.raises(ValueError, match="training identity"):
        aggregate_registry(path)
    registry["evidence"] = "exploratory"
    row["training_seed"] = None
    assert (
        "training_seed" in aggregate_registry(_json(path, registry))["runs"][0]["provenance_gaps"]
    )
    registry["evidence"] = "confirmatory"
    row["training_seed"] = 101
    _json(path, registry)
    evaluation = json.loads((tmp_path / "evaluation.json").read_text())
    for version, reason in ((0, "optimizer_updates"), (11, "exceeds trainer updates")):
        evaluation["training"]["evaluated_policy_version"] = version
        _update_evaluation(path, evaluation)
        with pytest.raises(ValueError, match=reason):
            aggregate_registry(path)
    del evaluation["training"]["evaluated_policy_version"]
    _update_evaluation(path, evaluation)
    del row["training_run_id"]
    _json(path, registry)
    with pytest.raises(ValueError, match="training_lineage"):
        aggregate_registry(path)
    registry["evidence"] = "exploratory"
    _json(path, registry)
    assert aggregate_registry(path)["groups"][0]["independent_training_seeds"] is None


def _planned_registry(tmp_path: Path) -> Path:
    path = _confirmatory_registry(tmp_path)
    registry = json.loads(path.read_text())
    plan = tmp_path / "planned/plan.json"
    registry["plan"] = {"path": "planned/plan.json", "sha256": sha256(plan)}
    row = registry["runs"][0]
    row.update(condition="test", scenario="per-map", planned_run_id=row["run_id"])
    registry["checkpoint_rule"] = "final"
    return _json(path, registry)


def test_plan_binds_all_variants_assets_and_budgets(tmp_path: Path) -> None:
    path = _planned_registry(tmp_path)
    registry = json.loads(path.read_text())
    row = registry["runs"][0]
    assert aggregate_registry(path)["plan_matched"]
    evaluation = json.loads((tmp_path / "evaluation.json").read_text())
    training = evaluation["training"]
    digest = training["run_fingerprint"]
    training["run_fingerprint"] = "0" * 64
    _update_evaluation(path, evaluation)
    with pytest.raises(ValueError, match="training fingerprint"):
        aggregate_registry(path)
    training.update(run_fingerprint=digest, training_completed=False)
    _update_evaluation(path, evaluation)
    with pytest.raises(ValueError, match="planned training budget or policy"):
        aggregate_registry(path)
    training["training_completed"] = True
    for transitions, version in ((40, None), (10_000, 9)):
        training.update(transitions=transitions, evaluated_policy_version=version)
        _update_evaluation(path, evaluation)
        with pytest.raises(ValueError, match="planned training budget or policy"):
            aggregate_registry(path)
    training.update(transitions=10_001, evaluated_policy_version=10)
    _update_evaluation(path, evaluation)
    assert aggregate_registry(path)["plan_matched"]
    row["condition"] = "other"
    with pytest.raises(ValueError, match="condition or budget"):
        aggregate_registry(_json(path, registry))
    registry["checkpoint_rule"] = "fastest"
    with pytest.raises(ValueError, match="checkpoint rule"):
        aggregate_registry(_json(path, registry))


def test_different_checkpoints_of_one_training_run_cannot_form_a_seed_interval(
    tmp_path: Path,
) -> None:
    path = _confirmatory_registry(tmp_path)
    registry = json.loads(path.read_text())
    other = tmp_path / "other"
    other.mkdir()
    second = _confirmatory_registry(other, seed=202)
    identity = registry["runs"][0]["training_run_id"]
    payload = json.loads((other / "evaluation.json").read_text())
    payload["training"].update(training_run_id=identity, updates=5)
    _update_evaluation(second, payload)
    row = json.loads(second.read_text())["runs"][0]
    row["training_run_id"] = identity
    for name in ("evaluation", "checkpoint", "config", "attempts", "map_asset"):
        row[name]["path"] = str(other / row[name]["path"])
    registry["runs"].append(row)
    with pytest.raises(ValueError, match="one training run"):
        aggregate_registry(_json(path, registry))
    registry["evidence"] = "exploratory"
    group = aggregate_registry(_json(path, registry))["groups"][0]
    assert group["independent_training_seeds"] is None
    assert group["normalized_cost_seed_bootstrap95"] is None


def test_evaluated_checkpoint_digest_must_match_even_after_rehashing(tmp_path: Path) -> None:
    path = _planned_registry(tmp_path)
    payload = json.loads((tmp_path / "evaluation.json").read_text())
    payload["checkpoint_sha256"] = "0" * 64
    _update_evaluation(path, payload)
    with pytest.raises(ValueError, match="evaluated checkpoint checksum"):
        aggregate_registry(path)


def test_plan_binds_evaluation_protocol_independently_of_seed(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for change in ("mask", "interval", "repeat", "seed"):
        with subtests.test(change=change):
            case = tmp_path / change
            case.mkdir()
            path = _change_evaluation_protocol(case, change)
            if change == "seed":
                assert aggregate_registry(path)["plan_matched"]
            else:
                with pytest.raises(ValueError, match="evaluation protocol"):
                    aggregate_registry(path)


def _change_evaluation_protocol(tmp_path: Path, change: str) -> Path:
    path = _planned_registry(tmp_path)
    registry = json.loads(path.read_text())
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    config = manifest["config"]
    components = config["components"]
    environment = components["environment"]["kwargs"]["config"]
    if change == "mask":
        components["learner"]["kwargs"]["policy_action_ids"] = [0]
    elif change == "interval":
        environment["decision_interval_ms"] = 60.0
    elif change == "repeat":
        environment["action_repeat_frames"] = 4
    else:
        config["seed"] = components["learner"]["kwargs"]["seed"] = 57
    digest = sha256(_json(manifest_path, manifest))
    registry["runs"][0]["config"]["sha256"] = digest
    _json(path, registry)
    evaluation = json.loads((tmp_path / "evaluation.json").read_text())
    evaluation["benchmark_manifest_sha256"] = digest
    _update_evaluation(path, evaluation)
    return path
