"""Read single-map evaluation artifacts, checking trial coverage and file bindings."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.observability.provenance import validate_source_snapshot


class ArtifactRef(BaseModel):
    """A path paired with the expected SHA-256 digest of its contents."""

    model_config = ConfigDict(extra="forbid")
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    def verify(self, root: Path) -> Path:
        path = (root / self.path).resolve()
        if not path.is_file():
            raise ValueError(f"missing registered artifact: {path}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != self.sha256:
            raise ValueError(f"registered artifact checksum mismatch: {path}")
        return path


class TrainingEvidence(BaseModel):
    """Checkpoint identity captured by the evaluator before its first trial."""

    model_config = ConfigDict(extra="forbid", strict=True)
    training_run_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    training_seed: int = Field(ge=0)
    updates: int = Field(ge=0)
    transitions: int = Field(ge=0)
    evaluated_policy_version: int | None = Field(default=None, ge=0)
    run_fingerprint: str = Field(min_length=1)
    training_completed: StrictBool = False

    @property
    def policy_updates(self) -> int:
        """Promoted policies can predate the trainer counters saved with them."""
        return (
            self.updates if self.evaluated_policy_version is None else self.evaluated_policy_version
        )

    @model_validator(mode="after")
    def _check_policy_version(self) -> TrainingEvidence:
        if self.policy_updates > self.updates:
            raise ValueError("evaluated policy version exceeds trainer updates")
        return self


class BenchmarkRun(BaseModel):
    """Expected identity, trial budget, and artifacts for one evaluation."""

    model_config = ConfigDict(extra="forbid")
    run_id: str = Field(min_length=1)
    map_id: str = Field(min_length=1)
    map_uid: str = Field(min_length=1)
    training_run_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    planned_run_id: str | None = None
    training_seed: StrictInt | None = Field(ge=0)
    timeout_s: float = Field(gt=0, strict=True, allow_inf_nan=False)
    expected_trials: StrictInt = Field(gt=0)
    evaluation: ArtifactRef
    config: ArtifactRef | None = None
    checkpoint: ArtifactRef | None = None
    source_snapshot: ArtifactRef | None = None
    attempts: ArtifactRef | None = None
    map_asset: ArtifactRef | None = None


class BenchmarkTrial(BaseModel):
    """One completed attempt, including failures and optional diagnostics."""

    model_config = ConfigDict(extra="ignore", strict=True)
    map_id: str
    map_uid: str
    trial_index: StrictInt = Field(ge=0)
    finished: StrictBool
    finish_time_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    progress_pct: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    peak_progress_pct: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    crashed: StrictBool | None = None
    steps: int | None = Field(default=None, ge=0)
    collision_signal_observed_steps: int | None = Field(default=None, ge=0)
    collision_signal_positive_steps: int | None = Field(default=None, ge=0)
    collision_signal_first_step: int | None = Field(default=None, gt=0)
    collision_signal_first_race_time_s: float | None = Field(
        default=None, gt=0, allow_inf_nan=False
    )
    collision_signal_first_progress_pct: float | None = Field(
        default=None, ge=0, le=100, allow_inf_nan=False
    )
    collision_signal_fields: list[Literal["collision", "collision_detected"]] | None = None
    crash_terminal_reason: Literal["crashed", "off_track"] | None = None
    telemetry_error: str | None = None
    controller_error: str | None = None
    termination_reason: str | None = None
    finish_time_source: Literal["race_clock", "elapsed_fallback"] | None = None
    action_latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    action_latency_ms_p95: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    vision_capture_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    vision_capture_ms_p95: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    vision_capture_measurement_count: int | None = Field(default=None, ge=0)
    vision_pairing_delay_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    vision_pairing_delay_ms_p95: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    vision_pairing_measurement_count: int | None = Field(default=None, ge=0)

    @property
    def has_runtime_error(self) -> bool:
        return self.controller_error is not None or self.telemetry_error is not None

    @model_validator(mode="after")
    def _validate_collisions(self) -> BenchmarkTrial:
        observed = self.collision_signal_observed_steps
        positive = self.collision_signal_positive_steps
        if (observed is not None or positive is not None) and (
            self.steps is None
            or observed is None
            or positive is None
            or not positive <= observed <= self.steps
        ):
            raise ValueError("collision counts require positive <= observed <= steps")
        first = self.collision_signal_first_step
        if first is not None and (not positive or self.steps is None or first > self.steps):
            raise ValueError("first collision step conflicts with trial counts")
        if first is None and (
            self.collision_signal_first_race_time_s is not None
            or self.collision_signal_first_progress_pct is not None
        ):
            raise ValueError("first collision metadata requires a first collision step")
        if (positive or self.crash_terminal_reason) and self.crashed is False:
            raise ValueError("collision diagnostics contradict crash status")
        if self.crash_terminal_reason and self.crash_terminal_reason != self.termination_reason:
            raise ValueError("crash terminal reason contradicts trial termination")
        return self


def evaluation_protocol_fingerprint(spec: RunSpec) -> str:
    """Hash the planned policy, preprocessing, environment and measurement settings."""
    config = spec.model_dump(mode="json", include={"components", "evaluation", "training"})
    components = config["components"]
    for key in ("logger", "additional_loggers", "sampler", "replay_store"):
        components.pop(key)
    # Evaluation RNG is independent of the checkpoint's training identity.
    components["learner"]["kwargs"].pop("seed", None)
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _verify_manifest(run: BenchmarkRun, paths: dict[str, Path], payload: dict[str, Any]) -> str:
    """Bind the registry to the benchmark's persisted configuration and reward asset."""
    from trackmaniarl.trackmania.reward.points import load_reward_asset

    manifest = json.loads(paths["config"].read_text("utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("config"), dict):
        raise ValueError("confirmatory config must be the benchmark manifest.json")
    spec = RunSpec.model_validate(manifest["config"])
    suite = spec.evaluation
    if suite is None or len(suite.maps) != 1:
        raise ValueError("benchmark manifest must describe a single-map evaluation")
    item = suite.maps[0]
    if (
        manifest.get("run_id") != spec.run_id
        or run.run_id != spec.run_id
        or (item.id, item.expected_map_uid) != (run.map_id, run.map_uid)
        or suite.trials_per_map != run.expected_trials
        or payload.get("suite") != {"name": suite.name, "version": suite.version}
    ):
        raise ValueError("benchmark manifest differs from the registered run or suite")
    environment = spec.components.environment
    config = environment.kwargs.get("config") if environment else None
    if not isinstance(config, dict) or config.get("maximum_race_time_s") != run.timeout_s:
        raise ValueError("registered timeout differs from the benchmark environment")
    points = item.reward_points_path is not None
    path = paths["map_asset"]
    asset = load_reward_asset(None if points else path, path if points else None, run.map_uid)
    assets = manifest.get("evaluation_assets")
    if not (
        isinstance(assets, list)
        and len(assets) == 1
        and isinstance(assets[0], dict)
        and assets[0].get("map_id") == run.map_id
        and assets[0].get("map_uid") == run.map_uid
        and assets[0].get("reward_points_sha256" if points else "geometry_sha256") == asset.sha256
        and payload.get("plugin_protocol_version")
        and assets[0].get("plugin_protocol_version") == payload["plugin_protocol_version"]
    ):
        raise ValueError("benchmark evaluation asset or plugin protocol differs")
    return evaluation_protocol_fingerprint(spec)


def _check_training(
    run: BenchmarkRun, training: Any, requirements: tuple[int | None, str | None]
) -> list[str]:
    final_budget, planned_fingerprint = requirements
    missing: list[str] = []
    if run.training_seed is None:
        missing.append("training_seed")
    if training is None and (final_budget is not None or planned_fingerprint is not None):
        raise ValueError("final checkpoint requires training evidence")
    if training is None or run.training_run_id is None:
        missing.append("training_lineage")
    if training is not None:
        evidence = TrainingEvidence.model_validate(training)
        if (
            run.training_run_id is not None and evidence.training_run_id != run.training_run_id
        ) or (run.training_seed is not None and evidence.training_seed != run.training_seed):
            raise ValueError(
                "registered training identity or seed differs from evaluated checkpoint"
            )
        if planned_fingerprint is not None and evidence.run_fingerprint != planned_fingerprint:
            raise ValueError("training fingerprint differs from the planned condition")
        if final_budget is not None and (
            not evidence.training_completed
            or evidence.transitions < final_budget
            or evidence.policy_updates != evidence.updates
        ):
            raise ValueError("final checkpoint differs from planned training budget or policy")
        if evidence.policy_updates == 0:
            missing.append("optimizer_updates")
    return missing


def _check_provenance(
    run: BenchmarkRun, root: Path, payload: dict[str, Any]
) -> tuple[list[str], str | None]:
    missing: list[str] = []
    protocol = None
    paths: dict[str, Path] = {}
    for name in ("config", "checkpoint", "source_snapshot", "map_asset", "attempts"):
        artifact = getattr(run, name)
        if artifact is None:
            missing.append(name)
        else:
            paths[name] = artifact.verify(root)
    if "source_snapshot" in paths:
        snapshot = validate_source_snapshot(paths["source_snapshot"])
        if "attempts" in paths:
            records = paths["attempts"].read_text("utf-8").splitlines()
            if len(records) != 1:
                raise ValueError("a benchmark must have exactly one recorded attempt")
            attempt = json.loads(records[0])
            source = attempt.get("source_provenance") if isinstance(attempt, dict) else None
            if (
                not isinstance(source, dict)
                or source.get("status") != "captured"
                or (
                    source.get("snapshot_id") != snapshot["snapshot_id"]
                    or source.get("archive_sha256") != snapshot["archive_sha256"]
                )
            ):
                raise ValueError("recorded benchmark source differs from the registered snapshot")
    if "config" in paths:
        document = yaml.safe_load(paths["config"].read_text("utf-8"))
        if not isinstance(document, dict):
            raise ValueError("registered configuration must be a mapping")
        config = document.get("config", document)
        if not isinstance(config, dict) or type(config.get("seed")) is not int:
            raise ValueError("registered configuration must contain its integer evaluation seed")
        if config is document:
            missing.append("benchmark_manifest")
        elif "map_asset" in paths:
            protocol = _verify_manifest(run, paths, payload)
    return missing, protocol


def load_benchmark_trials(  # noqa: PLR0913 - independent optional checks on a public API
    run: BenchmarkRun,
    root: Path,
    *,
    final_budget: int | None = None,
    planned_fingerprint: str | None = None,
    planned_protocol: str | None = None,
) -> tuple[list[BenchmarkTrial], list[str]]:
    """Return all trials and the names of missing provenance records.

    Artifact paths are resolved relative to root. Invalid or inconsistent records
    raise ValueError. A final budget requires the latest policy and at least
    that many training transitions. Require no gaps for a fully documented run.
    """
    path = run.evaluation.verify(root)
    payload = json.loads(path.read_text("utf-8"))
    missing = _check_evaluation_binding(run, payload)
    missing.extend(
        _check_training(run, payload.get("training"), (final_budget, planned_fingerprint))
    )
    gaps, protocol = _check_provenance(run, root, payload)
    if planned_protocol is not None and protocol != planned_protocol:
        raise ValueError("evaluation protocol differs from the planned condition")
    missing.extend(gaps)
    trials = [BenchmarkTrial.model_validate(row) for row in payload["trials"]]
    if len({(t.map_id, t.map_uid) for t in trials}) > 1:
        raise ValueError("mixed-map evaluation artifacts are unsupported; use a single-map suite")
    if len(trials) != run.expected_trials:
        raise ValueError(f"trial count mismatch for {run.run_id}; do not omit failed trials")
    identities = set()
    for trial in trials:
        if (trial.map_id, trial.map_uid) != (run.map_id, run.map_uid):
            raise ValueError(f"trial map identity mismatch for {run.run_id}")
        if trial.trial_index in identities:
            raise ValueError(f"duplicate trial index in {run.run_id}")
        identities.add(trial.trial_index)
        if trial.finished != (trial.finish_time_s is not None):
            raise ValueError("finished requires a time; a failed trial must not have a finish time")
        if trial.termination_reason is not None and (
            (trial.termination_reason == "finished") != trial.finished
        ):
            raise ValueError("trial finish status contradicts its termination reason")
        if not trial.finished and trial.finish_time_source is not None:
            raise ValueError("a failed trial cannot have a finish time source")
        if trial.finished and trial.has_runtime_error:
            raise ValueError("a finished trial cannot also report a runtime error")
        if trial.finish_time_s is not None and trial.finish_time_s > run.timeout_s:
            raise ValueError(
                "recorded finish exceeds registered timeout; review protocol explicitly"
            )
    if identities != set(range(run.expected_trials)):
        raise ValueError("trial indices must cover exactly range(expected_trials)")
    return trials, missing


def _check_evaluation_binding(run: BenchmarkRun, payload: Any) -> list[str]:
    if not isinstance(payload, dict):
        raise ValueError("evaluation artifact must be an object")
    if not isinstance(payload.get("trials"), list):
        raise ValueError("evaluation artifact must contain a trials list")
    missing = []
    if "schema_version" not in payload:
        missing.append("evaluation_schema_version")
    elif payload["schema_version"] != "1":
        raise ValueError("unsupported evaluation schema")
    status = payload.get("status")
    if status is None:
        missing.append("evaluation_completion_status")
    elif status != "complete":
        raise ValueError("incomplete evaluation cannot be aggregated as a completed benchmark")
    expected_trials = payload.get("expected_trials")
    if expected_trials is None:
        missing.append("evaluation_trial_budget")
    elif type(expected_trials) is not int or expected_trials != run.expected_trials:
        raise ValueError("registered trial budget differs from the evaluation's declared budget")
    recorded = payload.get("checkpoint_sha256")
    if recorded is not None:
        if run.checkpoint is None or recorded != run.checkpoint.sha256:
            raise ValueError("evaluated checkpoint checksum differs from registered checkpoint")
    else:
        missing.append("evaluation_checkpoint_binding")
    for field, artifact in (
        ("benchmark_manifest_sha256", run.config),
        ("benchmark_attempts_sha256", run.attempts),
    ):
        digest = payload.get(field)
        if digest is None:
            missing.append(field)
        elif artifact is not None and digest != artifact.sha256:
            raise ValueError(f"{field} checksum differs from the registered artifact")
    return missing
