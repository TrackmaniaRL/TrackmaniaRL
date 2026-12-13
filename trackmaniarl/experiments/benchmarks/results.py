"""Validate real evaluation artifacts and preserve every registered trial."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from trackmaniarl.core.spec import RunSpec
from trackmaniarl.experiments.benchmarks.manifest import sha256
from trackmaniarl.observability.provenance import validate_source_snapshot
from trackmaniarl.trackmania.reward_points import load_reward_asset


class Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    def verify(self, root: Path) -> Path:
        path = (root / self.path).resolve()
        if not path.is_file():
            raise ValueError(f"missing registered artifact: {path}")
        if sha256(path) != self.sha256:
            raise ValueError(f"registered artifact checksum mismatch: {path}")
        return path


class RegisteredRun(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str = Field(min_length=1)
    condition: str = Field(min_length=1)
    scenario: Literal["per-map", "multi-map", "zero-shot", "fine-tune", "historical"]
    map_id: str = Field(min_length=1)
    map_uid: str = Field(min_length=1)
    split: Literal["development", "train", "validation", "test"]
    training_seed: StrictInt | None = Field(ge=0)
    timeout_s: float = Field(gt=0, strict=True, allow_inf_nan=False)
    expected_trials: StrictInt = Field(gt=0)
    evaluation: Artifact
    config: Artifact | None = None
    checkpoint: Artifact | None = None
    source_snapshot: Artifact | None = None
    attempts: Artifact | None = None
    map_asset: Artifact | None = None
    provenance_gaps: list[str] = Field(default_factory=list)


class ResultRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["1"]
    evidence: Literal["confirmatory", "exploratory"]
    runs: list[RegisteredRun] = Field(min_length=1)


class Trial(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)
    map_id: str
    map_uid: str
    trial_index: StrictInt = Field(ge=0)
    finished: StrictBool
    finish_time_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    progress_pct: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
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

    @model_validator(mode="after")
    def _validate_collisions(self) -> Trial:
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


def wilson_interval(successes: int, count: int) -> list[float]:
    """Descriptive 95% binomial interval within one checkpoint, not training uncertainty."""
    if count < 1 or not 0 <= successes <= count:
        raise ValueError("invalid Wilson interval counts")
    z = 1.959963984540054
    rate, correction = successes / count, z * z / count
    center = (rate + correction / 2) / (1 + correction)
    radius = z * math.sqrt(rate * (1 - rate) / count + z * z / (4 * count**2))
    radius /= 1 + correction
    return [max(0.0, min(rate, center - radius)), min(1.0, max(rate, center + radius))]


def _verify_manifest(run: RegisteredRun, paths: dict[str, Path], payload: dict[str, Any]) -> None:
    """Bind the registry to the benchmark's persisted configuration and reward asset."""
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
        or spec.seed != run.training_seed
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


def _check_provenance(run: RegisteredRun, root: Path, payload: dict[str, Any]) -> list[str]:
    missing = list(run.provenance_gaps)
    if run.training_seed is None:
        missing.append("training_seed")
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
            raise ValueError("registered configuration must contain its integer training seed")
        if run.training_seed is not None and config["seed"] != run.training_seed:
            raise ValueError("declared training seed differs from registered configuration")
        if config is document:
            missing.append("benchmark_manifest")
        elif "map_asset" in paths:
            _verify_manifest(run, paths, payload)
    return missing


def _load_trials(run: RegisteredRun, root: Path) -> tuple[list[Trial], list[str]]:
    path = run.evaluation.verify(root)
    payload = json.loads(path.read_text("utf-8"))
    missing = _check_evaluation_binding(run, payload)
    missing.extend(_check_provenance(run, root, payload))
    trials = [Trial.model_validate(row) for row in payload["trials"]]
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
        if trial.finished and _runtime_error(trial):
            raise ValueError("a finished trial cannot also report a runtime error")
        if trial.finish_time_s is not None and trial.finish_time_s > run.timeout_s:
            raise ValueError(
                "recorded finish exceeds registered timeout; review protocol explicitly"
            )
    if identities != set(range(run.expected_trials)):
        raise ValueError("trial indices must cover exactly range(expected_trials)")
    return trials, missing


def _check_evaluation_binding(run: RegisteredRun, payload: Any) -> list[str]:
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


def _runtime_error(trial: Trial) -> bool:
    return trial.controller_error is not None or trial.telemetry_error is not None


def _failure_reason(trial: Trial) -> str:
    if trial.finished:
        return "finished"
    if trial.controller_error is not None:
        return "controller_error"
    if trial.telemetry_error is not None:
        return "telemetry_error"
    if trial.termination_reason:
        return trial.termination_reason
    return "crash" if trial.crashed else "unspecified_dnf"


def _summarize(run: RegisteredRun, trials: list[Trial], missing: list[str]) -> dict[str, Any]:
    times = [trial.finish_time_s for trial in trials if trial.finish_time_s is not None]
    costs = [
        trial.finish_time_s / run.timeout_s
        if trial.finished and trial.finish_time_s is not None
        else 1.0
        for trial in trials
    ]
    progress = [trial.progress_pct for trial in trials if trial.progress_pct is not None]
    latency = [trial.action_latency_ms for trial in trials if trial.action_latency_ms is not None]
    return {
        "run_id": run.run_id,
        "condition": run.condition,
        "scenario": run.scenario,
        "map_id": run.map_id,
        "map_uid": run.map_uid,
        "map_asset_sha256": run.map_asset.sha256 if run.map_asset is not None else None,
        "split": run.split,
        "training_seed": run.training_seed,
        "trials": len(trials),
        "finishes": len(times),
        "finish_rate": len(times) / len(trials),
        "finish_rate_trial_wilson95": wilson_interval(len(times), len(trials)),
        "timeout_s": run.timeout_s,
        "normalized_cost": mean(costs),
        "best_finish_s": min(times) if times else None,
        "median_finish_s": median(times) if times else None,
        "mean_finish_s": mean(times) if times else None,
        "progress_pct": mean(progress) if len(progress) == len(trials) else None,
        "action_latency_ms": mean(latency) if len(latency) == len(trials) else None,
        "outcomes": dict(Counter(_failure_reason(trial) for trial in trials)),
        "runtime_errors": sum(_runtime_error(t) for t in trials),
        "runtime_error_status_unknown_trials": sum(
            not {"telemetry_error", "controller_error"}.issubset(t.model_fields_set) for t in trials
        ),
        "provenance_gaps": missing,
        "missing_trial_metrics": [
            name
            for name in ("progress_pct", "action_latency_ms", "finish_time_source")
            if any(
                getattr(t, name) is None
                for t in trials
                if t.finished or name != "finish_time_source"
            )
        ],
    }


def _seed_groups(rows: list[dict[str, Any]], *, confirmatory: bool) -> list[dict[str, Any]]:
    """Keep maps and splits separate; bootstrap independent training seeds, never trials."""
    import numpy as np

    groups = defaultdict(list)
    for row in rows:
        groups[(row["condition"], row["scenario"], row["map_id"], row["split"])].append(row)
    output = []
    for key, group in sorted(groups.items()):
        if len({row["timeout_s"] for row in group}) != 1:
            raise ValueError("a seed group cannot combine different evaluation timeouts")
        comparable = len({(row["map_asset_sha256"], row["trials"]) for row in group}) == 1
        if confirmatory and not comparable:
            raise ValueError("confirmatory seed group differs in map asset or trial budget")
        seeds = [row["training_seed"] for row in group]
        if len([s for s in seeds if s is not None]) != len({s for s in seeds if s is not None}):
            raise ValueError(
                "multiple evaluations of a training seed cannot count as independent runs"
            )
        known = comparable and all(not row["provenance_gaps"] for row in group)
        interval = None
        if known and len(group) >= 2:
            values = np.array([row["normalized_cost"] for row in group])
            rng = np.random.default_rng(20260922)
            estimates = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
            interval = np.quantile(estimates, [0.025, 0.975]).tolist()
        output.append(
            {
                "condition": key[0],
                "scenario": key[1],
                "map_id": key[2],
                "map_uid": group[0]["map_uid"],
                "split": key[3],
                "timeout_s": group[0]["timeout_s"],
                "independent_training_seeds": len(seeds) if known else None,
                "registered_evaluations": len(group),
                "finish_rate_seed_mean": mean(r["finish_rate"] for r in group),
                "normalized_cost_seed_mean": mean(r["normalized_cost"] for r in group),
                "normalized_cost_seed_bootstrap95": interval,
                "uncertainty_note": "Descriptive only; fewer than five seeds is unstable."
                if interval
                else "Training uncertainty unavailable; trials are not seeds.",
            }
        )
    return output


def _check_map_identities(runs: list[RegisteredRun]) -> None:
    """A map label must identify one UID and one split throughout the registry."""
    by_id: dict[str, str] = {}
    by_uid: dict[str, tuple[str, str]] = {}
    for run in runs:
        if by_id.setdefault(run.map_id, run.map_uid) != run.map_uid:
            raise ValueError("one map_id cannot identify different map UIDs")
        identity = (run.map_id, run.split)
        if by_uid.setdefault(run.map_uid, identity) != identity:
            raise ValueError("one map UID cannot use different map IDs or data splits")


def aggregate_registry(path: Path) -> dict[str, Any]:
    """Read only registered, hash-verified artifacts; fail instead of dropping missing runs."""
    registry = ResultRegistry.model_validate_json(path.read_text("utf-8"))
    _check_map_identities(registry.runs)
    rows: list[dict[str, Any]] = []
    trial_records: list[dict[str, Any]] = []
    seen: set[str] = set()
    artifacts: set[str] = set()
    checkpoint_seeds: dict[str, int] = {}
    strict = registry.evidence == "confirmatory"
    for run in registry.runs:
        if run.run_id in seen or run.evaluation.sha256 in artifacts:
            raise ValueError("duplicate run or evaluation artifact in registry")
        seen.add(run.run_id)
        artifacts.add(run.evaluation.sha256)
        if run.checkpoint is not None and run.training_seed is not None:
            previous_seed = checkpoint_seeds.setdefault(run.checkpoint.sha256, run.training_seed)
            if previous_seed != run.training_seed:
                raise ValueError("the same checkpoint cannot represent independent training seeds")
        trials, missing = _load_trials(run, path.parent)
        if strict and missing:
            raise ValueError(f"confirmatory evaluation has provenance gaps: {missing}")
        if strict and any(
            trial.progress_pct is None
            or trial.termination_reason in (None, "", "unknown", "operator_interruption")
            or not {"telemetry_error", "controller_error"}.issubset(trial.model_fields_set)
            or (trial.finished and trial.finish_time_source != "race_clock")
            for trial in trials
        ):
            raise ValueError(
                "confirmatory trials require progress, termination, runtime error status, "
                "and race-clock times"
            )
        rows.append(_summarize(run, trials, missing))
        trial_records.extend({"run_id": run.run_id, **trial.model_dump()} for trial in trials)
    return {
        "schema_version": "1",
        "evidence": registry.evidence,
        "registry_sha256": sha256(path),
        "runs": rows,
        "groups": _seed_groups(rows, confirmatory=strict),
        "trials": trial_records,
        "registry": registry.model_dump(),
    }
