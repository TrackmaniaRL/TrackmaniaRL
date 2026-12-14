"""Aggregate a registered set of single-map runs without dropping failed attempts."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from statistics import mean, median
from typing import Any, Literal, TypedDict

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from benchmarks.single_map.manifest import sha256
from trackmaniarl.evaluation.artifacts import (
    ArtifactRef,
    BenchmarkRun,
    BenchmarkTrial,
    load_benchmark_trials,
)
from trackmaniarl.evaluation.statistics import wilson_interval


class RegisteredRun(BenchmarkRun):
    condition: str = Field(min_length=1)
    scenario: Literal["per-map", "multi-map", "zero-shot", "fine-tune", "historical"]
    split: Literal["development", "train", "validation", "test"]
    provenance_gaps: list[str] = Field(default_factory=list)


class ResultRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["1"]
    evidence: Literal["confirmatory", "exploratory"]
    runs: list[RegisteredRun] = Field(min_length=1)
    plan: ArtifactRef | None = None
    checkpoint_rule: str | None = None


class _RunRequirements(TypedDict, total=False):
    planned_fingerprint: str
    planned_protocol: str
    final_budget: int


def _failure_reason(trial: BenchmarkTrial) -> str:
    if trial.finished:
        return "finished"
    if trial.controller_error is not None:
        return "controller_error"
    if trial.telemetry_error is not None:
        return "telemetry_error"
    if trial.termination_reason:
        return trial.termination_reason
    return "crash" if trial.crashed else "unspecified_dnf"


def _summarize(
    run: RegisteredRun, trials: list[BenchmarkTrial], missing: list[str]
) -> dict[str, Any]:
    finishes = sum(trial.finished for trial in trials)
    clock_complete = all(
        not trial.finished or trial.finish_time_source == "race_clock" for trial in trials
    )
    times = [
        trial.finish_time_s
        for trial in trials
        if clock_complete and trial.finish_time_s is not None
    ]
    costs = [
        trial.finish_time_s / run.timeout_s
        if trial.finished and trial.finish_time_s is not None
        else 1.0
        for trial in trials
    ]
    progress = [trial.progress_pct for trial in trials if trial.progress_pct is not None]
    peaks = [trial.peak_progress_pct for trial in trials if trial.peak_progress_pct is not None]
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
        "training_run_id": run.training_run_id,
        "peak_progress_median_pct": median(peaks) if len(peaks) == len(trials) else None,
        "peak_progress_p90_pct": float(np.quantile(peaks, 0.9))
        if len(peaks) == len(trials)
        else None,
        "trials": len(trials),
        "finishes": finishes,
        "finish_rate": finishes / len(trials),
        "finish_rate_trial_wilson95": wilson_interval(finishes, len(trials)),
        "timeout_s": run.timeout_s,
        "normalized_cost": mean(costs) if clock_complete else None,
        "best_finish_s": min(times) if times else None,
        "median_finish_s": median(times) if times else None,
        "mean_finish_s": mean(times) if times else None,
        "progress_pct": mean(progress) if len(progress) == len(trials) else None,
        "action_latency_ms": mean(latency) if len(latency) == len(trials) else None,
        "outcomes": dict(Counter(_failure_reason(trial) for trial in trials)),
        "runtime_errors": sum(t.has_runtime_error for t in trials),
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
    """Estimate uncertainty across training seeds within each map and split."""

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
        identities = [row["training_run_id"] for row in group]
        distinct = None not in identities and len(set(identities)) == len(group)
        if confirmatory and not distinct:
            raise ValueError("one training run cannot count as independent training seeds")
        known = (
            confirmatory
            and distinct
            and comparable
            and all(not row["provenance_gaps"] for row in group)
        )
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
                "normalized_cost_seed_mean": mean(r["normalized_cost"] for r in group)
                if all(r["normalized_cost"] is not None for r in group)
                else None,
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
    """Check every registered artifact and raise an error if a run is missing."""
    registry = ResultRegistry.model_validate_json(path.read_text("utf-8"))
    _check_map_identities(registry.runs)
    requirements = _match_plan(registry, path.parent)
    strict = registry.evidence == "confirmatory"
    rows: list[dict[str, Any]] = []
    trial_records: list[dict[str, Any]] = []
    for run in _unique_runs(registry):
        trials, missing = load_benchmark_trials(run, path.parent, **requirements[run.run_id])
        missing = [*run.provenance_gaps, *missing]
        if strict:
            _check_confirmatory_trials(trials, missing)
        rows.append(_summarize(run, trials, missing))
        trial_records.extend({"run_id": run.run_id, **trial.model_dump()} for trial in trials)
    return {
        "schema_version": "1",
        "evidence": registry.evidence,
        "registry_sha256": sha256(path),
        "plan_matched": registry.plan is not None,
        "runs": rows,
        "groups": _seed_groups(rows, confirmatory=strict),
        "trials": trial_records,
        "registry": registry.model_dump(),
    }


def _match_plan(registry: ResultRegistry, root: Path) -> dict[str, _RunRequirements]:
    if registry.plan is None:
        return {run.run_id: _RunRequirements() for run in registry.runs}

    plan = json.loads(registry.plan.verify(root).read_text("utf-8"))
    expected = {item["run_id"]: item for item in plan["runs"]}
    if (
        plan["status"] != "prepared"
        or not registry.checkpoint_rule
        or registry.checkpoint_rule != plan["checkpoint_rule"]
        or len(expected) != len(plan["runs"])
        or len(expected) != len(registry.runs)
        or set(expected) != {run.planned_run_id for run in registry.runs}
    ):
        raise ValueError("study differs from planned runs or declared checkpoint rule")

    requirements = {}
    for run in registry.runs:
        entry = expected[run.planned_run_id or ""]
        requirements[run.run_id] = _run_requirements(entry, registry.checkpoint_rule)
        _check_planned_condition(run, entry, plan["scenario"])
    return requirements


def _run_requirements(entry: dict[str, Any], checkpoint_rule: str) -> _RunRequirements:
    fingerprint = entry.get("training_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("plan lacks a training fingerprint, regenerate the training plan")
    protocol = entry.get("evaluation_protocol_sha256")
    if not isinstance(protocol, str) or not protocol:
        raise ValueError("plan lacks an evaluation protocol, regenerate the training plan")
    requirements = _RunRequirements(planned_fingerprint=fingerprint, planned_protocol=protocol)
    if checkpoint_rule == "final":
        budget = entry.get("training_transitions")
        if type(budget) is not int or budget <= 0:
            raise ValueError("final checkpoint requires a positive planned training budget")
        requirements["final_budget"] = budget
    return requirements


def _check_planned_condition(run: RegisteredRun, entry: dict[str, Any], scenario: str) -> None:
    fields = (
        "map_id",
        "map_uid",
        "split",
        "condition",
        "training_seed",
        "expected_trials",
        "timeout_s",
    )
    if (
        run.scenario != scenario
        or run.map_asset is None
        or run.map_asset.sha256 != entry.get("map_asset_sha256")
        or any(getattr(run, field) != entry.get(field) for field in fields)
    ):
        raise ValueError("registered evaluation differs from planned condition or budget")


def _unique_runs(registry: ResultRegistry) -> Iterator[RegisteredRun]:
    """Reject duplicate evidence before loading each run's artifacts."""
    run_ids: set[str] = set()
    artifacts: set[str] = set()
    checkpoint_seeds: dict[str, int] = {}
    planned_training_ids: set[str] = set()
    for run in registry.runs:
        if run.run_id in run_ids or run.evaluation.sha256 in artifacts:
            raise ValueError("duplicate run or evaluation artifact in registry")
        run_ids.add(run.run_id)
        artifacts.add(run.evaluation.sha256)
        if registry.plan is not None and run.training_run_id is not None:
            if run.training_run_id in planned_training_ids:
                raise ValueError("one training run cannot satisfy multiple planned conditions")
            planned_training_ids.add(run.training_run_id)
        if run.checkpoint is not None and run.training_seed is not None:
            if registry.plan is not None and run.checkpoint.sha256 in checkpoint_seeds:
                raise ValueError("one checkpoint cannot satisfy multiple planned conditions")
            previous_seed = checkpoint_seeds.setdefault(run.checkpoint.sha256, run.training_seed)
            if previous_seed != run.training_seed:
                raise ValueError("the same checkpoint cannot represent independent training seeds")
        yield run


def _check_confirmatory_trials(trials: list[BenchmarkTrial], missing: list[str]) -> None:
    if missing:
        raise ValueError(f"confirmatory evaluation has provenance gaps: {missing}")
    if any(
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
