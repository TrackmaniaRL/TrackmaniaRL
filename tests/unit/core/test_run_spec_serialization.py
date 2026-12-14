"""Run specifications must round-trip between Python, JSON-compatible data and YAML."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from trackmaniarl.core.config.spec import (
    ComponentSpec,
    DistributedSpec,
    EvaluationSuiteSpec,
    RunSpec,
    TrainingSpec,
)

_NON_FINITE_CASES: tuple[tuple[type[BaseModel], dict[str, object]], ...] = (
    (
        ComponentSpec,
        {
            "class_path": "trackmaniarl.core.runtime.components:SmokeLearner",
            "kwargs": {"schedule": [float("nan")]},
        },
    ),
    (TrainingSpec, {"updates_per_transition": float("inf")}),
    (DistributedSpec, {"heartbeat_s": float("inf")}),
    (
        EvaluationSuiteSpec,
        {"name": "suite", "version": "1", "time_buckets_s": [1.0, float("inf")]},
    ),
)


def _run_payload() -> dict[str, object]:
    return {
        "run_id": "round-trip",
        "components": {
            "learner": {"class_path": "trackmaniarl.core.runtime.components:SmokeLearner"},
            "replay_store": {"class_path": "trackmaniarl.core.replay:InMemoryReplayStore"},
            "sampler": {"class_path": "trackmaniarl.core.replay:UniformSampler"},
            "feature_pipeline": {
                "class_path": "trackmaniarl.core.runtime.components:IdentityFeaturePipeline"
            },
        },
    }


def test_run_spec_round_trip_requires_a_supported_api_version(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for version in ({}, {"api_version": "1.0"}):
        with (
            subtests.test(version=version.get("api_version")),
            pytest.raises(ValidationError, match="api_version"),
        ):
            RunSpec.model_validate({**version, **_run_payload()})

    spec = RunSpec.model_validate({"api_version": "2.0", **_run_payload()})
    path = tmp_path / "run.yaml"
    path.write_text(spec.to_yaml(), encoding="utf-8")
    assert RunSpec.from_yaml(path) == spec


def test_public_numeric_specs_reject_non_finite_values() -> None:
    for model, payload in _NON_FINITE_CASES:
        with pytest.raises(ValidationError, match="finite"):
            model.model_validate(payload)

    payload = {"api_version": "2.0", **_run_payload(), "metadata": {"score": float("inf")}}
    with pytest.raises(ValidationError, match="finite"):
        RunSpec.model_validate(payload)
