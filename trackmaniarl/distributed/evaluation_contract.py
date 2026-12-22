"""Fail-closed map binding for scheduled distributed evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.core.runtime.resolution import _resolve_evaluation_map


def validate_scheduled_evaluation(  # noqa: PLR0913
    spec: RunSpec, factory: Any, pipeline: Any, base_dir: Path
) -> None:
    """Require an attested single map until distributed map switching exists."""
    suite = spec.evaluation
    if spec.training.evaluate_every_episodes is None or suite is None:
        return
    if len(suite.maps) != 1:
        raise ValueError(
            "scheduled distributed evaluation does not support multiple maps; "
            "use the local benchmark for a multi-map suite"
        )
    validate = getattr(factory, "validate_scheduled_evaluation_map", None)
    if not callable(validate):
        raise ValueError(
            "scheduled distributed evaluation requires an environment factory "
            "that attests its evaluation map and feature pipeline"
        )
    validate(_resolve_evaluation_map(suite.maps[0], base_dir), pipeline)
