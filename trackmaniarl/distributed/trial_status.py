"""Keep technical interruptions distinct from ordinary driving failures."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def trial_status(summary: Mapping[str, Any]) -> str:
    """Infer a conservative status for actors predating explicit trial statuses."""
    reason = summary.get("termination")
    if reason == "not_started":
        return "not_started"
    if reason == "actor_shutdown":
        return "cancelled"
    if reason in ("telemetry_error", "telemetry_interruption", "capture_interruption"):
        if reason == "telemetry_error" and summary.get("trial_status") == "not_started":
            return "not_started"
        return "interrupted"
    return "completed"


def validate_trial_status(summary: Mapping[str, Any], steps: int) -> None:
    status = trial_status(summary)
    if summary.get("trial_status", status) != status:
        raise ValueError("trial status contradicts termination")
    if status != "completed" and summary["finished"]:
        raise ValueError("technical interruptions cannot count as finishes")
    if status == "not_started" and steps:
        raise ValueError("a trial that never started cannot have steps")
