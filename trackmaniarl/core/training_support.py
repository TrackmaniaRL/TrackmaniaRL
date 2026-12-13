"""Shared result and state helpers for local training."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from math import isclose
from pathlib import Path
from typing import Any

from trackmaniarl.core.spec import RunSpec


def restored_training_run_id(state: Mapping[str, Any], spec: RunSpec) -> str | None:
    """Keep lineage across resumes, including an unknown legacy identity."""
    identifier = state.get("training_run_id")
    if identifier is None:
        return None
    if not (
        isinstance(identifier, str)
        and len(identifier) == 32
        and all(c in "0123456789abcdef" for c in identifier)
    ):
        raise ValueError("Invalid training_run_id in checkpoint")
    seed = state.get("training_seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed != spec.training_seed:
        raise ValueError("Checkpoint training_seed does not match the effective learner seed")
    return identifier


def update_credit(spec: RunSpec, credit: float, accepted: range) -> float:
    """Accrue credit after warmup, independently of when replay can spend it."""
    training = spec.training
    start = max(training.warmup_transitions, accepted.start)
    if spec.distributed.strict_update_budget:
        # Only whole online updates consume this credit. Reconstruct that counter
        # from the saved balance, independently of offline pretraining steps.
        rate = Decimal(str(training.updates_per_transition))
        previous = start - training.warmup_transitions
        spent = round(previous * rate - Decimal(str(credit)))
        return float((previous + max(0, accepted.stop - start)) * rate - spent)
    credit += max(0, accepted.stop - start) * training.updates_per_transition
    # Ten single-row chunks at UTD 0.1 must also earn one whole update.
    nearest = round(credit)
    if nearest > 0 and isclose(credit, nearest, rel_tol=0.0, abs_tol=1e-12):
        credit = float(nearest)
    return min(credit, float(spec.distributed.max_update_credit))


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Counters returned by a completed bounded training run."""

    episodes: int
    transitions: int
    updates: int
    checkpoints: tuple[Path, ...]
    evaluation: Mapping[str, float] | None


@dataclass(slots=True)
class TrainingCounters:
    transitions: int = 0
    updates: int = 0
    episodes: int = 0
    next_episode_index: int = 0
    fractional_updates: float = 0.0

    def as_mapping(self) -> dict[str, int | float]:
        return {
            "transitions": self.transitions,
            "updates": self.updates,
            "episodes": self.episodes,
            "fractional_updates": self.fractional_updates,
            "next_episode_index": self.next_episode_index,
        }


def rollout_metrics(result: Any) -> dict[str, float]:
    """Count all race endings in a segment, keeping synthetic boundaries separate."""
    telemetry = result.artifact.telemetry
    reasons = [str(item.get("termination_reason") or "") for item in telemetry]
    boundaries = reasons.count("rollout_boundary")
    return {
        "finished_episodes": float(reasons.count("finished")),
        "completed_episodes": float(result.completed_episodes - boundaries),
        "rollout_boundaries": float(boundaries),
        "step_race_time_ms_max": max(
            (float(item.get("step_race_time_ms", 0.0)) for item in telemetry), default=0.0
        ),
        **_episode_telemetry_metrics(telemetry),
    }


def episode_metrics(result: Any) -> dict[str, float]:
    telemetry = result.artifact.telemetry
    if not telemetry:
        return {
            "progress_pct": 0.0,
            "progress_m": 0.0,
            "episode_elapsed_s": 0.0,
            "race_time_s": 0.0,
            **_episode_telemetry_metrics(()),
        }
    final = telemetry[-1]
    return {
        "progress_pct": float(final.get("progress_pct", 0.0)),
        "progress_m": float(final.get("progress_m", 0.0)),
        "episode_elapsed_s": float(final.get("episode_elapsed_s", 0.0)),
        "race_time_s": float(final.get("race_time_ms", 0.0)) / 1_000.0,
        **_episode_telemetry_metrics(telemetry),
    }


def _episode_telemetry_metrics(
    telemetry: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    if not telemetry:
        return _empty_telemetry_metrics()
    controller = [float(item.get("controller_apply_ms", 0.0)) for item in telemetry]
    wait = [float(item.get("telemetry_wait_ms", 0.0)) for item in telemetry]
    skipped = [float(item.get("telemetry_skipped_frames", 0.0)) for item in telemetry]
    return {
        **_latency_metrics(controller, wait),
        "telemetry_skipped_frames_total": sum(skipped),
        "telemetry_skipped_frames_mean": sum(skipped) / len(skipped),
        "telemetry_skipped_frames_max": max(skipped),
        "telemetry_steps_with_skipped_frames_fraction": sum(value > 0 for value in skipped)
        / len(skipped),
    }


def _empty_telemetry_metrics() -> dict[str, float]:
    return {
        "controller_apply_ms_mean": 0.0,
        "controller_apply_ms_max": 0.0,
        "telemetry_wait_ms_mean": 0.0,
        "telemetry_wait_ms_max": 0.0,
        "telemetry_skipped_frames_total": 0.0,
        "telemetry_skipped_frames_mean": 0.0,
        "telemetry_skipped_frames_max": 0.0,
        "telemetry_steps_with_skipped_frames_fraction": 0.0,
    }


def _latency_metrics(controller: list[float], wait: list[float]) -> dict[str, float]:
    return {
        "controller_apply_ms_mean": sum(controller) / len(controller),
        "controller_apply_ms_max": max(controller),
        "telemetry_wait_ms_mean": sum(wait) / len(wait),
        "telemetry_wait_ms_max": max(wait),
    }


def _state_dict(component: object) -> Mapping[str, object]:
    method = getattr(component, "state_dict", None)
    if not callable(method):
        raise TypeError(f"{type(component).__name__} has no state_dict()")
    state = method()
    if not isinstance(state, Mapping):
        raise TypeError(f"{type(component).__name__}.state_dict() must return a mapping")
    return state


def _load_state_dict(component: object, state: object) -> None:
    if not isinstance(state, Mapping):
        raise TypeError("checkpoint component state must be a mapping")
    method = getattr(component, "load_state_dict", None)
    if not callable(method):
        raise TypeError(
            f"{type(component).__name__} cannot resume because it has no load_state_dict()"
        )
    method(state)
