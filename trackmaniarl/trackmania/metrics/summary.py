"""Translate driving measurements into stable wire and logging keys."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from trackmaniarl.trackmania.metrics.controls import optional_measurement
from trackmaniarl.trackmania.metrics.episode import REWARD_FIELDS


def driving_summary(info: Mapping[str, Any]) -> dict[str, Any]:
    termination = str(info.get("termination_reason") or "max_steps")
    return {
        **_reward_summary(info),
        **_progress_summary(info),
        **_control_usage_summary(info),
        **_step_race_time_summary(info),
        **_control_timing_summary(info),
        **_telemetry_summary(info),
        **_outcome_summary(info, termination),
        **{
            key: optional_measurement(value)
            for key, value in info.items()
            if key.startswith(("progress_bin/", "start/")) or key == "peak_progress_pct"
        },
    }


def _reward_summary(info: Mapping[str, Any]) -> dict[str, float]:
    return {
        key.replace("reward_", "reward/", 1): float(info.get(key, 0.0)) for key in REWARD_FIELDS
    }


def _progress_summary(info: Mapping[str, Any]) -> dict[str, float | int | None]:
    return {
        "pace/reference_time_s": float(info.get("reference_time_s", 0.0)),
        "pace/time_debt_s": float(info.get("time_debt_s", 0.0)),
        "progress/nearest_distance_m": float(info.get("nearest_distance_m", 0.0)),
        "progress/accepted_delta_m": float(info.get("accepted_progress_delta_m", 0.0)),
        "progress/window_m": float(info.get("window_progress_m", 0.0)),
        "progress/steps_since": float(info.get("steps_since_progress", 0.0)),
        "potential/progress": float(info.get("potential_progress", 0.0)),
        "velocity/projected_mps": float(info.get("projected_velocity_mps", 0.0)),
        "velocity/ratio": float(info.get("projected_velocity_ratio", 0.0)),
        "velocity/ratio_mean": float(info.get("projected_velocity_ratio_mean", 0.0)),
        "velocity/ratio_max": float(info.get("projected_velocity_ratio_max", 0.0)),
        "collision/count": int(info.get("collision_count", 0)),
        "collision/detected_count": int(info.get("collision_detected_count", 0)),
        "collision/penalty_observed_steps": int(info.get("collision_penalty_observed_steps", 0)),
        "collision/signal_observed_steps": int(info.get("collision_signal_observed_steps", 0)),
    }


def _control_usage_summary(info: Mapping[str, Any]) -> dict[str, float]:
    keys = (
        "gas_fraction",
        "brake_fraction",
        "brake_tap_fraction",
        "steer_abs_mean",
        "pedal_coverage",
        "pedal_measurement_count",
        "pedal_overlap_gt_025_fraction",
    )
    return {
        f"control/{key}": val
        for key in keys
        if (val := optional_measurement(info.get(f"control_{key}"))) is not None
    }


def _step_race_time_summary(info: Mapping[str, Any]) -> dict[str, float]:
    return {
        "timing/step_race_ms_mean": float(info.get("step_race_time_ms_mean", 0.0)),
        "timing/step_race_ms_p99": float(info.get("step_race_time_ms_p99", 0.0)),
        "timing/step_race_ms_max": float(info.get("step_race_time_ms_max", 0.0)),
        "timing/step_race_measurement_count": float(
            info.get("step_race_time_measurement_count", 0.0)
        ),
        "timing/step_race_measurements_valid": float(
            info.get("step_race_time_measurements_valid", 0.0)
        ),
    }


def _control_timing_summary(info: Mapping[str, Any]) -> dict[str, float]:
    return {
        "controller_apply_ms_mean": float(info.get("controller_apply_ms_mean", 0.0)),
        "controller_apply_ms_max": float(info.get("controller_apply_ms_max", 0.0)),
        "telemetry_wait_ms_mean": float(info.get("telemetry_wait_ms_mean", 0.0)),
        "telemetry_wait_ms_max": float(info.get("telemetry_wait_ms_max", 0.0)),
        "timing/step_race_invalid_measurements": float(
            info.get("step_race_time_invalid_measurements", 0.0)
        ),
        "timing/step_race_over_100ms_fraction": float(
            info.get("step_race_time_over_100ms_fraction", 0.0)
        ),
    }


def _telemetry_summary(info: Mapping[str, Any]) -> dict[str, float]:
    return {
        "telemetry_skipped_frames_total": float(info.get("telemetry_skipped_frames_total", 0.0)),
        "telemetry_skipped_frames_mean": float(info.get("telemetry_skipped_frames_mean", 0.0)),
        "telemetry_skipped_frames_max": float(info.get("telemetry_skipped_frames_max", 0.0)),
        "telemetry_steps_with_skipped_frames_fraction": float(
            info.get("telemetry_steps_with_skipped_frames_fraction", 0.0)
        ),
        "telemetry/error": float(info.get("telemetry_error", 0.0)),
    }


def _outcome_summary(info: Mapping[str, Any], termination: str) -> dict[str, float | str | None]:
    finished = termination == "finished"
    race_time_s = float(info.get("race_time_ms", 0.0)) / 1_000.0
    return {
        "progress_pct": float(info.get("progress_pct", 0.0)),
        "progress_m": float(info.get("progress_m", 0.0)),
        "duration_s": float(info.get("episode_elapsed_s", 0.0)),
        "race_time_s": race_time_s,
        "finish_time_s": race_time_s if finished else 0.0,
        "finish_time_source": info.get("finish_time_source", "race_clock")
        if finished and race_time_s > 0
        else None,
        "finished": float(finished),
        "termination": termination,
        "termination/finished": float(finished),
        "termination/no_progress": float(termination == "no_progress"),
        "termination/slow_progress": float(termination == "slow_progress"),
        "termination/off_track": float(termination == "off_track"),
        "termination/time_limit": float(termination == "time_limit"),
        "termination/max_steps": float(termination == "max_steps"),
        "termination/telemetry_error": float(termination == "telemetry_error"),
        **_native_episode_clock_summary(info),
    }


def _native_episode_clock_summary(info: Mapping[str, Any]) -> dict[str, float | str]:
    """Keep actual cross-process clock witnesses; absent timing stays absent."""
    keys = ("episode_started_monotonic", "episode_observed_monotonic")
    if any(key not in info for key in keys):
        return {}
    result: dict[str, float | str] = {f"timing/{key}": float(info[key]) for key in keys}
    for key in ("actor", "episode"):
        value = info.get(key)
        if isinstance(value, str) and value:
            result[f"headless/environment_{key}"] = value
    return result
