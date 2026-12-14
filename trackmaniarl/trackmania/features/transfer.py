"""Observation semantics shared by paired BC and online sensor pipelines."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.trackmania.actions import BRAKE_TAP_ACTION_IDS
from trackmaniarl.trackmania.features.lidar_config import LidarFeatureConfig
from trackmaniarl.trackmania.vision.capture import WindowCaptureConfig
from trackmaniarl.trackmania.vision.environment import CaptureRegion


def sensor_metadata(
    spec: RunSpec, *, images: dict[str, Any] | None = None, lidar: LidarFeatureConfig | None = None
) -> dict[str, Any]:
    env = spec.components.environment
    settings = {} if env is None else env.model_dump(mode="json")["kwargs"]
    config = settings.get("config", {})
    contract: dict[str, Any] = {
        "version": 1,
        "decision_interval_ms": config.get("decision_interval_ms"),
    }
    if contract["decision_interval_ms"] is None:
        contract["action_repeat_frames"] = config.get("action_repeat_frames", 4)
    if images is not None:
        contract["vision"] = images
        window = settings.get("window_capture")
        if window is not None:
            contract["window_capture"] = WindowCaptureConfig.model_validate(window).model_dump(
                mode="json"
            )
        else:
            contract["capture"] = CaptureRegion.model_validate(
                settings.get("capture") or {}
            ).model_dump(mode="json")
    if lidar is not None:
        features = asdict(lidar)
        # Map locations are run provenance, not encoder dimensions. Preserve
        # the presence of pace features but never embed a machine-specific path.
        for key in ("base_dir", "geometry_path", "expected_map_uid"):
            features.pop(key)
        features["pace_features"] = features.pop("pace_reference_path") is not None
        features["reference_speed_offsets_m"] = list(features["reference_speed_offsets_m"])
        contract["lidar"] = features
    metadata = {
        "sensor_contract": contract,
        "action_ids": list(config.get("compact_action_ids") or BRAKE_TAP_ACTION_IDS),
    }
    # With current controls masked, older BC frames still expose past controls.
    # A sequence of individually masked RL frames cannot reproduce those inputs.
    if (
        images is None
        and lidar is not None
        and lidar.history_length == 1
        and not lidar.include_control_inputs
        and spec.training.sequence_length > 1
    ):
        metadata["gru_window_contract"] = {
            **contract,
            "lidar": {**contract["lidar"], "history_length": spec.training.sequence_length},
        }
    return metadata
