"""Trackmania-specific feature, action and map identity."""

from __future__ import annotations

import hashlib
from typing import Any


def fingerprint_contracts() -> dict[str, Any]:
    from trackmaniarl.trackmania.actions import build_brake_tap_action_table
    from trackmaniarl.trackmania.features import LidarFeaturePipeline

    _, action_table = build_brake_tap_action_table()
    action_bytes = b"".join(item.tobytes() for item in action_table)
    return {
        "action_table_sha256": hashlib.sha256(action_bytes).hexdigest(),
        "feature_schema": LidarFeaturePipeline.schema_version,
        "feature_fields": LidarFeaturePipeline.source_fields,
    }


def validate_pipeline_binding(pipeline: Any, asset: Any, map_spec: Any) -> None:
    """Require a known map-independent pipeline or explicit map attestation."""
    from trackmaniarl.builtins.features import TransitionFeaturePipeline
    from trackmaniarl.core.runtime.components import IdentityFeaturePipeline
    from trackmaniarl.trackmania.common_training.features import CommonFeaturePipeline
    from trackmaniarl.trackmania.features import LidarFeaturePipeline, TelemetryFeaturePipeline
    from trackmaniarl.trackmania.native_headless.vision.pipeline import RibbonVisionFeaturePipeline
    from trackmaniarl.trackmania.reward.points import RewardPoints
    from trackmaniarl.trackmania.vision import PreparedVisionFeaturePipeline, VisionFeaturePipeline
    from trackmaniarl.trackmania.vision.driving import DrivingVisionFeaturePipeline
    from trackmaniarl.trackmania.vision.multimodal import LidarVisionFeaturePipeline

    if type(pipeline) in (
        IdentityFeaturePipeline,
        TelemetryFeaturePipeline,
        TransitionFeaturePipeline,
        CommonFeaturePipeline,
        DrivingVisionFeaturePipeline,
        VisionFeaturePipeline,
        PreparedVisionFeaturePipeline,
        RibbonVisionFeaturePipeline,
    ):
        return
    if type(pipeline) is LidarVisionFeaturePipeline:
        validate_pipeline_binding(pipeline.lidar, asset, map_spec)
        return
    if type(pipeline) is LidarFeaturePipeline:
        geometry = pipeline.geometry
        if geometry.map_uid != map_spec.expected_map_uid:
            raise ValueError("scheduled evaluation pipeline geometry differs from the pinned map")
        if isinstance(asset, RewardPoints):
            # A reward-points file and a boundary-geometry file have distinct
            # asset hashes even when both were built from the same map. Bind
            # both to the map bytes rather than comparing the asset hashes.
            if not asset.map_sha256 or geometry.map_sha256 != asset.map_sha256:
                raise ValueError(
                    "scheduled evaluation pipeline geometry differs from the pinned map"
                )
            geometry.validate_map(map_spec.map_path)
        elif geometry.sha256 != asset.sha256:
            raise ValueError("scheduled evaluation pipeline geometry differs from the pinned map")
        return
    validate = getattr(pipeline, "validate_scheduled_evaluation_map", None)
    if not callable(validate):
        raise ValueError("feature pipeline must attest its scheduled evaluation map binding")
    validate(map_spec)
