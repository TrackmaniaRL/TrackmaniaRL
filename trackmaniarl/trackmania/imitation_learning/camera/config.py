"""Build camera behavior cloning settings from a matching IQN run."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import numpy as np

from trackmaniarl.core.config.spec import RunSpec
from trackmaniarl.trackmania.actions import BRAKE_TAP_ACTION_IDS, select_brake_tap_actions
from trackmaniarl.trackmania.vision.driving import DrivingVisionConfig

_MODELS = "trackmaniarl.trackmania.imitation_learning.camera.models"


def behavior_cloning_config(rl_config: dict[str, Any]) -> dict[str, Any]:
    """Derive a separate run without changing the source configuration."""
    config = deepcopy(rl_config)
    config["run_id"] = rl_config["run_id"].removesuffix("-iqn") + "-bc"
    config.pop("distributed", None)
    components = config["components"]
    options = components["learner"]["kwargs"]
    config.setdefault("metadata", {})["deployment_action_ids"] = options.get("policy_action_ids")
    execution = {**options.get("execution", {}), "precision": "float32"}
    channels = components["model_factory"]["kwargs"]["encoder"]["kwargs"]["channels"]
    components["learner"] = {
        "class_path": "trackmaniarl.trackmania.imitation_learning:BehaviorCloningLearner",
        "kwargs": {
            "learning_rate": 0.0001,
            "label_smoothing": 0.01,
            "class_weight_power": 0.25,
            "max_steps": 3000,
            "validation_interval": 100,
            "early_stopping_patience": 10,
            "gradient_clip_norm": 5.0,
            "execution": execution,
        },
    }
    components["model_factory"] = {
        "class_path": f"{_MODELS}:DrivingBehaviorCloningModelFactory",
        "kwargs": {"channels": channels, "burn_in": 8},
    }
    components["replay_store"]["kwargs"]["capacity"] = 128
    config["training"] = {
        "batch_size": 16,
        "sequence_length": 32,
        "n_step": 1,
        "gamma": rl_config["training"]["gamma"],
        "metrics_interval_updates": 25,
    }
    if rl_config["components"]["model_factory"]["class_path"].endswith(
        ":DrivingStackValueModelFactory"
    ):
        encoder = rl_config["components"]["model_factory"]["kwargs"]["encoder"]["kwargs"]
        if encoder.get("frame_stack", 4) != 4:
            raise ValueError("camera stack BC currently requires four frames")
        components["model_factory"] = {
            "class_path": f"{_MODELS}:DrivingStackBehaviorCloningModelFactory",
            "kwargs": {"channels": channels, "shift_padding": encoder.get("shift_padding", 4)},
        }
        config["training"]["sequence_length"] = 4
    return config


def require_canonical_actions(action_ids: Sequence[int] | None) -> None:
    """Recorded labels index the full action table, regardless of the deployment mask."""
    if action_ids is not None and tuple(action_ids) != BRAKE_TAP_ACTION_IDS:
        raise ValueError("driving BC requires the canonical environment action space")


def camera_identity(spec: RunSpec) -> dict[str, Any]:
    environment = spec.components.environment
    if environment is None:
        raise ValueError("camera policy requires a vision environment")
    settings = environment.kwargs["config"]
    require_canonical_actions(settings.get("compact_action_ids"))
    pipeline = spec.components.feature_pipeline
    features = DrivingVisionConfig.model_validate(pipeline.kwargs.get("config", {}))
    ids = spec.components.learner.kwargs.get("policy_action_ids")
    if spec.components.learner.class_path.endswith(":BehaviorCloningLearner"):
        ids = spec.metadata["deployment_action_ids"]
    if ids is None:
        ids = BRAKE_TAP_ACTION_IDS
    if (
        not ids
        or len(set(ids)) != len(ids)
        or any(type(i) is not int or i not in BRAKE_TAP_ACTION_IDS for i in ids)
    ):
        raise ValueError("invalid deployment action IDs")
    return {
        "version": "driving-vision-v1",
        "pipeline": pipeline.class_path,
        "features": features.model_dump(mode="json"),
        "capture": environment.model_dump(mode="json")["kwargs"]["capture"],
        "interval_ms": settings["decision_interval_ms"],
        "map_uid": settings["expected_map_uid"],
        "actions": np.asarray(select_brake_tap_actions(None)[1]).tolist(),
        "deployment_action_ids": list(ids),
    }
