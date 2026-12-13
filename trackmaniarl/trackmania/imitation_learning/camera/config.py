"""Build camera behavior cloning settings from a matching IQN run."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

_MODELS = "trackmaniarl.trackmania.imitation_learning.camera.models"


def behavior_cloning_config(rl_config: dict[str, Any]) -> dict[str, Any]:
    """Derive a separate run without changing the source configuration."""
    config = deepcopy(rl_config)
    config["run_id"] = rl_config["run_id"].removesuffix("-iqn") + "-bc"
    config.pop("distributed", None)
    components = config["components"]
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
            "execution": {"device": "auto", "precision": "float32"},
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
