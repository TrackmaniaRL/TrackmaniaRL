"""Resolve configured classes consistently for instantiation and fingerprinting."""

import importlib
from typing import Any

# Saved RunSpecs may still refer to the former per-experiment modules.
_GRAPH_IQN = "trackmaniarl.experiments.graph_iqn"
_LEGACY_GRAPH_MODULES = frozenset(f"{_GRAPH_IQN}_v{version}" for version in (2, 3, 4, 5, 6))


def import_symbol(path: str) -> Any:
    """Import ``package.module:Symbol`` with an actionable error."""

    module_name, separator, symbol_name = path.partition(":")
    if not separator:
        raise ValueError(f"Component path must be 'module:Symbol', got {path!r}")
    if module_name in _LEGACY_GRAPH_MODULES:
        module_name = _GRAPH_IQN
    try:
        module = importlib.import_module(module_name)
        return getattr(module, symbol_name)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"Could not import component {path!r}: {exc}") from exc


# Checkpoints identify model classes by their original Python paths. Only
# remap concrete classes that moved. Subclasses retain their own identities.
_GRAPH_MODELS = "trackmaniarl.trackmania.models.graph"
_CHECKPOINT_MODULES = {
    f"{_GRAPH_MODELS}.encoders": _GRAPH_IQN,
    "trackmaniarl.trackmania.models.lidar": "trackmaniarl.trackmania.encoders",
    "trackmaniarl.trackmania.vision.models": "trackmaniarl.trackmania.vision_models",
    "trackmaniarl.trackmania.vision.multimodal": "trackmaniarl.trackmania.multimodal",
}
_CHECKPOINT_CLASSES = {
    (f"{_GRAPH_MODELS}.encoders", "TrackGnnSimbaEncoderV2"): f"{_GRAPH_IQN}_v2",
    (f"{_GRAPH_MODELS}.adapters", "TrackGnnSimbaEncoderV3"): f"{_GRAPH_IQN}_v3",
    (f"{_GRAPH_MODELS}.adapters", "TrackGnnSimbaEncoderV4"): f"{_GRAPH_IQN}_v4",
    (f"{_GRAPH_MODELS}.recovery", "TrackGnnSimbaEncoderV5"): f"{_GRAPH_IQN}_v5",
    (f"{_GRAPH_MODELS}.recovery", "IncidentGatedTrackGnnSimbaEncoderV6"): f"{_GRAPH_IQN}_v6",
    (
        f"{_GRAPH_MODELS}.recovery",
        "BatchedIncidentEncoder",
    ): "trackmaniarl.experiments.full_qr.components",
}


def checkpoint_class_path(cls: type[object]) -> str:
    """Identify a model in saved weights independently of internal file moves."""
    module, name = cls.__module__, cls.__qualname__
    origin = _CHECKPOINT_CLASSES.get((module, name), _CHECKPOINT_MODULES.get(module, module))
    return f"{origin}:{name}"
