"""TrackmaniaRL — extensible reinforcement-learning SDK for Trackmania."""

from trackmaniarl._version import __version__
from trackmaniarl.api import (
    FitResult,
    InferencePolicy,
    evaluate,
    export_policy,
    fit,
    initial_policy,
    load_policy,
)
from trackmaniarl.core import RunSpec, Trainer, resolve_run
from trackmaniarl.core.checkpoints.schema import checkpoint_paths
from trackmaniarl.core.runtime.validation import validate_run
from trackmaniarl.recipes.cpu import cpu_dqn

__all__ = [
    "FitResult",
    "InferencePolicy",
    "RunSpec",
    "Trainer",
    "__version__",
    "checkpoint_paths",
    "cpu_dqn",
    "evaluate",
    "export_policy",
    "fit",
    "initial_policy",
    "load_policy",
    "resolve_run",
    "validate_run",
]
