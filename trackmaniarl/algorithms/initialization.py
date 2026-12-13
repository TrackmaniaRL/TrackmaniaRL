"""Optional BC initialization shared by actor-critic learners."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict


class ActorInitializationOptions(TypedDict, total=False):
    model_initialization_checkpoint: str | Path | None
    base_dir: str | Path
    warm_start_submodules: tuple[str, ...]
    warm_start_metadata: Mapping[str, Any] | None
    warm_start_action_prior: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class ActorInitialization:
    model_initialization_checkpoint: str | Path | None = None
    base_dir: str | Path = "."
    warm_start_submodules: tuple[str, ...] = ("actor",)
    warm_start_metadata: Mapping[str, Any] | None = None
    warm_start_action_prior: bool = False

    @property
    def initialization_path(self) -> Path | None:
        if self.model_initialization_checkpoint is None:
            return None
        return (Path(self.base_dir) / self.model_initialization_checkpoint).resolve()
