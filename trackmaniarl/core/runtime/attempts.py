"""Resolve the artifact directory and warm-start identity for a training attempt."""

from __future__ import annotations

import json
import re
import stat
from pathlib import Path

from trackmaniarl.core.config.spec import RunSpec

_FILE_CHECKPOINT_CODECS = frozenset(
    {
        "trackmaniarl.core.checkpoints.codecs:TorchCheckpointCodec",
        "trackmaniarl.core.checkpoints.codecs:JsonCheckpointCodec",
    }
)


def fresh_attempt(spec: RunSpec, directory: Path) -> RunSpec:
    """Choose the first unused local run ID, keeping earlier attempts intact."""
    artifacts = directory / spec.artifacts_dir
    if not (artifacts / spec.run_id).exists():
        return spec
    index = 1
    while (artifacts / f"{spec.run_id}-{index}").exists():
        index += 1
    return spec.model_copy(update={"run_id": f"{spec.run_id}-{index}"})


def reserve_attempt(spec: RunSpec, directory: Path) -> RunSpec:
    """Reserve a fresh run directory before starting constructors or workers."""
    while True:
        attempt = fresh_attempt(spec, directory)
        target = directory / attempt.artifacts_dir / attempt.run_id
        try:
            target.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            if target.is_symlink() and not target.exists():
                raise
            continue
        return attempt


def checkpoint_attempt(spec: RunSpec, directory: Path, checkpoint: str | Path) -> RunSpec:
    """Only the checkpoint's own directory is safe to resume in place."""
    # Custom codecs may resolve a path through their own storage backend.
    codec = spec.components.checkpoint_codec.class_path
    if codec in _FILE_CHECKPOINT_CODECS and not stat.S_ISREG(Path(checkpoint).stat().st_mode):
        raise ValueError(f"Expected a regular checkpoint file: {checkpoint}")
    original = original_attempt(spec, directory, checkpoint)
    if original is not None:
        return original
    target = directory / spec.artifacts_dir / spec.run_id
    try:
        target.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Cannot resume an external checkpoint into existing run {target}. "
            "Choose a fresh run ID or use the original run directory."
        ) from exc
    return spec


def original_attempt(spec: RunSpec, directory: Path, checkpoint: str | Path) -> RunSpec | None:
    """Recover a numbered sibling and any CLI warm-start override from its manifest."""
    path = Path(checkpoint).resolve()
    run_dir = path.parent.parent
    if (
        path.parent.name != "checkpoints"
        or run_dir.parent != (directory / spec.artifacts_dir).resolve()
        or not re.fullmatch(rf"{re.escape(spec.run_id)}(?:-[1-9][0-9]*)?", run_dir.name)
    ):
        return None
    resumed = spec.model_copy(update={"run_id": run_dir.name})
    return _restore_warm_start_identity(resumed, run_dir)


def _restore_warm_start_identity(spec: RunSpec, run_dir: Path) -> RunSpec:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return spec
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    initialization = _manifest_initialization(manifest)
    if (
        not isinstance(initialization, str)
        or "model_initialization_checkpoint" in spec.components.learner.kwargs
    ):
        return spec
    return with_model_initialization(spec, Path(initialization))


def _manifest_initialization(manifest: object) -> object:
    if not isinstance(manifest, dict):
        raise TypeError("manifest.json must contain an object")
    section = manifest
    for key in ("config", "components", "learner", "kwargs"):
        child = section.get(key)
        if not isinstance(child, dict):
            raise TypeError(f"manifest {key} must contain an object")
        section = child
    return section.get("model_initialization_checkpoint")


def with_model_initialization(spec: RunSpec, checkpoint: Path) -> RunSpec:
    learner = spec.components.learner
    kwargs = dict(learner.kwargs)
    kwargs["model_initialization_checkpoint"] = str(checkpoint)
    learner = learner.model_copy(update={"kwargs": kwargs})
    components = spec.components.model_copy(update={"learner": learner})
    return spec.model_copy(update={"components": components})
