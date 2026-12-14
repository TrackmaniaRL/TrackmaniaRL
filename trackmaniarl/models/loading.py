"""Module-level warm starts for value and actor-critic models."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from trackmaniarl.core.checkpoints.codecs import TorchCheckpointCodec
from trackmaniarl.core.checkpoints.schema import validate_policy_checkpoint_v2
from trackmaniarl.models import bc_transfer
from trackmaniarl.models.composite import CompositeValueModel
from trackmaniarl.models.temporal import GruTemporalCore


@dataclass(frozen=True, slots=True)
class WarmStartReport:
    source: str
    matched: tuple[str, ...]
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    shape_mismatch: tuple[str, ...]

    def write(self, path: Path) -> None:
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(path)

    def record(self, run_dir: Path) -> None:
        path = run_dir / "manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"run manifest must exist before warm-start setup: {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.write(run_dir / "warm-start.json")
        manifest["warm_start"] = asdict(self)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(path)


@dataclass(frozen=True, slots=True)
class WarmStartOptions:
    submodules: tuple[str, ...] = ("encoder", "temporal", "head", "strategy")
    required_tensors: tuple[str, ...] = ()
    metadata: Mapping[str, Any] | None = None
    action_prior: bool = False


@dataclass(frozen=True, slots=True)
class _WarmStartState:
    checkpoint: Path
    target: Mapping[str, torch.Tensor]
    mapped: Mapping[str, torch.Tensor]
    options: WarmStartOptions


@dataclass(frozen=True, slots=True)
class _TensorMatches:
    matched: list[str]
    mismatch: list[str]


def warm_start_composite_model(
    model: CompositeValueModel,
    checkpoint: Path,
    options: WarmStartOptions,
) -> WarmStartReport:
    _validate_options(options, checkpoint)
    payload = TorchCheckpointCodec().load(checkpoint)
    _validate_metadata(payload, options, model)
    if payload.get("schema_version") == "trackmaniarl-bc-policy-v2":
        matched = apply_bc_weights(model, payload["learner"], options)
        return WarmStartReport(str(checkpoint), matched, (), (), ())
    if options.action_prior:
        raise ValueError("an action prior requires a BC policy")
    source = _source_state(payload)
    target = {name: value.detach().clone() for name, value in model.state_dict().items()}
    matches = _apply_tensors(target, source, options)
    if not matches.matched:
        raise ValueError("warm-start checkpoint has no compatible model tensors")
    report = _warm_start_report(_WarmStartState(checkpoint, target, source, options), matches)
    if "camera_identity" in payload:
        modules = {"encoder", "temporal", "head"}

        def relevant(name: str) -> bool:
            return name.partition(".")[0] in modules

        expected = {name for name in target if relevant(name)}
        supplied = {name for name in source if relevant(name)}
        if expected != supplied or not expected.issubset(matches.matched):
            raise ValueError("camera warm-start requires complete, shape-compatible model tensors")
    model.load_state_dict(bc_transfer.preserve_index_buffers(model, target), strict=True)
    return report


def _validate_options(options: WarmStartOptions, checkpoint: Path) -> None:
    if not options.submodules or any(
        name not in {"encoder", "temporal", "head", "strategy"} for name in options.submodules
    ):
        raise ValueError("warm-start submodules must select composite model components")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"warm-start checkpoint does not exist: {checkpoint}")


def _apply_tensors(
    target: Mapping[str, torch.Tensor],
    mapped: Mapping[str, torch.Tensor],
    options: WarmStartOptions,
) -> _TensorMatches:
    matched: list[str] = []
    mismatch: list[str] = []
    for name, value in mapped.items():
        expected = target.get(name)
        if expected is None or name.partition(".")[0] not in options.submodules:
            continue
        if expected.dtype != value.dtype or expected.shape != value.shape:
            mismatch.append(name)
            continue
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"warm-start tensor {name} contains non-finite values")
        expected.copy_(value.to(device=expected.device))
        matched.append(name)
    return _TensorMatches(matched, mismatch)


def _warm_start_report(state: _WarmStartState, matches: _TensorMatches) -> WarmStartReport:
    missing = sorted(
        name
        for name in state.target
        if name.partition(".")[0] in state.options.submodules and name not in matches.matched
    )
    absent_required = sorted(set(state.options.required_tensors) - set(matches.matched))
    if absent_required:
        raise ValueError(f"warm-start is missing required tensors: {absent_required}")
    unexpected = sorted(set(state.mapped) - set(state.target))
    return WarmStartReport(
        str(state.checkpoint),
        tuple(sorted(matches.matched)),
        tuple(missing),
        tuple(unexpected),
        tuple(sorted(matches.mismatch)),
    )


def _source_state(checkpoint: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    learner = checkpoint["learner"]
    if not isinstance(learner, Mapping):
        raise ValueError("warm-start checkpoint has no learner mapping")
    validate_policy_checkpoint_v2(learner)
    online = learner["online"]
    if not isinstance(online, Mapping):
        raise ValueError("warm-start checkpoint has no online composite model state")
    return _flatten_modules(online)


def _flatten_modules(online: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    flattened: dict[str, torch.Tensor] = {}
    for module, values in online.items():
        if not isinstance(values, Mapping):
            raise ValueError(f"warm-start module {module!r} is not a tensor mapping")
        for name, value in values.items():
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"warm-start tensor {module}.{name} is not a tensor")
            flattened[f"{module}.{name}"] = value
    return flattened


def _validate_metadata(
    payload: Mapping[str, Any], options: WarmStartOptions, model: torch.nn.Module
) -> None:
    required = set(payload.get("required_warm_start_metadata", ()))
    if "camera_identity" in payload or (options.metadata and "camera_identity" in options.metadata):
        required.add("camera_identity")
    if "sensor_contract" in payload or (
        payload.get("schema_version") == "trackmaniarl-bc-policy-v2"
        and "camera_identity" not in payload
    ):
        required.add("sensor_contract")
    for key in required:
        if options.metadata is None or key not in options.metadata or key not in payload:
            raise ValueError(f"warm-start requires metadata for {key}")
        if payload[key] == options.metadata[key]:
            continue
        # A recurrent policy consumes one frame per step. Only the pipeline
        # can declare an equivalent supervised window for this replay length.
        if (
            key == "sensor_contract"
            and payload.get("schema_version") == "trackmaniarl-bc-policy-v2"
            and {"encoder", "temporal"}.issubset(options.submodules)
            and isinstance(model, CompositeValueModel)
            and isinstance(model.temporal, GruTemporalCore)
            and "gru_window_contract" in options.metadata
            and payload[key] == options.metadata["gru_window_contract"]
        ):
            continue
        raise ValueError(f"warm-start {key} differs from the active run")


def warm_start_actor_critic(
    model: torch.nn.Module, checkpoint: Path, options: WarmStartOptions
) -> WarmStartReport:
    payload = TorchCheckpointCodec().load(checkpoint)
    if payload.get("schema_version") != "trackmaniarl-bc-policy-v2":
        raise ValueError("actor-critic initialization requires a selected BC policy")
    _validate_metadata(payload, options, model)
    matched = apply_bc_weights(model, payload["learner"], options)
    return WarmStartReport(str(checkpoint), matched, (), (), ())


def apply_bc_weights(
    model: torch.nn.Module, learner: Mapping[str, Any], options: WarmStartOptions
) -> tuple[str, ...]:
    """Transfer an already selected BC learner after checking its observation contract."""
    state = bc_model_state(learner)
    mapped = bc_transfer.representation(model, state, options.submodules)
    if type(options.action_prior) is not bool:
        raise ValueError("warm_start_action_prior must be a boolean")
    if options.action_prior:
        branch = "encoder" if isinstance(model, CompositeValueModel) else "actor"
        if branch not in options.submodules:
            raise ValueError("BC action prior requires the policy encoder")
        temporal = any(k.startswith("temporal.") for k in state) or (
            isinstance(model, CompositeValueModel) and bool(model.temporal.state_dict())
        )
        if temporal and "temporal" not in options.submodules:
            raise ValueError("BC action prior requires the matching temporal core")
        mapped.update(bc_transfer.action_prior(model, learner, options.metadata))
    missing = sorted(set(options.required_tensors) - mapped.keys())
    if missing:
        raise ValueError(f"warm-start is missing required tensors: {missing}")
    target = model.state_dict()
    for name, tensor in mapped.items():
        dest = target.get(name)
        if dest is None or dest.dtype != tensor.dtype or dest.shape != tensor.shape:
            raise ValueError(
                f"BC warm-start requires shape-compatible tensors of the same dtype: {name}"
            )
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"warm-start tensor {name} contains non-finite values")
    # Validate all branches before a single mutation. Copy into independent parameters.
    model.load_state_dict(bc_transfer.preserve_index_buffers(model, mapped), strict=False)
    return tuple(sorted(mapped))


def bc_model_state(learner: Mapping[str, Any]) -> Mapping[str, torch.Tensor]:
    if (
        not isinstance(learner, Mapping)
        or learner.get("schema_version") != "trackmaniarl-bc-checkpoint-v2"
    ):
        raise ValueError("unsupported behavior-cloning learner checkpoint schema")
    state = learner.get("model")
    if not isinstance(state, Mapping):
        raise ValueError("BC warm-start checkpoint has no model tensor mapping")
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise ValueError("BC warm-start model must contain named tensors")
    return state
