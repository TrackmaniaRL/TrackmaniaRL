"""Validate and convert checkpoints for composite value networks."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any, cast

from trackmaniarl.algorithms.common.optimization import AdaptiveGradientClipper
from trackmaniarl.algorithms.common.torch import checkpoint_count
from trackmaniarl.algorithms.value_based.objectives import ValueObjective
from trackmaniarl.core.checkpoints import validate_checkpoint_v2, validate_policy_checkpoint_v2
from trackmaniarl.models.composite import CompositeValueModel


def state_dict_for_policy(
    model: CompositeValueModel, checkpoint: Mapping[str, Any], policy_state: Mapping[str, Any]
) -> Mapping[str, Any]:
    expected = set(model.state_dict())
    if set(policy_state) != expected:
        raise ValueError("evaluated policy state does not match composite value model")
    state = dict(checkpoint)
    modules = module_state_from_flat(policy_state)
    state["online"] = modules
    state["target"] = deepcopy(modules)
    state["optimizers"] = _fresh_policy_optimizers(state)
    return state


def _fresh_policy_optimizers(state: Mapping[str, Any]) -> Mapping[str, Any]:
    optimizers = dict(cast(Mapping[str, Any], state["optimizers"]))
    optimizers["main"] = _clear_optimizer_state(optimizers["main"])
    optimizers["strategy"] = _clear_optimizer_state(optimizers["strategy"])
    return optimizers


def _clear_optimizer_state(value: object) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("checkpoint optimizer state must be a mapping")
    result = deepcopy(dict(value))
    result["state"] = {}
    return result


def _validate_rescaling(state: Mapping[str, Any], *, value_rescaling: bool) -> None:
    runtime = state.get("runtime", {})
    if not isinstance(runtime, Mapping):
        raise ValueError("invalid checkpoint runtime metadata")
    if "value_rescaling" in runtime:
        if runtime["value_rescaling"] is not value_rescaling:
            raise ValueError("checkpoint value_rescaling does not match the learner")
    elif value_rescaling:
        warnings.warn(
            "Legacy checkpoint has no value_rescaling metadata. Verify the original configuration. "
            "Action selection now decodes each quantile before averaging.",
            RuntimeWarning,
            stacklevel=3,
        )


def validate_training_state(
    model: CompositeValueModel, state: Mapping[str, Any], *, value_rescaling: bool
) -> int:
    validate_checkpoint_v2(state)
    training = cast(Mapping[str, Any], state["training"])
    count = checkpoint_count(training["update_count"], "value checkpoint update_count")
    _validate_rescaling(state, value_rescaling=value_rescaling)
    if state["architecture_fingerprint"] != model.architecture_fingerprint():
        raise ValueError("checkpoint architecture fingerprint does not match the model")
    return count


def restore_clipper(clipper: AdaptiveGradientClipper | None, training: Mapping[str, Any]) -> None:
    schedules = cast(Mapping[str, Any], training["schedules"])
    clipper_state = schedules["adaptive_gradient_clipper"]
    if clipper is None:
        if clipper_state is not None:
            raise ValueError("checkpoint gradient clipper does not match configuration")
        return
    if not isinstance(clipper_state, Mapping):
        raise ValueError("checkpoint is missing adaptive gradient clipper state")
    clipper.load_state_dict(clipper_state, strict=True)


def load_policy_state(
    model: CompositeValueModel, state: Mapping[str, Any], *, value_rescaling: bool
) -> None:
    validate_policy_checkpoint_v2(state)
    _validate_rescaling(state, value_rescaling=value_rescaling)
    _validate_policy_architecture(model, state["architecture_fingerprint"])
    load_modules(model, cast(Mapping[str, Any], state["online"]))


def _validate_policy_architecture(model: CompositeValueModel, fingerprint: str) -> None:
    if fingerprint == model.architecture_fingerprint():
        return
    if fingerprint != model.legacy_architecture_fingerprint():
        raise ValueError("checkpoint architecture fingerprint does not match the model")
    warnings.warn(
        "Legacy checkpoint fingerprint cannot verify non-tensor model settings. "
        "Use the original model configuration when loading this checkpoint.",
        RuntimeWarning,
        stacklevel=3,
    )


_MODULES = ("encoder", "temporal", "head", "strategy")


def module_state(model: CompositeValueModel) -> dict[str, Mapping[str, Any]]:
    return {name: getattr(model, name).state_dict() for name in _MODULES}


def load_modules(model: CompositeValueModel, state: Mapping[str, Any]) -> None:
    for name in _MODULES:
        getattr(model, name).load_state_dict(state[name], strict=True)


def module_state_from_flat(state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    modules: dict[str, dict[str, Any]] = {name: {} for name in _MODULES}
    for name, value in state.items():
        prefix, separator, parameter = name.partition(".")
        if not separator or prefix not in modules:
            raise ValueError(f"unknown composite policy tensor {name!r}")
        modules[prefix][parameter] = value
    return modules


def objective_state(objectives: Sequence[ValueObjective]) -> list[Mapping[str, Any] | None]:
    result: list[Mapping[str, Any] | None] = []
    for objective in objectives:
        state_dict = getattr(objective, "state_dict", None)
        result.append(dict(state_dict()) if callable(state_dict) else None)
    return result


def load_objective_state(objectives: Sequence[ValueObjective], states: Sequence[Any]) -> None:
    if len(states) != len(objectives):
        raise ValueError("checkpoint objective count does not match configuration")
    for objective, state in zip(objectives, states, strict=True):
        if state is None:
            continue
        loader = getattr(objective, "load_state_dict", None)
        if not callable(loader) or not isinstance(state, Mapping):
            raise ValueError("checkpoint objective state is incompatible")
        loader(state)
