"""Factory for recursively configured composite models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypedDict, Unpack

from torch import nn

from trackmaniarl.core.config.spec import ComponentSpec
from trackmaniarl.core.contracts import ModelContract
from trackmaniarl.core.runtime.resolution import import_symbol
from trackmaniarl.models.composite import CompositeModules, CompositeValueModel


def _component(value: ComponentSpec | Mapping[str, Any]) -> nn.Module:
    spec = value if isinstance(value, ComponentSpec) else ComponentSpec.model_validate(value)
    component = import_symbol(spec.class_path)(**spec.kwargs)
    if not isinstance(component, nn.Module):
        raise TypeError(f"{spec.class_path} must construct a torch module")
    return component


class _FactoryKwargs(TypedDict):
    encoder: ComponentSpec | Mapping[str, Any]
    temporal: ComponentSpec | Mapping[str, Any]
    head: ComponentSpec | Mapping[str, Any]
    strategy: ComponentSpec | Mapping[str, Any]


class CompositeValueModelFactory:
    model_contract = ModelContract.DISCRETE_VALUE

    def __init__(self, **kwargs: Unpack[_FactoryKwargs]) -> None:
        self.encoder = ComponentSpec.model_validate(kwargs["encoder"])
        self.temporal = ComponentSpec.model_validate(kwargs["temporal"])
        self.head = ComponentSpec.model_validate(kwargs["head"])
        self.strategy = ComponentSpec.model_validate(kwargs["strategy"])

    @property
    def minimum_sequence_length(self) -> int:
        temporal = import_symbol(self.temporal.class_path)
        return int(getattr(temporal, "minimum_sequence_length", 1))

    def build(self) -> CompositeValueModel:
        return CompositeValueModel(
            CompositeModules(
                _component(self.encoder),
                _component(self.temporal),
                _component(self.head),
                _component(self.strategy),
            )
        )
