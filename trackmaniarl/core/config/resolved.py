"""Read-only containers for the validated, JSON-compatible run configuration."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Never

from pydantic import BaseModel

from trackmaniarl.core.config.spec import RunSpec


def _readonly(*args: object, **kwargs: object) -> Never:
    raise TypeError("Resolved configuration is read-only. Edit a copy and resolve a new run.")


class _FrozenDict(dict[str, Any]):
    __setitem__ = __delitem__ = __ior__ = _readonly
    clear = pop = popitem = setdefault = update = _readonly

    def __reduce__(self) -> tuple[Any, ...]:
        return _FrozenDict, (dict(self),)

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        return deepcopy(dict(self), memo)


class _FrozenList(list[Any]):
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _readonly
    append = clear = extend = insert = pop = remove = reverse = sort = _readonly

    def __reduce__(self) -> tuple[Any, ...]:
        return _FrozenList, (list(self),)

    def __deepcopy__(self, memo: dict[int, Any]) -> list[Any]:
        return deepcopy(list(self), memo)


def _freeze(value: Any) -> Any:
    if isinstance(value, BaseModel):
        updates = {k: _freeze(getattr(value, k)) for k in type(value).model_fields}
        return value.model_copy(update=updates)
    if isinstance(value, dict):
        return _FrozenDict({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return _FrozenList(_freeze(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    return value


def revalidate_spec(spec: RunSpec) -> RunSpec:
    """Recheck nested mutations and unvalidated model_copy updates before side effects."""
    return RunSpec.model_validate(spec.model_dump())


def resolved_config(spec: RunSpec) -> RunSpec:
    """Recheck mutable input and retain its exact nested values for manifests."""
    validated = revalidate_spec(spec)
    snapshot: RunSpec = _freeze(validated)
    return snapshot
