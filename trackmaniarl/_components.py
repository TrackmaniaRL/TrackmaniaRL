"""Resolve configured classes consistently for instantiation and fingerprinting."""

import importlib
from typing import Any


def import_symbol(path: str) -> Any:
    """Import ``package.module:Symbol`` with an actionable error."""

    module_name, separator, symbol_name = path.partition(":")
    if not separator:
        raise ValueError(f"Component path must be 'module:Symbol', got {path!r}")
    try:
        module = importlib.import_module(module_name)
        return getattr(module, symbol_name)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"Could not import component {path!r}: {exc}") from exc
