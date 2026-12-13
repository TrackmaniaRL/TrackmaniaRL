"""Configuration and contract tests for the isolated runtime."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.integration.runtime.core_runtime_support import runtime_spec
from trackmaniarl.core.runtime import (
    _instantiate,
    _redact_config,
    resolve_run,
    validate_resolved_run,
)
from trackmaniarl.core.spec import ComponentSpec


def test_resolved_run_writes_manifest_and_smoke_checkpoint(tmp_path: Path) -> None:
    run = resolve_run(runtime_spec(tmp_path))
    try:
        metrics = validate_resolved_run(run)
    finally:
        run.logger.close()
    manifest = run.run_dir / "manifest.json"
    assert json.loads(manifest.read_text(encoding="utf-8"))["run_id"] == "smoke"
    assert metrics["train/updates"] == 1.0
    assert (run.run_dir / "checkpoints" / "validation.json").is_file()


def test_remote_tracker_config_redacts_nested_secrets() -> None:
    config = {
        "token": "private",
        "metadata": {"api_key": "private", "label": "safe"},
        "items": [{"password": "private"}],
    }
    assert _redact_config(config) == {
        "token": "<redacted>",
        "metadata": {"api_key": "<redacted>", "label": "safe"},
        "items": [{"password": "<redacted>"}],
    }
    component = ComponentSpec(
        class_path="trackmaniarl.core.builtins:IdentityFeaturePipeline",
        kwargs={"api_token": "private"},
    )
    with pytest.raises(TypeError) as error:
        _instantiate(component)
    assert "private" not in str(error.value)
    assert "<redacted>" in str(error.value)
