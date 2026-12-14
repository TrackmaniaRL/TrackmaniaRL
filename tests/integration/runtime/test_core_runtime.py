"""Configuration and contract tests for the isolated runtime."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.integration.runtime.core_runtime_support import runtime_spec
from trackmaniarl.core.config.spec import ComponentSpec
from trackmaniarl.core.runtime.resolution import (
    _instantiate,
    _redact_config,
    resolve_run,
    validate_resolved_run,
)


def test_validation_leaves_training_state_and_random_streams_untouched(tmp_path: Path) -> None:
    run = resolve_run(runtime_spec(tmp_path))
    try:
        python_rng, numpy_rng, torch_rng = (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
        )
        sampler_state = run.sampler.state_dict()
        metrics = validate_resolved_run(run)
        assert len(run.replay_store) == 0
        assert run.sampler.state_dict() == sampler_state
        assert random.getstate() == python_rng
        np.testing.assert_equal(np.random.get_state(), numpy_rng)
        assert torch.equal(torch.get_rng_state(), torch_rng)
    finally:
        run.logger.close()
    assert not (run.run_dir / "manifest.json").exists()
    assert metrics["train/updates"] == 1.0
    assert not (run.run_dir / "checkpoints" / "validation.json").exists()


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
        class_path="trackmaniarl.core.runtime.components:IdentityFeaturePipeline",
        kwargs={"api_token": "private"},
    )
    with pytest.raises(TypeError) as error:
        _instantiate(component)
    assert "private" not in str(error.value)
    assert "<redacted>" in str(error.value)
