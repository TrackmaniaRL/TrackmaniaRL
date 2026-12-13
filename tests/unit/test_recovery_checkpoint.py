from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from trackmaniarl.commands import recovery_finetune as command


def test_recovery_only_imports_matching_current_and_legacy_architectures(tmp_path: Path) -> None:
    state: dict[str, Any] = {
        "schema_version": "2.0",
        "learner": {"architecture_fingerprint": "source"},
    }
    run = SimpleNamespace(checkpoint_codec=SimpleNamespace(load=lambda _path: state))
    loaded: list[object] = []
    model = SimpleNamespace(
        architecture_fingerprint=lambda: "configured",
        legacy_architecture_fingerprint=lambda: "legacy",
    )
    learner = SimpleNamespace(model=model, load_policy_state_dict=loaded.append)
    checkpoint = tmp_path / "source.pt"
    with pytest.raises(ValueError, match="architecture does not match"):
        command._require_source_architecture(run, cast(Any, learner), checkpoint)
    assert loaded == []

    for fingerprint in ("configured", "legacy"):
        state["learner"] = {"architecture_fingerprint": fingerprint}
        command._require_source_architecture(run, cast(Any, learner), checkpoint)
    assert loaded == [
        {"architecture_fingerprint": "configured"},
        {"architecture_fingerprint": "legacy"},
    ]


def test_recovery_output_never_overwrites_source_or_existing_file(tmp_path: Path) -> None:
    source = tmp_path / "source.pt"
    existing = tmp_path / "existing.pt"
    source.touch()
    existing.touch()

    with pytest.raises(ValueError, match="differ from the source"):
        command._validated_output(source, source)
    with pytest.raises(FileExistsError, match="already exists"):
        command._validated_output(existing, source)
