from __future__ import annotations

import errno
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from tests.unit.trackmania._immediate_wire_fixtures import capture
from trackmaniarl.trackmania.native_headless._runtime import immediate as immediate_runtime
from trackmaniarl.trackmania.native_headless._runtime import immediate_evidence, ownership
from trackmaniarl.trackmania.native_headless._runtime.immediate_evidence import (
    physical_state,
    qualify_immediate,
)
from trackmaniarl.trackmania.native_headless.concurrent import pool as actor_pool
from trackmaniarl.trackmania.native_headless.config import (
    NativeRuntimeConfig,
)
from trackmaniarl.trackmania.native_headless.environments import immediate as immediate_module
from trackmaniarl.trackmania.native_headless.environments import recorded as raw_module
from trackmaniarl.trackmania.native_headless.environments.immediate import (
    NativeImmediateEnvironment,
)
from trackmaniarl.trackmania.native_headless.training.storage import TrainingStorageError


def test_synthetic_n5_tap_has_exactly_one_applied_brake_interval() -> None:
    before, _, packet = capture(1)
    posts = qualify_immediate(packet, before, 2, 5)
    assert [
        physical_state({**packet, "boundaryHex": raw.hex()}, terminal=True)["appliedSGB"][2]
        for raw in posts
    ] == [1, 0, 0, 0, 0]


def test_partial_eof_is_never_promoted_to_terminal() -> None:
    before, _, packet = capture()
    packet.update(
        eof=True,
        eofStage="boundary",
        receiveError={
            "reason": "EOFError: partial",
            "currentResponseBytes": 1,
            "currentResponseHex": "01",
        },
    )
    with pytest.raises(ValueError, match="zero-tail"):
        qualify_immediate(packet, before, 39, 1)


def test_repeated_reset_reuses_session_with_separate_duration_and_unique_journals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before, _, packet = capture()
    original_physical_state = immediate_evidence.physical_state
    instances: list[Any] = []

    class Session:
        closed = False
        episode: int | None = None

        def __init__(self, settings: NativeRuntimeConfig, verified: Any) -> None:
            del verified
            settings.trace_dir.mkdir()
            instances.append(self)

        def reset(self) -> dict[str, Any]:
            self.episode = len(instances)
            return {"synthetic_reset": True, "pid": packet["pid"], "runtimeProvenance": {}}

        def advance(self, action: int, n: int) -> dict[str, Any]:
            assert (action, n) == (39, 1)
            return packet

        def end(self, *, truncated: bool) -> None:
            assert truncated
            self.episode = None

        def check_budget(self, additional: int = 0) -> None:
            assert additional > 0

        def close(self, *, error: bool) -> None:
            assert not error
            self.closed = True

    monkeypatch.setattr(immediate_module, "verify_assets", lambda _: object())
    monkeypatch.setattr(immediate_runtime, "ImmediateSession", Session)
    monkeypatch.setattr(
        immediate_evidence,
        "physical_state",
        lambda value, **kwargs: (
            deepcopy(before)
            if value.get("synthetic_reset")
            else original_physical_state(value, **kwargs)
        ),
    )
    settings = NativeRuntimeConfig(
        runtime_root=tmp_path / "runtime",
        trace_dir=tmp_path / "trace",
        work_dir=tmp_path / "work",
        asset_manifest=tmp_path / "assets.json",
        protocol_profile="immediate-current/v7",
        reset_profile="neutral-race-start/v7",
        duration_limit=50,
        allow_native=True,
    )
    with monkeypatch.context() as patch:
        _check_unsupported_storage(settings, patch)
    assert not instances
    publish = Mock(wraps=os.link)
    monkeypatch.setattr(os, "link", publish)
    immediate = NativeImmediateEnvironment(settings)
    try:
        _, first_info = immediate.reset(seed=11, duration_limit=10)
        first_path = immediate.journal_path
        result = immediate.step_native(39, native_iterations=5)
        assert result["actualIterations"] == 1
        assert result["truncated"]
        _, second_info = immediate.reset(seed=np.int64(12), duration_limit=20)
        assert len(instances) == 1
        publish.assert_called_once()
        assert immediate.config is settings
        assert settings.duration_limit == 50
        assert first_info["episodeDurationLimit"] == 10
        assert second_info["episodeDurationLimit"] == immediate._duration_limit == 20
        assert second_info["requestedSeed"] == 12
        assert type(second_info["requestedSeed"]) is int
        assert second_info["seedChangesEngineReset"] is False
        assert immediate.journal_path != first_path
        assert first_path is not None
        assert len(first_path.read_bytes().splitlines()) == 2
        assert immediate._elapsed == 0
        assert not immediate._ended
    finally:
        immediate.close()
    assert instances[0].closed


def _check_unsupported_storage(settings: NativeRuntimeConfig, patch: pytest.MonkeyPatch) -> None:
    patch.setattr(os, "link", Mock(side_effect=OSError(errno.EOPNOTSUPP, "unsupported")))
    patch.setattr(raw_module, "verify_assets", lambda _: object())
    create_backend = Mock(side_effect=AssertionError("unexpected backend creation"))
    patch.setattr(raw_module, "_create_backend", create_backend)
    v6 = replace(settings, protocol_profile="pending-future/v6", reset_profile="neutral-prelude/v1")
    for environment in (
        raw_module.NativeHeadlessEnvironment(v6),
        NativeImmediateEnvironment(settings),
    ):
        with pytest.raises(TrainingStorageError, match=r"trace_dir.*hard links"):
            environment.reset()
        assert not settings.trace_dir.exists()
    create_backend.assert_not_called()

    pool = actor_pool.NativeActorPool(
        settings,
        actor_count=1,
        trace_root=settings.trace_dir,
        work_root=settings.runtime_root / "build/server-probe/work",
    )
    patch.setattr(actor_pool, "sys", SimpleNamespace(platform="linux"))
    patch.setattr(ownership, "process_identity", Mock(side_effect=AssertionError))
    with pytest.raises(TrainingStorageError, match=r"trace_root.*hard links"):
        pool.open()
    assert not pool.trace_root.exists()
    assert not pool.work_root.exists()
