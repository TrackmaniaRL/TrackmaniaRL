"""Exercise actor cancellation and process cleanup with Python subprocesses."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

from trackmaniarl.trackmania.native_headless import concurrent
from trackmaniarl.trackmania.native_headless._runtime import ownership
from trackmaniarl.trackmania.native_headless._runtime.supervisor import spawn_supervised
from trackmaniarl.trackmania.native_headless.concurrent.recovery import identity_gone
from trackmaniarl.trackmania.native_headless.config import (
    IMMEDIATE_PROTOCOL,
    IMMEDIATE_RESET_PROFILE,
    NativeRuntimeConfig,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux lifetime/IPC contract")


class _FakeEnvironment:
    def __init__(self, config: NativeRuntimeConfig, seed: int) -> None:
        self.config, self.seed = config, seed
        self._session: Any = None
        self.journal_path: Path | None = None
        self.count = 0
        self.closed = False

    def reset(self, *, seed: int | None = None, duration_limit: int | None = None) -> Any:
        if self._session is None:
            self.config.trace_dir.mkdir(parents=True)
            self.config.work_dir.mkdir(parents=True)
            self.private = Path(tempfile.mkdtemp(prefix="tmre-immediate-v7-"))
            self.stderr = (self.config.trace_dir / "dummy.stderr").open("xb")
            (self.config.trace_dir / "launch-v7.json").write_text(
                json.dumps(
                    {
                        "environment": {"TMRE_TREE_DIR": str(self.private)},
                    }
                )
            )
            process = spawn_supervised(
                [sys.executable, "-c", "import time; time.sleep(120)"],
                cwd=self.config.work_dir,
                env=dict(os.environ),
                stderr=self.stderr,
                evidence=self.config.trace_dir / "native-supervisor.json",
                timeout=5,
            )
            self._session = SimpleNamespace(proc=process, deadline=time.monotonic() + 30)
            self.journal_path = self.config.trace_dir / "raw.jsonl"
        if self.seed == 102:
            time.sleep(120)
        if self.seed == 104:
            os._exit(17)
        self.count = 0
        return {"position": 0}, {"seed": self.seed, "duration_limit": duration_limit}

    def step_native(self, action: int, *, native_iterations: int) -> dict[str, Any]:
        if self.seed == 107:
            time.sleep(120)
        self.count += 1
        result = {
            "observation": {"position": self.count},
            "action": action,
            "actualIterations": native_iterations,
            "terminated": False,
            "truncated": self.count >= 2,
        }
        assert self.journal_path is not None
        with self.journal_path.open("a") as stream:
            stream.write(json.dumps(result) + "\n")
        return result

    def session_reuse_status(self, **fields: Any) -> dict[str, Any]:
        return {"eligible": self.count >= 2, **fields, "used_bytes": self.count}

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self._session is None:
            return
        report = self._session.proc.stop(timeout=5)
        self._session.proc.close_control()
        self.stderr.close()
        (self.config.trace_dir / "close-v7.json").write_text(
            json.dumps(
                {
                    "failures": [],
                    "supervisor": report,
                    "retainedLocalDirectory": str(self.private),
                }
            )
        )


def _fake_environment(config: NativeRuntimeConfig, seed: int) -> _FakeEnvironment:
    lease = "env-" + uuid4().hex
    return _FakeEnvironment(
        replace(config, trace_dir=config.trace_dir / lease, work_dir=config.work_dir / lease), seed
    )


def _config(root: Path) -> NativeRuntimeConfig:
    return NativeRuntimeConfig(
        runtime_root=root / "runtime",
        trace_dir=root / "config-trace",
        work_dir=root / "runtime/build/server-probe/config-work",
        asset_manifest=root / "assets.json",
        protocol_profile=IMMEDIATE_PROTOCOL,
        reset_profile=IMMEDIATE_RESET_PROFILE,
        allow_native=True,
    )


def _pool(root: Path, count: int = 2, **fields: Any) -> concurrent.NativeActorPool:
    return concurrent.NativeActorPool(
        _config(root),
        actor_count=count,
        trace_root=root / "trace",
        work_root=root / "runtime/build/server-probe/pool",
        request_timeout_s=15,
        _environment_factory=_fake_environment,
        **fields,
    )


def _gone(row: dict[str, Any], timeout: float = 8) -> None:
    deadline = time.monotonic() + timeout
    while ownership.same_identity(row, ownership.process_identity(row["pid"])):
        assert time.monotonic() < deadline, row
        time.sleep(0.01)


def test_close_all_cancels_pending_step_with_zero_admission_and_scoped_cleanup(
    tmp_path: Path,
) -> None:
    pool = _pool(tmp_path, 1).open()
    pool.prepare_many({0: {"seed": 107}})
    pool.reset_many({0: {}})
    identity = pool.metadata()[0]["worker_identity"]
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        pool.begin_step_many({0: {"action": 1, "native_iterations": 5}})
        started = time.monotonic()
        with pytest.raises(concurrent.NativeActorPoolError, match="cancelled") as caught:
            pool.close_all()
        assert time.monotonic() - started < 13
        evidence = caught.value.evidence
        assert evidence["accepted_rows"] == 0
        assert evidence["acquired_unaccepted_results"] == {}
        assert evidence["cleanup"][0]["worker_reaped"]
        assert evidence["cleanup"][0]["owned_processes_gone"]
        assert unrelated.poll() is None
        assert not pool.in_flight
        _gone(identity)
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_timeout_or_worker_death_recovers_only_its_supervisor(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    for failure, seed in (("timeout", 102), ("worker_death", 104)):
        with subtests.test(failure=failure):
            root = tmp_path / failure
            root.mkdir()
            _check_supervisor_recovery(root, seed)


def _check_supervisor_recovery(tmp_path: Path, seed: int) -> None:
    pool = _pool(tmp_path, 1).open()
    pool.prepare_many({0: {"seed": seed}})
    pool.request_timeout_s = 0.6
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        started = time.monotonic()
        with pytest.raises(concurrent.NativeActorPoolError) as caught:
            pool.reset_many({0: {}})
        assert time.monotonic() - started < 13
        cleanup = caught.value.evidence["cleanup"][0]
        assert cleanup["owned_processes_gone"]
        assert cleanup["worker_reaped"]
        assert unrelated.poll() is None
        rows = cleanup["supervisor"]["capturedOwned"]
        assert unrelated.pid not in {row["pid"] for row in rows}
        assert all(identity_gone(row) for row in rows)
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)
