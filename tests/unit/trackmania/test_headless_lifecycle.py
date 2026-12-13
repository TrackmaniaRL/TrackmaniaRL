from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from trackmaniarl.trackmania.native_headless._runtime import ownership

LINUX = pytest.mark.skipif(sys.platform != "linux", reason="Linux pidfd/subreaper integration")


def wait_json(path: Path) -> dict[str, Any]:
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        try:
            value = json.loads(path.read_text())
            assert isinstance(value, dict)
            return value
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(0.02)
    raise AssertionError(f"missing completed process evidence: {path}")


def assert_gone(owned: dict[str, Any]) -> None:
    current = ownership.process_identity(owned["pid"])
    assert not ownership.same_identity(owned, current) or current["state"] in ("Z", "X")


def driver_script(tmp_path: Path) -> Path:
    script = tmp_path / "driver.py"
    script.write_text(
        "import json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "start_new_session=True)\n"
        "Path(sys.argv[1]).write_text(json.dumps({'driver': os.getpid(), 'child': child.pid}))\n"
        "print('native-byte-protocol', flush=True)\n"
        "time.sleep(60)\n"
    )
    return script


@LINUX
def test_actor_sigkill_cleans_tree_without_signalling_unrelated_process(tmp_path: Path) -> None:
    script = driver_script(tmp_path)
    actor_script = tmp_path / "actor.py"
    actor_script.write_text(
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "from trackmaniarl.trackmania.native_headless._runtime.supervisor import spawn_supervised\n"
        "root = Path(sys.argv[1])\n"
        "with (root / 'stderr.bin').open('wb') as stream:\n"
        "    proc = spawn_supervised([sys.executable, sys.argv[2], str(root / 'tree.json')], "
        "cwd=root, env=dict(os.environ), stderr=stream, "
        "evidence=root / 'supervisor.json', timeout=5)\n"
        "    assert proc.stdout.readline() == b'native-byte-protocol\\n'\n"
        "    (root / 'actor-ready.json').write_text(json.dumps(proc.driver_identity))\n"
        "    time.sleep(60)\n"
    )
    env = dict(os.environ)
    source_root = str(Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [source_root, env.get("PYTHONPATH")]))
    with (tmp_path / "actor.stderr").open("wb") as stream:
        actor = subprocess.Popen(
            [sys.executable, str(actor_script), str(tmp_path), str(script)],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=stream,
        )
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        driver = wait_json(tmp_path / "actor-ready.json")
        tree = wait_json(tmp_path / "tree.json")
        child = ownership.process_identity(tree["child"])
        actor.kill()
        actor.wait(timeout=5)
        report = wait_json(tmp_path / "supervisor.json")
        assert report["reason"] == "actor-lease-eof"
        assert report["remainingOwned"] == []
        assert_gone(driver)
        assert_gone(child)
        assert unrelated.poll() is None
        assert unrelated.pid not in {row["pid"] for row in report["cleanupPidfdSignals"]}
    finally:
        if actor.poll() is None:
            actor.kill()
            actor.wait(timeout=5)
        unrelated.terminate()
        unrelated.wait(timeout=5)
