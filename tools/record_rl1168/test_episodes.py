import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from tools.record_rl1168.archive import archive_closed_trace
from tools.record_rl1168.episodes import episode
from tools.record_rl1168.train import (
    commit_complete_episode,
    evaluation_complete,
)


class Environment:
    def __init__(self, config, folder):
        self.settings = SimpleNamespace(trace_dir=Path(folder) / "trace")
        self.tick = 0

    def reset(self):
        return self.state()

    def state(self):
        result = np.zeros(22, dtype=np.float32)
        result[1:10] = np.eye(3).reshape(-1)
        result[0] = self.tick * 10 / 30000
        result[10] = self.tick * 0.1 / 1000
        return result

    def step(self, command):
        self.tick += 1
        goal = self.tick == 3
        return (
            self.state(),
            0,
            goal,
            False,
            {"actual_goal_ms": 21 if goal else None, "race_ms": self.tick * 10},
        )

    def close(self):
        self.settings.trace_dir.mkdir(parents=True)
        (self.settings.trace_dir / "native-supervisor.json").write_text(
            json.dumps(
                {
                    "returncode": 0,
                    "remainingOwned": [],
                    "cleanupErrors": [],
                    "cleanupPidfdSignals": [],
                    "supervisorError": None,
                }
            )
        )


class EpisodeTests(unittest.TestCase):
    def test_forced_native_cleanup_rejects_and_records_episode(self):
        class ForcedCleanup(Environment):
            def close(self):
                super().close()
                path = self.settings.trace_dir / "native-supervisor.json"
                receipt = json.loads(path.read_text())
                receipt["cleanupPidfdSignals"] = [{"pid": 123}]
                path.write_text(json.dumps(receipt))

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(sys.modules, environment=SimpleNamespace(FallEnvironment=ForcedCleanup)),
        ):
            with pytest.raises(RuntimeError, match="closure failed"):
                episode(
                    {},
                    directory,
                    np.array([[x, 0, 0] for x in range(150)]),
                    lambda state: 0,
                    deadline=time.monotonic() + 5,
                )
            result = json.loads((Path(directory) / "result.json").read_text())
            assert not result["clean_closure"]
            assert result["closure"]["cleanupPidfdSignals"] == [{"pid": 123}]

    def test_incomplete_final_evaluation_is_not_completed(self):
        completed = [{"status": "DRIVING_FAILURE"} for _ in range(100)]
        assert not evaluation_complete([], 100)
        assert not evaluation_complete(completed[:99], 100)
        assert evaluation_complete(completed, 100)
        completed[-1] = {"status": "STOPPED_BUDGET_OR_OPERATOR"}
        assert not evaluation_complete(completed, 100)
        completed[-1] = {"status": "INVALID_PROGRESS"}
        assert evaluation_complete(completed, 100)

    def test_only_complete_terminal_episodes_reach_replay(self):
        class Learner:
            def __init__(self):
                self.rows = []

            def add(self, *row):
                self.rows.append(row)

        learner = Learner()
        incomplete = [("state", 0, 0.0, "following", False)]
        for status in (
            "STOPPED_BUDGET_OR_OPERATOR",
            "STEP_LIMIT_INCOMPLETE",
            "FAILED",
            "INVALID_PROGRESS",
        ):
            assert not commit_complete_episode({"status": status}, incomplete, learner)
        assert learner.rows == []
        with pytest.raises(ValueError, match="terminal transition"):
            commit_complete_episode({"status": "DRIVING_FAILURE"}, incomplete, learner)
        complete = [("state", 0, 0.0, "following", True)]
        assert commit_complete_episode({"status": "NATIVE_GOAL"}, complete, learner)
        assert learner.rows == complete

    def test_invalid_progress_counts_as_failed_trial_and_next_trial_runs(self):
        geometry = np.array([[x, 0, 0] for x in range(150)])
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(sys.modules, environment=SimpleNamespace(FallEnvironment=Environment)),
        ):
            first = Path(directory) / "first"
            second = Path(directory) / "second"
            with patch(
                "tools.record_rl1168.episodes.shaped_reward",
                side_effect=ValueError("unphysical progress jump; discard transition"),
            ):
                failed = episode(
                    {}, first, geometry, lambda state: 0, deadline=time.monotonic() + 5
                )
            success = episode({}, second, geometry, lambda state: 0, deadline=time.monotonic() + 5)
            rows = [failed, success]
            assert len(rows) == 2
            assert sum(r["status"] == "NATIVE_GOAL" for r in rows) == 1
            assert failed["status"] == "INVALID_PROGRESS"
            assert failed["actual_goal_ms"] is None
            assert failed["clean_closure"]
            assert json.loads((first / "result.json").read_text())["status"] == "INVALID_PROGRESS"

    def test_archive_roundtrip_and_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "traces" / "owned"
            trace.mkdir(parents=True)
            (trace / "native-supervisor.json").write_text(
                json.dumps(
                    {
                        "returncode": 0,
                        "remainingOwned": [],
                        "cleanupErrors": [],
                        "cleanupPidfdSignals": [],
                        "supervisorError": None,
                    }
                )
            )
            (trace / "actual.bin").write_bytes(bytes(range(256)) * 100)
            receipt = archive_closed_trace(root, trace, root / "archive.tar.gz")
            assert receipt["roundtrip_verified"]
            assert not trace.exists()
            with pytest.raises(ValueError):
                archive_closed_trace(root, root / "other", root / "wrong.tar.gz")


if __name__ == "__main__":
    unittest.main()
