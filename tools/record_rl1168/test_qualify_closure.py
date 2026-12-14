"""A qualification cannot pass when cleanup or supervisor closure fails."""

import json
from types import SimpleNamespace

import pytest

from tools.record_rl1168.archive import archive_closed_trace
from tools.record_rl1168.qualify import close_qualification_episode


class StubEnvironment:
    def __init__(self, trace_dir, close_error=None):
        self.settings = SimpleNamespace(trace_dir=trace_dir)
        self.close_error = close_error

    def close(self):
        if self.close_error:
            raise self.close_error


def clean_closure():
    return {
        "returncode": 0,
        "remainingOwned": [],
        "cleanupErrors": [],
        "cleanupPidfdSignals": [],
        "supervisorError": None,
    }


def test_qualification_requires_explicitly_empty_cleanup_signals(tmp_path, subtests):
    missing = clean_closure()
    del missing["cleanupPidfdSignals"]
    forced = {**clean_closure(), "cleanupPidfdSignals": [{"pid": 123}]}
    for trial, closure in enumerate((missing, forced)):
        with subtests.test(signals=closure.get("cleanupPidfdSignals")):
            path = tmp_path / "native-supervisor.json"
            path.write_text(json.dumps(closure), encoding="utf-8")
            report, row = {"cleanupErrors": []}, {}
            with pytest.raises(RuntimeError, match="native closure failed"):
                close_qualification_episode(StubEnvironment(tmp_path), report, row, trial)
            assert row["closure"] == closure
            assert report["cleanupErrors"] == [
                {"trial": trial, "stage": "supervisor", "closure": closure}
            ]


def test_archive_rejects_forced_cleanup_without_touching_trace(tmp_path):
    private = tmp_path / "private"
    trace = private / "traces" / "one"
    trace.mkdir(parents=True)
    closure = {**clean_closure(), "cleanupPidfdSignals": [{"pid": 123}]}
    (trace / "native-supervisor.json").write_text(json.dumps(closure), encoding="utf-8")
    output = tmp_path / "archive.tar.gz"
    with pytest.raises(ValueError, match="clean closure"):
        archive_closed_trace(private, trace, output)
    assert trace.exists()
    assert not output.exists()
