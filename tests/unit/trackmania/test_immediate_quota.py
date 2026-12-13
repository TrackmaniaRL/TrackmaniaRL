"""Fresh quota scans preserve externally written and retained session evidence."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from trackmaniarl.trackmania.native_headless._runtime.capture import RxPersistenceError
from trackmaniarl.trackmania.native_headless._runtime.immediate import ImmediateSession

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="native no-follow filesystem I/O")


def session_tree(tmp_path: Path) -> ImmediateSession:
    session = ImmediateSession.__new__(ImmediateSession)
    session.out, session.work, session.tmp = (tmp_path / part for part in ("trace", "work", "tmp"))
    for directory in (session.out, session.work, session.tmp):
        directory.mkdir()
    session.local_posts = session.tmp / "posts"
    session.local_posts.mkdir()
    session.address = session.tmp / "control.sock"
    session.paths, session.captures = {}, []
    session.max_trace_bytes = 100
    return session


def test_symlink_swapped_for_classified_directory_never_traverses_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = session_tree(tmp_path)
    nested = session.out / "nested"
    nested.mkdir()
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "unowned.bin").write_bytes(b"not owned")
    original_open = os.open
    swapped = False

    def replace_before_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        nonlocal swapped
        if path == "nested" and kwargs.get("dir_fd") is not None:
            swapped = True
            nested.rmdir()
            nested.symlink_to(foreign, target_is_directory=True)
        return original_open(path, flags, *args, **kwargs)

    # Keep capability detection tied to the original supported function.
    monkeypatch.setattr(os, "supports_dir_fd", {*os.supports_dir_fd, replace_before_open})
    monkeypatch.setattr(os, "open", replace_before_open)
    with pytest.raises(RxPersistenceError, match="accounting failed"):
        session.check_budget()
    assert swapped
    assert (foreign / "unowned.bin").read_bytes() == b"not owned"


def test_refused_publication_leaves_no_quota_debt_or_new_file(tmp_path: Path) -> None:
    session = session_tree(tmp_path)
    retained = session.tmp / "retained.bin"
    retained.write_bytes(b"12345")
    session.max_trace_bytes = 7
    destination = session.out / "new.bin"
    with pytest.raises(RxPersistenceError, match="trace budget"):
        session._publish_bytes(destination, b"123")
    assert not destination.exists()
    assert session.quota_status()["used_bytes"] == 5
    session._publish_bytes(destination, b"12")
    assert session.quota_status()["used_bytes"] == 7
    assert retained.read_bytes() == b"12345"


def test_quota_blocked_trace_copy_cannot_suppress_zero_owned_cleanup_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = ImmediateSession.__new__(ImmediateSession)
    session.closed = False
    session.out, session.tmp = tmp_path / "trace", tmp_path / "retained-local"
    session.out.mkdir()
    session.tmp.mkdir()
    session.local_posts = session.tmp / "posts"
    session.local_posts.mkdir()
    original = session.local_posts / "post-123.bin"
    original.write_bytes(b"retained literal native evidence")
    cleanup = {"remainingOwned": [], "cleanupErrors": [], "returncode": -15}
    session.proc = SimpleNamespace(stop=lambda **_: cleanup, close_control=lambda: None)
    session.captures, session.commands, session.messages = [], [], []
    session.connection = session.listener = session.stderr = None

    def exhausted(additional: int = 0) -> None:
        raise RxPersistenceError("injected exhausted trace quota")

    monkeypatch.setattr(session, "check_budget", exhausted)
    session.close(error=True)
    report = json.loads((session.out / "close-v7.json").read_bytes())
    assert report["supervisor"]["remainingOwned"] == []
    assert report["supervisor"]["cleanupErrors"] == []
    assert report["traceAccounting"] is None
    assert any("exhausted trace quota" in failure for failure in report["failures"])
    assert original.read_bytes() == b"retained literal native evidence"
    assert not (session.out / "posts" / original.name).exists()
