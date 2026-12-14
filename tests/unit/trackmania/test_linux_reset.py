"""No real keyboard input: X11 focus, session and key-release regression guards."""

from types import SimpleNamespace

import pytest

from trackmaniarl.trackmania.control import linux_reset


def _fake_x11(monkeypatch: pytest.MonkeyPatch) -> list:
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.delenv("SSH_TTY", raising=False)
    monkeypatch.setattr(linux_reset.shutil, "which", lambda _: "/usr/bin/xdotool")
    monkeypatch.setattr(linux_reset, "sleep", lambda _: None)
    calls = []
    monkeypatch.setattr(linux_reset.subprocess, "run", lambda args, **kw: calls.append(args))
    monkeypatch.setattr(
        linux_reset,
        "_command",
        lambda tool, *args: "Trackmania" if args[0] == "getwindowname" else "123",
    )
    return calls


def test_reset_never_starts_or_leaves_a_key_pressed_after_interruption(
    subtests: pytest.Subtests,
) -> None:
    with subtests.test(interruption="focus change"), pytest.MonkeyPatch.context() as monkeypatch:
        x11 = _fake_x11(monkeypatch)
        replies = iter(["123", "Trackmania", "456"])
        monkeypatch.setattr(linux_reset, "_command", lambda *args: next(replies))
        with pytest.raises(RuntimeError, match="changed"):
            linux_reset.tap_reset_key("Delete")
        assert not x11

    with subtests.test(interruption="cancelled wait"), pytest.MonkeyPatch.context() as patch:
        x11 = _fake_x11(patch)

        def cancel(_: float) -> None:
            raise RuntimeError("STOP")

        guard = SimpleNamespace(check=lambda: None, wait=cancel)
        with pytest.raises(RuntimeError, match="STOP"):
            linux_reset.tap_reset_key("Delete", guard=guard)
        assert x11 == [
            ["/usr/bin/xdotool", "keydown", "Delete"],
            ["/usr/bin/xdotool", "keyup", "Delete"],
        ]
