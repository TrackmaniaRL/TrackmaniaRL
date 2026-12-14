from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest

from trackmaniarl.trackmania import keyboard_control as keyboard


class _WinFunction:
    def __init__(self, callback: Callable[..., object]) -> None:
        self.callback = callback
        self.argtypes: list[object] | None = None
        self.restype: object = None

    def __call__(self, *args: object) -> object:
        return self.callback(*args)


class _User32:
    def __init__(self, window: int | None, foreground: Iterator[int | None], result: int) -> None:
        last: list[int | None] = [None]

        def read_foreground() -> int | None:
            last[0] = next(foreground, last[0])
            return last[0]

        self.FindWindowW = _WinFunction(lambda *_: window)
        self.GetForegroundWindow = _WinFunction(read_foreground)
        self.SetForegroundWindow = _WinFunction(lambda *_: result)


def _fake_windows(monkeypatch: pytest.MonkeyPatch) -> list[keyboard.KeyboardKeyEvent]:
    events: list[keyboard.KeyboardKeyEvent] = []
    elapsed = [0.0]

    def pause(seconds: float) -> None:
        elapsed[0] += seconds

    monkeypatch.setattr(keyboard.sys, "platform", "win32")
    monkeypatch.setattr(keyboard, "monotonic", lambda: elapsed[0])
    monkeypatch.setattr(keyboard, "sleep", pause)
    monkeypatch.setattr(keyboard.KeyboardController, "_windows_key_event", events.append)
    return events


def test_reset_sends_keys_only_while_focused_and_releases_interrupted_holds(
    subtests: pytest.Subtests,
) -> None:
    with subtests.test(focus="lost before reset"), pytest.MonkeyPatch.context() as monkeypatch:
        events = _fake_windows(monkeypatch)
        user32 = _User32(42, iter([7, 42, 7]), 1)
        monkeypatch.setattr(keyboard, "_windows_dll", lambda _: user32)

        with pytest.raises(RuntimeError, match="foreground changed before reset key"):
            keyboard.restart_trackmania_race()

        assert not events

    with (
        subtests.test(focus="lost before confirmation"),
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        events = _fake_windows(monkeypatch)
        user32 = _User32(42, iter([42, 42, 7, None]), 0)
        monkeypatch.setattr(keyboard, "_windows_dll", lambda _: user32)

        with pytest.raises(RuntimeError, match="foreground=None"):
            keyboard.restart_trackmania_editor_validation()

        assert events == [
            keyboard.KeyboardKeyEvent(0x2E, True),
            keyboard.KeyboardKeyEvent(0x2E, False),
        ]

    with subtests.test(hold="interrupted"), pytest.MonkeyPatch.context() as monkeypatch:
        events = _fake_windows(monkeypatch)
        user32 = _User32(42, iter([42]), 0)
        monkeypatch.setattr(keyboard, "_windows_dll", lambda _: user32)
        controller = keyboard.KeyboardController()

        def interrupted_wait(_: float) -> None:
            raise TimeoutError("interrupted key hold")

        monkeypatch.setattr(keyboard, "sleep", interrupted_wait)
        with pytest.raises(TimeoutError, match="interrupted key hold"):
            controller.reset()

        assert events == [
            keyboard.KeyboardKeyEvent(0x2E, True),
            keyboard.KeyboardKeyEvent(0x2E, False),
        ]
