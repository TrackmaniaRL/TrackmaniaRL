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


@pytest.fixture
def fake_windows(monkeypatch: pytest.MonkeyPatch) -> list[keyboard.KeyboardKeyEvent]:
    events: list[keyboard.KeyboardKeyEvent] = []
    elapsed = [0.0]

    def pause(seconds: float) -> None:
        elapsed[0] += seconds

    monkeypatch.setattr(keyboard.sys, "platform", "win32")
    monkeypatch.setattr(keyboard, "monotonic", lambda: elapsed[0])
    monkeypatch.setattr(keyboard, "sleep", pause)
    monkeypatch.setattr(keyboard.KeyboardController, "_windows_key_event", events.append)
    return events


def test_focus_lost_after_activation_never_sends_key_down_or_key_up(
    monkeypatch: pytest.MonkeyPatch, fake_windows: list[keyboard.KeyboardKeyEvent]
) -> None:
    user32 = _User32(42, iter([7, 42, 7]), 1)
    monkeypatch.setattr(keyboard, "_windows_dll", lambda _: user32)

    with pytest.raises(RuntimeError, match="foreground changed before reset key"):
        keyboard.restart_trackmania_race()

    assert not fake_windows


def test_keyboard_controller_releases_delete_if_hold_is_interrupted(
    monkeypatch: pytest.MonkeyPatch, fake_windows: list[keyboard.KeyboardKeyEvent]
) -> None:
    user32 = _User32(42, iter([42]), 0)
    monkeypatch.setattr(keyboard, "_windows_dll", lambda _: user32)
    controller = keyboard.KeyboardController()

    def interrupted_wait(_: float) -> None:
        raise TimeoutError("interrupted key hold")

    monkeypatch.setattr(keyboard, "sleep", interrupted_wait)
    with pytest.raises(TimeoutError, match="interrupted key hold"):
        controller.reset()

    assert fake_windows == [
        keyboard.KeyboardKeyEvent(0x2E, True),
        keyboard.KeyboardKeyEvent(0x2E, False),
    ]


def test_focus_loss_between_editor_restart_and_confirmation_stops_enter(
    monkeypatch: pytest.MonkeyPatch, fake_windows: list[keyboard.KeyboardKeyEvent]
) -> None:
    user32 = _User32(42, iter([42, 42, 7, None]), 0)
    monkeypatch.setattr(keyboard, "_windows_dll", lambda _: user32)

    with pytest.raises(RuntimeError, match="foreground=None"):
        keyboard.restart_trackmania_editor_validation()

    assert fake_windows == [
        keyboard.KeyboardKeyEvent(0x2E, True),
        keyboard.KeyboardKeyEvent(0x2E, False),
    ]
