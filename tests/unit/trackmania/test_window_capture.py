"""Window capture must preserve client geometry and reject unusable observations."""

# ruff: noqa: N802 -- fake functions deliberately mirror the native Windows API

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from trackmaniarl.trackmania.vision import capture as window_capture
from trackmaniarl.trackmania.vision.capture import (
    CaptureWindowError,
    WindowCaptureConfig,
    WindowsClientCapture,
)
from trackmaniarl.trackmania.vision.environment import (
    VisionEnvironment,
    WindowFrameSource,
)


class _Desktop:
    def __init__(self) -> None:
        self.left, self.top = 200, 100
        self.width, self.height = 1600, 900
        self.minimized = False
        self.foreground = 1
        self.dpi_context: Any = -2

    def SetThreadDpiAwarenessContext(self, context: Any) -> Any:
        previous = self.dpi_context
        self.dpi_context = getattr(context, "value", context)
        return previous

    def IsWindow(self, handle: Any) -> bool:
        return bool(handle)

    def IsWindowVisible(self, handle: Any) -> bool:
        return bool(handle)

    def IsIconic(self, handle: Any) -> bool:
        return self.minimized

    def GetForegroundWindow(self) -> int:
        return self.foreground

    def GetClientRect(self, handle: Any, output: Any) -> bool:
        output._obj.right, output._obj.bottom = self.width, self.height
        return True

    def ClientToScreen(self, handle: Any, output: Any) -> bool:
        output._obj.x, output._obj.y = self.left, self.top
        return True

    def GetWindowRect(self, handle: Any, output: Any) -> bool:
        output._obj.left, output._obj.top = self.left - 8, self.top - 32
        output._obj.right, output._obj.bottom = (
            self.left + self.width + 8,
            self.top + self.height + 8,
        )
        return True

    def SetWindowPos(self, *args: Any) -> bool:
        self.left, self.top = args[2] + 8, args[3] + 32
        self.width, self.height = args[4] - 16, args[5] - 40
        return True

    def MonitorFromWindow(self, handle: Any, flags: Any) -> int:
        return 2

    def GetMonitorInfoW(self, handle: Any, output: Any) -> bool:
        output._obj.monitor.left = -1920
        output._obj.monitor.right = 3840
        output._obj.monitor.bottom = 2160
        output._obj.work.left = -1920
        output._obj.work.right = 3840
        output._obj.work.bottom = 2120
        return True


@pytest.fixture
def desktop(monkeypatch: pytest.MonkeyPatch) -> _Desktop:
    desktop = _Desktop()
    monkeypatch.setattr(window_capture, "_user32", lambda: desktop)
    monkeypatch.setattr(WindowsClientCapture, "_find", lambda self: 1)
    monkeypatch.setattr(window_capture, "sleep", lambda duration: None)
    return desktop


def test_frame_source_follows_window_and_discards_a_racing_move(
    desktop: _Desktop,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    regions = []
    move_during_capture = False

    def grab(region: dict[str, int]) -> np.ndarray[Any, Any]:
        regions.append(dict(region))
        if move_during_capture:
            desktop.left += 5
        result = np.zeros((region["height"], region["width"], 4), dtype=np.uint8)
        result[:, :, 2] = 255
        return result

    import sys

    monkeypatch.setitem(
        sys.modules,
        "mss",
        SimpleNamespace(mss=lambda: SimpleNamespace(grab=grab, close=lambda: None)),
    )
    source = WindowFrameSource(WindowCaptureConfig())
    source.prepare_episode()
    desktop.left = 400
    frame = source.capture()
    assert regions[-1]["left"] == 400
    assert frame.shape == (720, 1280, 3)
    assert frame[0, 0].tolist() == [255, 0, 0]
    move_during_capture = True
    with pytest.raises(CaptureWindowError, match="moved during"):
        source.capture()
    source.close()


def test_focus_loss_releases_controls_without_returning_a_transition(
    subtests: pytest.Subtests,
) -> None:
    from trackmaniarl.trackmania.vision.capture import CaptureWindowUnavailableError

    def unavailable() -> None:
        raise CaptureWindowUnavailableError("background")

    for phase in ("validate", "capture"):
        with subtests.test(phase=phase):
            frames = SimpleNamespace(validate=lambda: None, capture=unavailable)
            setattr(frames, phase, unavailable)
            commands: list[np.ndarray] = []
            actions: list[int] = []
            environment = SimpleNamespace(
                controller=SimpleNamespace(apply=commands.append),
                step=lambda action, log=actions: (log.append(action), 0.0, False, False, {}),
            )
            wrapped = VisionEnvironment(environment, frames)
            with pytest.raises(CaptureWindowUnavailableError):
                wrapped.step(1)
            assert actions == ([1] if phase == "capture" else [])
            assert len(commands) == 1
            np.testing.assert_array_equal(commands[0], np.zeros(3))
