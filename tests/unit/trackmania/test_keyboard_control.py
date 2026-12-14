from __future__ import annotations

from threading import RLock

import numpy as np
import pytest

from trackmaniarl.trackmania.actions import BRAKE_TAP_DURATION_S, BRAKE_TAP_SENTINEL
from trackmaniarl.trackmania.control import GamepadController, KeyboardController


def _bare_gamepad_controller() -> GamepadController:
    controller = object.__new__(GamepadController)
    controller._tap_lock = RLock()
    return controller


def test_keyboard_controller_maps_recorded_steering_sign_to_keys() -> None:
    events: list[tuple[int, bool]] = []
    controller = KeyboardController(lambda event: events.append((event.key, event.pressed)))

    for value, expected in ((0.499, 0), (0.5, 0), (0.501, 1)):
        request = np.array([value, value, 0.0])
        assert controller.issued_control(request, discrete=False).tolist() == [
            expected,
            expected,
            0,
        ]
    tap = np.array([0.5, BRAKE_TAP_SENTINEL, 0.0])
    assert controller.issued_control(tap, discrete=True).tolist() == [0, BRAKE_TAP_SENTINEL, 0]
    assert controller.issued_control(tap, discrete=False).tolist() == [0, 0, 0]

    controller.apply(np.asarray([1.0, 0.0, -1.0], dtype=np.float32))
    controller.apply(np.asarray([1.0, 0.0, 1.0], dtype=np.float32))
    controller.close()

    assert events == [
        (0x41, True),
        (0x57, True),
        (0x41, False),
        (0x44, True),
        (0x44, False),
        (0x57, False),
    ]


def test_gamepad_brake_tap_releases_synchronously(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _bare_gamepad_controller()
    applied: list[np.ndarray] = []
    delays: list[float] = []
    monkeypatch.setattr(controller, "_apply", lambda action: applied.append(action.copy()))
    monkeypatch.setattr("trackmaniarl.trackmania.control.controllers.sleep", delays.append)

    controller.apply_discrete(np.asarray([1.0, BRAKE_TAP_SENTINEL, 0.5], dtype=np.float32))

    assert delays == [BRAKE_TAP_DURATION_S]
    assert len(applied) == 2
    assert applied[0] == pytest.approx([1.0, 1.0, 0.5])
    assert applied[1] == pytest.approx([1.0, 0.0, 0.5])
