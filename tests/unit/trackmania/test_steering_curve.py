from __future__ import annotations

import numpy as np
import pytest

from trackmaniarl.trackmania.actions import BRAKE_TAP_TABLE_N_STEER
from trackmaniarl.trackmania.control.steering import (
    INPUT_STEER_INDEX,
    SteeringMeasurement,
    measure_steering_curve,
)
from trackmaniarl.trackmania.openplanet_client.telemetry import (
    DEFAULT_TELEMETRY_FIELD_COUNT,
    TelemetryFrame,
)

DEFAULT_LEVELS = np.linspace(-1.0, 1.0, BRAKE_TAP_TABLE_N_STEER)


def _steep_game_steer(stick: float) -> float:
    """A low-sensitivity pad: dead below 60% stick, then a steep power curve."""

    magnitude = max(0.0, (abs(stick) - 0.6) / 0.4) ** 3
    return float(np.copysign(magnitude, stick))


class _SimulatedPad:
    """Game stand-in: telemetry reports the steer the analog curve made of the stick."""

    def __init__(self, response: float = 1.0) -> None:
        self.stick = 0.0
        self.response = response

    def apply(self, action: np.ndarray) -> None:
        self.stick = float(action[2])

    def read(self) -> TelemetryFrame:
        values = np.zeros(DEFAULT_TELEMETRY_FIELD_COUNT, dtype=np.float32)
        values[INPUT_STEER_INDEX] = self.response * _steep_game_steer(self.stick)
        return TelemetryFrame(values)


def test_measurement_recovers_the_game_curve_and_releases_the_stick() -> None:
    pad = _SimulatedPad()

    curve = measure_steering_curve(SteeringMeasurement(pad, pad, points=81))

    for level in DEFAULT_LEVELS:
        assert curve.steer_at(float(level)) == pytest.approx(
            _steep_game_steer(float(level)), abs=0.02
        )
    assert pad.stick == 0.0
