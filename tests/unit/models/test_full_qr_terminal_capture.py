"""A partial finish sample must respect the 50 ms observation interval."""

import pytest

from tests.unit.models._synthetic_terminal_fixtures import (
    META,
    PID,
    goal_facts,
    goal_receipt,
    vehicle,
)
from trackmaniarl.trackmania.native_headless.full_qr.goal_delivery import NativeGoalContext
from trackmaniarl.trackmania.native_headless.full_qr.native_features import NativeGraphFrame
from trackmaniarl.trackmania.native_headless.full_qr.terminal_capture import (
    decode_partial_goal_capture,
)


def test_final_40ms_capture_does_not_manufacture_next_boundary() -> None:
    result = decode_partial_goal_capture(
        vehicle_raw=vehicle(71990),
        goal_facts_raw=goal_facts(71950, 71951, 71950),
        goal_receipt_raw=goal_receipt(71990, 71951),
        context=NativeGoalContext(PID, META.copy()),
        previous_native_t=71950,
        held_native_t=71990,
    )
    assert result.observed_interval_ms == 40
    assert result.vehicle.native_t == 71990
    assert result.goal.last_goal_native_t == 71951
    assert result.goal.client_ui_finish_proven is False
    with pytest.raises(ValueError, match="50ms"):
        NativeGraphFrame((69790.0, *([0.0] * 22)))
