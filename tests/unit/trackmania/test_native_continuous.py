from pathlib import Path
from struct import pack_into

import numpy as np
import pytest

from tests.unit.experiments.test_graph_recovery import _geometry
from tests.unit.models import test_full_qr_environment as synthetic
from tests.unit.models._synthetic_terminal_fixtures import META, PID, vehicle
from trackmaniarl.trackmania.native_headless.full_qr.continuous import (
    ExperimentalContinuousEnvironment,
)
from trackmaniarl.trackmania.native_headless.full_qr.environment import (
    FullQrEnvironmentSettings,
)
from trackmaniarl.trackmania.native_headless.full_qr.native_features import (
    NativeGraphFeaturePipeline,
    NativeGraphFrame,
)
from trackmaniarl.trackmania.native_headless.full_qr.vehicle_capture import (
    VehicleCaptureContext,
    decode_vehicle_capture,
)


def _pedal_frame(clock: int, flag: int) -> NativeGraphFrame:
    native_t = 2200 + clock
    raw = bytearray(vehicle(native_t))
    # Native cache fields are float steering, float gas and an unsigned brake flag.
    pack_into("<ffI", raw, 64 + 0x2C, -0.5, 0.25, flag)
    context = VehicleCaptureContext(
        PID, META["participant"], META["vehicle"], META["module_slide"], native_t
    )
    return NativeGraphFrame.from_capture(decode_vehicle_capture(bytes(raw), context))


def test_continuous_environment_step_records_fractional_pedals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, provider, _ = synthetic.setup()
    pipeline = NativeGraphFeaturePipeline(_geometry(tmp_path / "geometry.npz"), "test-map")
    # The middle pair brackets the observed 90% boundary in the REDQ sample.
    # A final counterexample checks that the SDK always trusts the captured flag.
    samples = [(0.75, 0), (0.89995968, 0), (0.90012968, 1), (0.95, 0)]
    flags = [0, *(flag for _, flag in samples)]
    monkeypatch.setattr(synthetic, "frame", lambda clock: _pedal_frame(clock, flags[clock // 50]))
    environment = ExperimentalContinuousEnvironment(
        provider,
        pipeline,
        FullQrEnvironmentSettings(base.trajectory, base.reward_config, actor=base.actor),
    )
    try:
        environment.reset(seed=17)
        for index, (brake, flag) in enumerate(samples, start=1):
            action = np.array([0.25, brake, -0.5], dtype=np.float32)
            observation, _, _, _, info = environment.step(action)
            assert provider.clock == index * 50
            assert info["control_gas"] == pytest.approx(0.25)
            assert info["control_brake"] == pytest.approx(brake)
            assert info["control_brake_tap"] == 0.0
            physics = observation["physics"]
            assert physics[[10, 11, 14]].tolist() == [0.25, flag, -0.5]
    finally:
        environment.close()
