import numpy as np
import pytest

from tests.unit.models.test_full_qr_environment import setup
from trackmaniarl.trackmania.native_headless.full_qr.continuous import (
    ExperimentalContinuousEnvironment,
)
from trackmaniarl.trackmania.native_headless.full_qr.environment import (
    FullQrEnvironmentSettings,
)


def test_continuous_environment_step_records_fractional_pedals() -> None:
    base, provider, pipeline = setup()
    environment = ExperimentalContinuousEnvironment(
        provider,
        pipeline,
        FullQrEnvironmentSettings(base.trajectory, base.reward_config, actor=base.actor),
    )
    environment.reset(seed=17)
    _, _, _, _, info = environment.step(np.array([0.25, 0.75, -0.5], dtype=np.float32))
    assert info["control_gas"] == pytest.approx(0.25)
    assert info["control_brake"] == pytest.approx(0.75)
    assert info["control_brake_tap"] == 0.0
    assert provider.clock == 50
    environment.close()
