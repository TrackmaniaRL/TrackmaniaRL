from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.integration.trackmania.test_vision_bc import _episode
from tests.unit.trackmania._lidar_fixtures import _asset
from trackmaniarl.trackmania.geometry import BoundaryGeometry
from trackmaniarl.trackmania.imitation_learning.vision.dataset import (
    VisionLapLoadRequest,
    load_vision_behavior_cloning_laps,
    load_vision_demonstration,
    save_vision_demonstration,
)
from trackmaniarl.trackmania.imitation_learning.vision.model import (
    LidarVisionBehaviorCloningPipeline,
)


def test_paired_bc_archive_alignment_and_control_masking(tmp_path: Path) -> None:
    geometry_path = _asset(tmp_path)
    geometry = BoundaryGeometry(geometry_path)
    pipeline = LidarVisionBehaviorCloningPipeline(
        {"geometry_path": geometry_path, "mask_current_control_inputs": True},
        {"width": 8, "height": 8},
    )
    paths = []
    for seed in range(3):
        demo = _episode(geometry, seed)
        telemetry = np.zeros((4, 33), dtype=np.float32)
        telemetry[:, 3] = demo.timestamps_ms
        telemetry[:, 12] = 1
        telemetry[:, 30:33] = 1
        demo = replace(demo, telemetry=telemetry)
        path = tmp_path / f"paired-{seed}.npz"
        save_vision_demonstration(path, demo)
        np.testing.assert_array_equal(load_vision_demonstration(path).telemetry, telemetry)
        paths.append(path)
    laps = load_vision_behavior_cloning_laps(
        VisionLapLoadRequest(paths, pipeline, (0, 36, 72), demo.contract)
    )
    assert not pipeline.images._frames
    for lap in laps:
        for observation in lap.observations:
            assert torch.count_nonzero(observation["telemetry"][17:20]) == 0
    for telemetry in (np.zeros((4, 32)), np.full((4, 33), np.nan), np.zeros((4, 33))):
        with pytest.raises(ValueError, match="telemetry"):
            replace(demo, telemetry=telemetry).validate()
    with pytest.raises(ValueError, match="target leakage"):
        LidarVisionBehaviorCloningPipeline({"geometry_path": geometry_path})


def test_vision_decisions_respect_cadence_and_precede_the_finish(
    tmp_path: Path, subtests: pytest.Subtests
) -> None:
    demo = _episode(BoundaryGeometry(_asset(tmp_path)), 0)
    timed = replace(demo.contract, decision_interval_ms=50.0)
    repeated = replace(demo.contract, decision_interval_ms=None, action_repeat_frames=5)
    for contract in (timed, repeated):
        with subtests.test(
            interval_ms=contract.decision_interval_ms, repeat=contract.action_repeat_frames
        ):
            for times in ([0, 50, 100, 150], [0, 40, 100, 147]):
                replace(
                    demo, contract=contract, timestamps_ms=np.array(times), finish_time_s=0.155
                ).validate()
            for interval in (10, 70, 101):
                with pytest.raises(ValueError, match=r"cadence|missing decision frames"):
                    replace(
                        demo,
                        contract=contract,
                        timestamps_ms=np.arange(4) * interval,
                        finish_time_s=(3 * interval + 5) / 1000,
                    ).validate()

    for index in (-2, -1):
        with subtests.test(finished_at=index):
            telemetry = np.zeros((4, 33))
            telemetry[:, 3] = demo.timestamps_ms
            telemetry[index, 2] = 1
            with pytest.raises(ValueError, match="signal a finish"):
                replace(demo, telemetry=telemetry).validate()
